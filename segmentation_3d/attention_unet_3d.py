"""
attention_unet_3d.py  —  Enhanced Edition
==========================================
3D Attention U-Net with production-grade improvements:

  • Group Normalization instead of Batch Normalization
    (works correctly on batch-size 1, GPU or CPU)
  • Squeeze-and-Excitation (SE) channel attention inside every encoder block
    (adds channel-level feature recalibration at minimal parameter cost)
  • Deep Supervision heads on dec2, dec3, dec4
    (extra gradient signal to deeper decoders during training;
     heads are discarded at inference time)
  • Attention gates cache their alpha map as `self.attention_map`
    (enables Grad-CAM / attention-based explainability)

Backward compatibility
-----------------------
The `forward()` return value depends on `self.training`:
  • eval mode  → (B, 1, D, H, W)  sigmoid probabilities  [original contract]
  • train mode → (main, ds4, ds3, ds2)  tuple of four tensors

build_model() signature is identical to the original — all callers unchanged.
Checkpoint keys from the original (non-SE, BN) model are NOT compatible;
use the new fine-tuned checkpoint `attention_unet_3d_final.pth`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Group Normalization helper — replaces BatchNorm3d
# ─────────────────────────────────────────────────────────────────────────────

def _gn(channels: int, num_groups: int = 8) -> nn.GroupNorm:
    """GroupNorm with num_groups clamped to a valid divisor of channels."""
    ng = min(num_groups, channels)
    while channels % ng != 0 and ng > 1:
        ng -= 1
    return nn.GroupNorm(ng, channels)


# ─────────────────────────────────────────────────────────────────────────────
# Squeeze-and-Excitation block (3-D)
# ─────────────────────────────────────────────────────────────────────────────

class SEBlock3D(nn.Module):
    """
    Channel-wise Squeeze-and-Excitation block.
    Global-avg-pools each channel, runs a 2-layer MLP, and
    re-weights feature maps by the learned channel importance.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, D, H, W) → (B, C)
        s = x.mean(dim=(2, 3, 4))
        w = self.fc(s).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B,C,1,1,1)
        return x * w


# ─────────────────────────────────────────────────────────────────────────────
# Double convolution block + SE
# ─────────────────────────────────────────────────────────────────────────────

class DoubleConv3D(nn.Module):
    """Conv3D → GN → ReLU → Conv3D → GN → ReLU → SE"""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock3D(out_ch) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.block(x))


# ─────────────────────────────────────────────────────────────────────────────
# Encoder block
# ─────────────────────────────────────────────────────────────────────────────

class DownBlock(nn.Module):
    """DoubleConv3D (+ SE) → MaxPool3D.  Returns (skip, downsampled)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv3D(in_ch, out_ch)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)
        return skip, self.pool(skip)


# ─────────────────────────────────────────────────────────────────────────────
# Attention Gate  (unchanged logic, GN instead of BN)
# ─────────────────────────────────────────────────────────────────────────────

class AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, kernel_size=1, bias=True),
            _gn(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, kernel_size=1, bias=True),
            _gn(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, bias=True),
            _gn(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)
        self.attention_map = None  # cached for Grad-CAM / visualisation

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape != x1.shape:
            g1 = F.interpolate(g1, size=x1.shape[2:],
                               mode="trilinear", align_corners=False)
        alpha = self.psi(self.relu(g1 + x1))
        self.attention_map = alpha.detach()
        return x * alpha


# ─────────────────────────────────────────────────────────────────────────────
# Decoder block
# ─────────────────────────────────────────────────────────────────────────────

class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.attn = AttentionGate(F_g=out_ch, F_l=skip_ch, F_int=skip_ch // 2)
        self.conv = DoubleConv3D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x    = self.up(x)
        skip = self.attn(g=x, x=skip)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# Full Enhanced Attention U-Net 3D
# ─────────────────────────────────────────────────────────────────────────────

class AttentionUNet3D(nn.Module):
    """
    Enhanced 3D Attention U-Net:
      • GroupNorm (works with batch-size 1)
      • SE blocks in every encoder stage
      • Deep supervision on dec2, dec3, dec4

    In eval mode:  returns (B,1,D,H,W) sigmoid probabilities.
    In train mode: returns (main, ds4, ds3, ds2) — use all 4 in the loss.
    """

    def __init__(
        self,
        in_channels:  int = 4,
        out_channels: int = 1,
        base_filters: int = 16,
    ):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = DownBlock(in_channels, f)
        self.enc2 = DownBlock(f,           f * 2)
        self.enc3 = DownBlock(f * 2,       f * 4)
        self.enc4 = DownBlock(f * 4,       f * 8)

        # Bottleneck
        self.bottleneck = DoubleConv3D(f * 8, f * 16)

        # Decoder
        self.dec4 = UpBlock(f * 16, f * 8,  f * 8)
        self.dec3 = UpBlock(f * 8,  f * 4,  f * 4)
        self.dec2 = UpBlock(f * 4,  f * 2,  f * 2)
        self.dec1 = UpBlock(f * 2,  f,      f)

        # Main output head
        self.output_conv = nn.Conv3d(f, out_channels, kernel_size=1)

        # Deep-supervision heads (used in training only)
        self.ds4 = nn.Conv3d(f * 8, out_channels, kernel_size=1)
        self.ds3 = nn.Conv3d(f * 4, out_channels, kernel_size=1)
        self.ds2 = nn.Conv3d(f * 2, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder + deep-supervision outputs
        d4 = self.dec4(x,  s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        # Main output
        out = torch.sigmoid(self.output_conv(d1))

        if self.training:
            # Upsample DS outputs to match input spatial size for pixel-wise loss
            tgt = x.shape[2:]  # not used — use d1 shape
            tgt = d1.shape[2:]
            ds4_up = torch.sigmoid(F.interpolate(self.ds4(d4), size=tgt,
                                                  mode="trilinear", align_corners=False))
            ds3_up = torch.sigmoid(F.interpolate(self.ds3(d3), size=tgt,
                                                  mode="trilinear", align_corners=False))
            ds2_up = torch.sigmoid(F.interpolate(self.ds2(d2), size=tgt,
                                                  mode="trilinear", align_corners=False))
            return out, ds4_up, ds3_up, ds2_up

        return out


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(
    in_channels:  int = 4,
    out_channels: int = 1,
    base_filters: int = 16,
    device: str = None,
) -> AttentionUNet3D:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AttentionUNet3D(in_channels, out_channels, base_filters).to(device)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"  Model         : Attention U-Net 3D (Enhanced)")
    print(f"  In channels   : {in_channels}")
    print(f"  Out channels  : {out_channels}")
    print(f"  Base filters  : {base_filters}")
    print(f"  Total params  : {total:,}")
    print(f"  Trainable     : {trainable:,}")
    print(f"  Device        : {device}")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Sanity check
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dev   = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(device=dev)
    dummy = torch.randn(1, 4, 64, 64, 64).to(dev)

    # Eval mode  → single tensor
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    print(f"\n  [eval]  output: {tuple(out.shape)}  range [{out.min():.3f}, {out.max():.3f}]")

    # Train mode → 4-tuple
    model.train()
    outs = model(dummy)
    print(f"  [train] outputs: {[tuple(o.shape) for o in outs]}")
    print("\n  Enhanced model OK.")
