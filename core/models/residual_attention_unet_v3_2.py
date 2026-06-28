"""
residual_attention_unet_v3_2.py — Residual Attention U-Net v3.2
================================================================
Production architecture for BraTS 2020 brain tumor segmentation.

Encoder : 32 → 64 → 128 → 256 → 512 (bottleneck)
Decoder : 256 → 128 → 64 → 32 → num_classes softmax

Features:
  - Residual blocks with SE channel attention
  - GELU activation
  - Attention gates on decoder skip connections
  - Deep supervision (3 auxiliary heads)
  - InstanceNorm3d (batch-size-1 safe)
  - Backward-compatible with v2 checkpoint keys

I/O:
  Input  : (B, 4, D, H, W)
  Train  : (main, ds3, ds2, ds1) — 4 softmax outputs
  Eval   : (B, num_classes, D, H, W) softmax probabilities
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Squeeze-Excitation Block
# ─────────────────────────────────────────────────────────────────────────────

class SEBlock3D(nn.Module):
    """Channel attention via global-average-pool → FC → Sigmoid."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.GELU(),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1, 1)
        return x * w


# ─────────────────────────────────────────────────────────────────────────────
# Residual Convolution Block
# ─────────────────────────────────────────────────────────────────────────────

class ResBlock3D(nn.Module):
    """Conv3D → IN → GELU → Conv3D → IN → SE → residual add → GELU"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.in1   = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.in2   = nn.InstanceNorm3d(out_ch, affine=True)
        self.se    = SEBlock3D(out_ch)
        self.act   = nn.GELU()
        self.skip  = (nn.Conv3d(in_ch, out_ch, 1, bias=False)
                      if in_ch != out_ch else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = self.se(out)
        return self.act(out + residual)


# ─────────────────────────────────────────────────────────────────────────────
# Encoder Block
# ─────────────────────────────────────────────────────────────────────────────

class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.res  = ResBlock3D(in_ch, out_ch)
        self.pool = nn.MaxPool3d(2, stride=2)

    def forward(self, x: torch.Tensor):
        skip = self.res(x)
        return skip, self.pool(skip)


# ─────────────────────────────────────────────────────────────────────────────
# Attention Gate
# ─────────────────────────────────────────────────────────────────────────────

class AttentionGate3D(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, 1, bias=True),
            nn.InstanceNorm3d(F_int, affine=True),
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, 1, bias=True),
            nn.InstanceNorm3d(F_int, affine=True),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, 1, bias=True),
            nn.InstanceNorm3d(1, affine=True),
            nn.Sigmoid(),
        )
        self.act = nn.GELU()
        self.attention_map = None

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:],
                               mode="trilinear", align_corners=False)
        alpha = self.psi(self.act(g1 + x1))
        self.attention_map = alpha.detach()
        return x * alpha


# ─────────────────────────────────────────────────────────────────────────────
# Decoder Block
# ─────────────────────────────────────────────────────────────────────────────

class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.attn = AttentionGate3D(F_g=out_ch, F_l=skip_ch,
                                    F_int=max(skip_ch // 2, 8))
        self.res  = ResBlock3D(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        skip = self.attn(g=x, x=skip)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode="trilinear", align_corners=False)
        return self.res(torch.cat([x, skip], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# Full Model: Residual Attention U-Net v3.2
# ─────────────────────────────────────────────────────────────────────────────

class ResidualUNet3D(nn.Module):
    """
    3D Residual U-Net v3.2 — SE + Attention Gates + Deep Supervision.

    Train mode → returns (main, ds3, ds2, ds1)
    Eval  mode → returns main only (B, C, D, H, W) softmax
    """
    def __init__(self, in_channels: int = 4, num_classes: int = 4,
                 base_filters: int = 32):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = DownBlock(in_channels, f)        # 32
        self.enc2 = DownBlock(f, f * 2)              # 64
        self.enc3 = DownBlock(f * 2, f * 4)          # 128
        self.enc4 = DownBlock(f * 4, f * 8)          # 256

        # Bottleneck
        self.bottleneck = ResBlock3D(f * 8, f * 16)  # 512

        # Decoder
        self.dec4 = UpBlock(f * 16, f * 8, f * 8)   # 256
        self.dec3 = UpBlock(f * 8, f * 4, f * 4)     # 128
        self.dec2 = UpBlock(f * 4, f * 2, f * 2)     # 64
        self.dec1 = UpBlock(f * 2, f, f)              # 32

        # Output head
        self.output_conv = nn.Conv3d(f, num_classes, 1)

        # Deep supervision heads
        self.ds3 = nn.Conv3d(f * 4, num_classes, 1)
        self.ds2 = nn.Conv3d(f * 2, num_classes, 1)
        self.ds1 = nn.Conv3d(f, num_classes, 1)

    def forward(self, x: torch.Tensor):
        target_size = x.shape[2:]

        # Encoder
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        d4 = self.dec4(x, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        out = F.softmax(self.output_conv(d1), dim=1)

        if self.training:
            ds3_out = F.softmax(F.interpolate(
                self.ds3(d3), size=target_size,
                mode="trilinear", align_corners=False), dim=1)
            ds2_out = F.softmax(F.interpolate(
                self.ds2(d2), size=target_size,
                mode="trilinear", align_corners=False), dim=1)
            ds1_out = F.softmax(F.interpolate(
                self.ds1(d1), size=target_size,
                mode="trilinear", align_corners=False), dim=1)
            return out, ds3_out, ds2_out, ds1_out

        return out


def build_model(in_channels: int = 4, num_classes: int = 4,
                base_filters: int = 32, device: str = "cpu") -> ResidualUNet3D:
    """Build and print model summary."""
    model = ResidualUNet3D(in_channels, num_classes, base_filters).to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model         : Residual Attention U-Net v3.2 (SE + GELU)")
    print(f"  In channels   : {in_channels}")
    print(f"  Num classes   : {num_classes}")
    print(f"  Base filters  : {base_filters}")
    print(f"  Total params  : {total:,}")
    print(f"  Trainable     : {trainable:,}")
    print(f"  Device        : {device}")
    return model


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(device=dev)
    x = torch.randn(1, 4, 32, 32, 32).to(dev)
    m.eval()
    with torch.no_grad():
        out = m(x)
    print(f"\n  [eval]  shape={tuple(out.shape)}  "
          f"softmax_sum={out.sum(dim=1).mean():.4f}")
    m.train()
    outs = m(x)
    print(f"  [train] shapes={[tuple(o.shape) for o in outs]}")
    print("  Model OK.")
