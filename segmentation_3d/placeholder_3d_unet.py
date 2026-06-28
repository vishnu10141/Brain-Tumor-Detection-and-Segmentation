"""
=============================================================
  placeholder_3d_unet.py  –  3-D U-Net Skeleton
=============================================================
PURPOSE:
  This is a PLACEHOLDER / STARTER FILE for a 3-D U-Net.

  A full 3-D U-Net operates on the whole (240, 240, 155) MRI
  volume at once (or in patches).  It is far more accurate
  than a 2-D slice-by-slice approach because it can learn
  spatial relationships in all three dimensions.

  However, it also needs:
    • A GPU with ≥ 12 GB VRAM (e.g. RTX 3080 / A100)
    • Gradient checkpointing or patch-based inference for
      memory efficiency
    • More training data and compute time

  This file shows the ARCHITECTURE so you can study how to
  extend the 2-D U-Net to three dimensions.  It will NOT
  train fully without the resources mentioned above.

HOW TO READ THIS FILE:
  Compare each 3-D building block with its counterpart in
  simple_unet_2d.py – the logic is identical; only the
  Conv2d / MaxPool2d / ConvTranspose2d suffixes change (→ 3d).

NEXT STEPS (after learning the 2-D version):
  1. Implement a proper patch-based 3-D DataLoader
  2. Add gradient checkpointing for memory efficiency
  3. Experiment with Mixed Precision Training (torch.cuda.amp)
=============================================================
"""

import torch
import torch.nn as nn


# ------------------------------------------------------------------
# Building Block: 3-D Double Convolution
# ------------------------------------------------------------------
class DoubleConv3D(nn.Module):
    """
    Two consecutive 3×3×3 convolutions (maintains spatial size).
    Same design philosophy as the 2-D version but operates on
    (batch, channels, depth, height, width) tensors.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ------------------------------------------------------------------
# Full 3-D U-Net Architecture
# ------------------------------------------------------------------
class UNet3D(nn.Module):
    """
    3-D U-Net for volumetric segmentation.

    Input shape  : (B, 1, D, H, W)   where D=depth, H=height, W=width
    Output shape : (B, 4, D, H, W)   one channel per tumour class
                   (background, NCR/NET, edema, enhancing tumour)

    NOTE: With D=155, H=240, W=240 this requires ~20 GB VRAM.
          In practice, use patches: e.g. (B=1, 1, 64, 64, 64).
    """

    def __init__(self, in_channels: int = 4,
                 out_channels: int = 4,
                 features: list = None):
        """
        Parameters
        ----------
        in_channels  : number of input MRI modalities
                       (4 = flair, t1, t1ce, t2 stacked as channels)
        out_channels : number of output classes
                       (4 = background, NCR/NET, edema, ET)
        features     : filter counts at each encoder/decoder level
        """
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        # ---- ENCODER ----
        self.enc1 = DoubleConv3D(in_channels, features[0])
        self.enc2 = DoubleConv3D(features[0], features[1])
        self.enc3 = DoubleConv3D(features[1], features[2])
        self.enc4 = DoubleConv3D(features[2], features[3])

        # MaxPool3d halves D, H, W
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        # ---- BOTTLENECK ----
        self.bottleneck = DoubleConv3D(features[3], features[3] * 2)

        # ---- DECODER ----
        self.up4  = nn.ConvTranspose3d(features[3]*2, features[3], kernel_size=2, stride=2)
        self.dec4 = DoubleConv3D(features[3]*2, features[3])

        self.up3  = nn.ConvTranspose3d(features[3], features[2], kernel_size=2, stride=2)
        self.dec3 = DoubleConv3D(features[2]*2, features[2])

        self.up2  = nn.ConvTranspose3d(features[2], features[1], kernel_size=2, stride=2)
        self.dec2 = DoubleConv3D(features[1]*2, features[1])

        self.up1  = nn.ConvTranspose3d(features[1], features[0], kernel_size=2, stride=2)
        self.dec1 = DoubleConv3D(features[0]*2, features[0])

        # ---- OUTPUT ----
        # 1×1×1 conv maps to num_classes channels
        self.final = nn.Conv3d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b  = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = torch.cat([self.up4(b),  e4], dim=1);  d4 = self.dec4(d4)
        d3 = torch.cat([self.up3(d4), e3], dim=1);  d3 = self.dec3(d3)
        d2 = torch.cat([self.up2(d3), e2], dim=1);  d2 = self.dec2(d2)
        d1 = torch.cat([self.up1(d2), e1], dim=1);  d1 = self.dec1(d1)

        # No sigmoid here – use CrossEntropyLoss which applies softmax internally
        return self.final(d1)   # (B, num_classes, D, H, W)


# ------------------------------------------------------------------
# Quick shape test – run this file directly to verify shapes
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("3-D U-Net shape test (using small patch to avoid OOM):")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    model = UNet3D(in_channels=4, out_channels=4).to(device)

    # Use a small patch (1 patient, 4 channels, 64×64×64 sub-volume)
    dummy_input = torch.randn(1, 4, 64, 64, 64).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    print(f"Input  shape : {dummy_input.shape}")
    print(f"Output shape : {output.shape}")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params : {total_params:,}")

    print("\nNOTE: To train this on full 240×240×155 volumes you need a")
    print("      GPU with ≥ 12 GB VRAM and patch-based data loading.")
