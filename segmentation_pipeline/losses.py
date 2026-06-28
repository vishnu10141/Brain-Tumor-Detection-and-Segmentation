"""
losses.py — Advanced Medical Segmentation Losses (v2)
======================================================
HybridLoss = 0.4 Dice + 0.3 Tversky + 0.2 CE + 0.1 Boundary

Class weights (BraTS):
  background  0.05
  edema       0.25
  tumor core  0.35
  enhancing   0.35

All losses operate on multi-class softmax predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_WEIGHTS = [0.05, 0.25, 0.35, 0.35]
DICE_W, TVERSKY_W, CE_W, BOUNDARY_W = 0.4, 0.3, 0.2, 0.1
DS_WEIGHTS = [1.0, 0.4, 0.3, 0.2]


def _one_hot(target, num_classes):
    """target: (B,D,H,W) int64 -> (B,C,D,H,W) float32."""
    if target.ndim == 5:
        target = target.squeeze(1)
    oh = F.one_hot(target.long(), num_classes)
    return oh.permute(0, 4, 1, 2, 3).float()


class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes=4, smooth=1e-6, class_weights=None):
        super().__init__()
        self.nc = num_classes
        self.smooth = smooth
        self.cw = class_weights or [1.0] * num_classes

    def forward(self, pred, target):
        target_oh = _one_hot(target, self.nc)
        total = 0.0
        for c in range(self.nc):
            p = pred[:, c].reshape(-1)
            t = target_oh[:, c].reshape(-1)
            inter = (p * t).sum()
            total += self.cw[c] * (1.0 - (2 * inter + self.smooth) /
                                   (p.sum() + t.sum() + self.smooth))
        return total / sum(self.cw)


class MultiClassTverskyLoss(nn.Module):
    """Tversky: alpha > beta penalises false negatives (better small tumor recall)."""
    def __init__(self, num_classes=4, alpha=0.7, beta=0.3,
                 smooth=1e-6, class_weights=None):
        super().__init__()
        self.nc = num_classes
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.cw = class_weights or [1.0] * num_classes

    def forward(self, pred, target):
        target_oh = _one_hot(target, self.nc)
        total = 0.0
        for c in range(self.nc):
            p = pred[:, c].reshape(-1)
            t = target_oh[:, c].reshape(-1)
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()
            tversky = (tp + self.smooth) / (
                tp + self.alpha * fn + self.beta * fp + self.smooth)
            total += self.cw[c] * (1.0 - tversky)
        return total / sum(self.cw)


class WeightedCELoss(nn.Module):
    def __init__(self, class_weights=None, num_classes=4):
        super().__init__()
        cw = class_weights or [1.0] * num_classes
        self.register_buffer("weight", torch.tensor(cw, dtype=torch.float32))

    def forward(self, pred, target):
        if target.ndim == 5:
            target = target.squeeze(1)
        log_pred = torch.log(pred.clamp(1e-7))
        return F.nll_loss(log_pred, target.long(), weight=self.weight.to(pred.device))


class BoundaryLoss(nn.Module):
    """
    Boundary loss: penalises predictions that miss tumor boundaries.
    Computes distance-weighted error on boundary voxels.
    Uses morphological gradient (dilated - eroded) to extract boundaries.
    """
    def __init__(self, num_classes=4, class_weights=None):
        super().__init__()
        self.nc = num_classes
        self.cw = class_weights or [1.0] * num_classes
        # 3x3x3 uniform kernel for dilation/erosion
        self.register_buffer("kernel",
            torch.ones(1, 1, 3, 3, 3) / 27.0)

    def _boundary_map(self, mask):
        """Extract boundary voxels from a binary mask (B, 1, D, H, W)."""
        dilated = F.conv3d(mask, self.kernel.to(mask.device), padding=1)
        eroded  = -F.conv3d(-mask, self.kernel.to(mask.device), padding=1)
        boundary = (dilated > 0.5).float() - (eroded > 0.5).float()
        return boundary.clamp(0, 1)

    def forward(self, pred, target):
        target_oh = _one_hot(target, self.nc)
        total = 0.0
        for c in range(1, self.nc):  # skip background
            t_c = target_oh[:, c:c+1]
            boundary = self._boundary_map(t_c)
            p_c = pred[:, c:c+1]
            # Penalise mis-predictions at boundary voxels
            total += self.cw[c] * ((1.0 - p_c) * boundary).mean()
        return total / sum(self.cw[1:])


class HybridSegLoss(nn.Module):
    """0.4 Dice + 0.3 Tversky + 0.2 CE + 0.1 Boundary."""
    def __init__(self, num_classes=4, class_weights=None):
        super().__init__()
        cw = class_weights or CLASS_WEIGHTS
        self.dice    = MultiClassDiceLoss(num_classes, class_weights=cw)
        self.tversky = MultiClassTverskyLoss(num_classes, class_weights=cw)
        self.ce      = WeightedCELoss(class_weights=cw, num_classes=num_classes)
        self.boundary = BoundaryLoss(num_classes, class_weights=cw)

    def forward(self, pred, target):
        return (DICE_W * self.dice(pred, target)
                + TVERSKY_W * self.tversky(pred, target)
                + CE_W * self.ce(pred, target)
                + BOUNDARY_W * self.boundary(pred, target))


def deep_supervised_loss(outputs, target, criterion):
    if not isinstance(outputs, (list, tuple)):
        return criterion(outputs, target)
    total = 0.0
    n = min(len(outputs), len(DS_WEIGHTS))
    for out, w in zip(outputs[:n], DS_WEIGHTS[:n]):
        total = total + w * criterion(out, target)
    return total / sum(DS_WEIGHTS[:n])
