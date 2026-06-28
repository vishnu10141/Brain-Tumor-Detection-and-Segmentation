"""
losses.py — Hybrid Segmentation Loss (5 components + Deep Supervision)
========================================================================
  0.35 Dice  +  0.30 Tversky  +  0.20 CE  +  0.10 Boundary  +  0.05 Focal

Deep supervision combiner:
  main=1.0, ds3=0.4, ds2=0.3, ds1=0.2
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG


# ─────────────────────────────────────────────────────────────────────────────
# Component losses
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """Soft Dice loss (per-class, excluding background)."""
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred: (B, C, D, H, W) softmax, target: (B, D, H, W) int
        num_classes = pred.shape[1]
        target_oh = F.one_hot(target.long(), num_classes).permute(0, 4, 1, 2, 3).float()
        dice = 0.0
        for c in range(1, num_classes):
            p = pred[:, c].reshape(-1)
            t = target_oh[:, c].reshape(-1)
            inter = (p * t).sum()
            union = p.sum() + t.sum()
            dice += 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)
        return dice / (num_classes - 1)


class TverskyLoss(nn.Module):
    """Tversky loss for imbalanced segmentation (α=0.3, β=0.7)."""
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = pred.shape[1]
        target_oh = F.one_hot(target.long(), num_classes).permute(0, 4, 1, 2, 3).float()
        loss = 0.0
        for c in range(1, num_classes):
            p = pred[:, c].reshape(-1)
            t = target_oh[:, c].reshape(-1)
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()
            tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
            loss += 1.0 - tversky
        return loss / (num_classes - 1)


class FocalLoss(nn.Module):
    """Focal Loss for hard-example mining (γ=2.0)."""
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred: (B, C, D, H, W) softmax
        ce = F.cross_entropy(
            torch.log(pred.clamp(min=1e-7)),
            target.long(),
            weight=self.weight,
            reduction="none",
        )
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()


class BoundaryLoss(nn.Module):
    """
    Boundary loss using signed distance transform.
    Encourages prediction boundaries to align with GT boundaries.
    """
    def __init__(self):
        super().__init__()

    @staticmethod
    def _distance_map(target_np: np.ndarray, num_classes: int) -> np.ndarray:
        """Compute per-class signed distance maps."""
        B, D, H, W = target_np.shape
        dist = np.zeros((B, num_classes, D, H, W), dtype=np.float32)
        for b in range(B):
            for c in range(1, num_classes):
                binary = (target_np[b] == c).astype(np.float32)
                if binary.sum() > 0:
                    pos = distance_transform_edt(binary)
                    neg = distance_transform_edt(1 - binary)
                    dist[b, c] = neg - pos
        return dist

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = pred.shape[1]
        target_np = target.cpu().numpy()
        dist = self._distance_map(target_np, num_classes)
        dist_t = torch.from_numpy(dist).to(pred.device)
        loss = 0.0
        for c in range(1, num_classes):
            loss += (pred[:, c] * dist_t[:, c]).mean()
        return loss / (num_classes - 1)


# ─────────────────────────────────────────────────────────────────────────────
# Combined hybrid loss
# ─────────────────────────────────────────────────────────────────────────────

class HybridSegLoss(nn.Module):
    """
    Weighted combination of 5 loss components.

    0.35 Dice + 0.30 Tversky + 0.20 CE + 0.10 Boundary + 0.05 Focal
    """
    def __init__(self):
        super().__init__()
        self.dice     = DiceLoss()
        self.tversky  = TverskyLoss(alpha=0.3, beta=0.7)
        self.focal    = FocalLoss(gamma=2.0)
        self.boundary = BoundaryLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            torch.log(pred.clamp(min=1e-7)), target.long(), reduction="mean")

        L = (CFG.w_dice     * self.dice(pred, target)
             + CFG.w_tversky  * self.tversky(pred, target)
             + CFG.w_ce       * ce
             + CFG.w_focal    * self.focal(pred, target)
             + CFG.w_boundary * self.boundary(pred, target))
        return L


# ─────────────────────────────────────────────────────────────────────────────
# Deep supervision combiner
# ─────────────────────────────────────────────────────────────────────────────

def deep_supervised_loss(outputs, target: torch.Tensor,
                         criterion: HybridSegLoss) -> torch.Tensor:
    """
    Combine main + auxiliary losses with deep supervision weights.

    outputs: (main, ds3, ds2, ds1) or just main when model.eval()
    """
    if isinstance(outputs, tuple) and len(outputs) == 4:
        main, ds3, ds2, ds1 = outputs
        L = (CFG.ds_main * criterion(main, target)
             + CFG.ds3   * criterion(ds3, target)
             + CFG.ds2   * criterion(ds2, target)
             + CFG.ds1   * criterion(ds1, target))
        return L
    return criterion(outputs, target)
