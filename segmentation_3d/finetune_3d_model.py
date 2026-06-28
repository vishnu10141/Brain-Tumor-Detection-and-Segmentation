"""
finetune_3d_model.py — Multi-Class Clinical Fine-Tuning
=========================================================
State-of-the-art fine-tuning for BraTS 2020 brain tumor segmentation.

Strategy
--------
Uses the **3-channel overlapping sigmoid** approach (BraTS challenge standard):

  Channel 0 : Whole Tumor  (WT) = BraTS labels {1, 2, 4}
  Channel 1 : Tumor Core   (TC) = BraTS labels {1, 4}
  Channel 2 : Enhancing     (ET) = BraTS label  {4}

This is superior to softmax because BraTS regions are hierarchically nested,
not mutually exclusive. nnU-Net and all top BraTS challenge entries use this.

Loss Function
-------------
  HybridLoss = 0.4 × Dice + 0.4 × Tversky(α=0.7, β=0.3) + 0.2 × Focal

  Per-channel weights: WT=0.30, TC=0.35, ET=0.35
  (higher weight on TC/ET since they're harder to segment)

Training
--------
  • Resume from attention_unet_3d_production.pth (or final.pth)
  • out_channels=3 (new output heads randomly initialised via strict=False)
  • 70% tumor-centered patches, 30% random
  • 6 augmentations (flip, rotation, elastic, noise, intensity, gamma)
  • CosineAnnealingLR: 2e-5 → 1e-7
  • 15 epochs, patience=5
  • Save best → attention_unet_3d_clinical.pth

Usage
-----
  python segmentation_3d/finetune_3d_model.py --epochs 15 --max_patients 100

Outputs
-------
  segmentation_3d/models/attention_unet_3d_clinical.pth
  segmentation_3d/outputs/training_curves_finetune.png
"""

import os
import sys
import glob
import time
import argparse
import random
import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
from scipy.ndimage import zoom, map_coordinates, gaussian_filter

# ═══════════════════════════════════════════════════════════════════════════════
# Paths & Hyperparameters
# ═══════════════════════════════════════════════════════════════════════════════
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_ROOT  = os.path.join(os.path.dirname(BASE_DIR), "MICCAI_BraTS2020_TrainingData")

# Checkpoint loading priority: production → final → refined
CKPT_CANDIDATES = [
    os.path.join(MODEL_DIR, "attention_unet_3d_production.pth"),
    os.path.join(MODEL_DIR, "attention_unet_3d_final.pth"),
    os.path.join(MODEL_DIR, "attention_unet_3d_refined.pth"),
]
CKPT_SAVE = os.path.join(MODEL_DIR, "attention_unet_3d_clinical.pth")

MODALITIES   = ["flair", "t1", "t1ce", "t2"]
TARGET_SIZE  = 128
EPOCHS       = 15
LR_INIT      = 2e-5
LR_MIN       = 1e-7
WEIGHT_DECAY = 1e-5
GRAD_CLIP    = 1.0
PATIENCE     = 5
SEED         = 42

# 3 output channels: WT, TC, ET
OUT_CHANNELS = 3

# Per-channel loss weights
CHANNEL_WEIGHTS = [0.30, 0.35, 0.35]   # WT, TC, ET

# Loss component weights
DICE_W    = 0.4
TVERSKY_W = 0.4
FOCAL_W   = 0.2

# Tversky parameters (α>β penalises false negatives more)
TVERSKY_ALPHA = 0.7
TVERSKY_BETA  = 0.3

# Deep supervision weights (main, ds4, ds3, ds2)
DS_WEIGHTS = [1.0, 0.4, 0.3, 0.2]

# Patch-based training: tumor-centered ratio
TUMOR_PATCH_RATIO = 0.70

sys.path.insert(0, BASE_DIR)


# ═══════════════════════════════════════════════════════════════════════════════
# BraTS Label Mapping
# ═══════════════════════════════════════════════════════════════════════════════

def brats_to_3channel(seg_raw: np.ndarray) -> np.ndarray:
    """
    Convert BraTS raw segmentation mask to 3-channel overlapping targets.

    BraTS labels: 0=bg, 1=NCR/NET, 2=edema, 4=enhancing
    Output channels (each binary float32):
      [0] WT = labels {1,2,4}  (whole tumor)
      [1] TC = labels {1,4}    (tumor core)
      [2] ET = label  {4}      (enhancing tumor)

    Returns: (3, D, H, W) float32
    """
    wt = (seg_raw > 0).astype(np.float32)
    tc = np.isin(seg_raw, [1, 4]).astype(np.float32)
    et = (seg_raw == 4).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# Loss Functions
# ═══════════════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    """Soft Dice loss per channel, averaged with channel weights."""
    def __init__(self, smooth=1e-6, channel_weights=None):
        super().__init__()
        self.smooth = smooth
        self.cw = channel_weights or [1.0] * OUT_CHANNELS

    def forward(self, pred, target):
        total = 0.0
        for c in range(pred.shape[1]):
            p = pred[:, c].reshape(-1)
            t = target[:, c].reshape(-1)
            inter = (p * t).sum()
            dice = (2.0 * inter + self.smooth) / (p.sum() + t.sum() + self.smooth)
            total += self.cw[c] * (1.0 - dice)
        return total / sum(self.cw)


class TverskyLoss(nn.Module):
    """
    Tversky loss — generalisation of Dice with asymmetric FP/FN penalties.
    α > β → penalise false negatives more → improves recall for small tumors.
    """
    def __init__(self, alpha=TVERSKY_ALPHA, beta=TVERSKY_BETA,
                 smooth=1e-6, channel_weights=None):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.smooth = smooth
        self.cw = channel_weights or [1.0] * OUT_CHANNELS

    def forward(self, pred, target):
        total = 0.0
        for c in range(pred.shape[1]):
            p = pred[:, c].reshape(-1)
            t = target[:, c].reshape(-1)
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()
            tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
            total += self.cw[c] * (1.0 - tversky)
        return total / sum(self.cw)


class FocalLoss(nn.Module):
    """Multi-channel binary focal loss with channel weighting."""
    def __init__(self, gamma=2.0, channel_weights=None):
        super().__init__()
        self.gamma = gamma
        self.cw = channel_weights or [1.0] * OUT_CHANNELS

    def forward(self, pred, target):
        pred = pred.clamp(1e-6, 1 - 1e-6)
        total = 0.0
        for c in range(pred.shape[1]):
            p = pred[:, c].reshape(-1)
            t = target[:, c].reshape(-1)
            bce = -(t * torch.log(p) + (1 - t) * torch.log(1 - p))
            p_t = p * t + (1 - p) * (1 - t)
            focal = bce * ((1 - p_t) ** self.gamma)
            total += self.cw[c] * focal.mean()
        return total / sum(self.cw)


class HybridLoss(nn.Module):
    """
    Production hybrid: 0.4×Dice + 0.4×Tversky + 0.2×Focal
    All computed per-channel with channel weighting.
    """
    def __init__(self):
        super().__init__()
        cw = CHANNEL_WEIGHTS
        self.dice    = DiceLoss(channel_weights=cw)
        self.tversky = TverskyLoss(channel_weights=cw)
        self.focal   = FocalLoss(channel_weights=cw)

    def forward(self, pred, target):
        return (DICE_W * self.dice(pred, target)
                + TVERSKY_W * self.tversky(pred, target)
                + FOCAL_W * self.focal(pred, target))


def deep_supervised_loss(outputs, target, criterion):
    """Weighted sum across main + deep-supervision heads."""
    if not isinstance(outputs, (list, tuple)):
        return criterion(outputs, target)
    total = 0.0
    n = min(len(outputs), len(DS_WEIGHTS))
    for out, w in zip(outputs[:n], DS_WEIGHTS[:n]):
        total = total + w * criterion(out, target)
    return total / sum(DS_WEIGHTS[:n])


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading with Patch-Based Sampling
# ═══════════════════════════════════════════════════════════════════════════════

def find_file(pdir, suffix):
    for ext in [".nii", ".nii.gz"]:
        hits = glob.glob(os.path.join(pdir, f"*_{suffix}{ext}"))
        if hits:
            return hits[0]
    return None


def load_patient(pdir):
    """
    Load 4 modalities + multi-class mask from patient directory.

    Returns
    -------
    img_t      : (1, 4, D, H, W) float32 normalised tensor
    mask_3ch_t : (1, 3, D, H, W) float32 [WT, TC, ET] binary targets
    seg_raw    : (D, H, W) float32 raw BraTS labels for evaluation
    """
    vols = []
    for mod in MODALITIES:
        p = find_file(pdir, mod)
        if p is None:
            raise FileNotFoundError(f"Missing {mod} in {pdir}")
        data = np.asarray(nib.load(p).dataobj, dtype=np.float32)
        d, h, w = data.shape
        # Percentile clipping BEFORE normalisation (skull stripping proxy)
        brain = data > 0
        if brain.sum() > 100:
            p1, p99 = np.percentile(data[brain], (1, 99))
            data = np.clip(data, p1, p99)
        data_r = zoom(data, (TARGET_SIZE/d, TARGET_SIZE/h, TARGET_SIZE/w), order=1)
        brain_r = data_r > 0
        if brain_r.sum() > 0:
            m, s = data_r[brain_r].mean(), data_r[brain_r].std()
            data_r = (data_r - m) / max(s, 1e-8)
            data_r[~brain_r] = 0.0
        vols.append(data_r.astype(np.float32))

    seg_p = find_file(pdir, "seg")
    seg   = np.asarray(nib.load(seg_p).dataobj, dtype=np.float32)
    d, h, w = seg.shape
    seg_r = zoom(seg, (TARGET_SIZE/d, TARGET_SIZE/h, TARGET_SIZE/w), order=0)

    # 3-channel overlapping mask
    mask_3ch = brats_to_3channel(seg_r)  # (3, D, H, W)

    img_t      = torch.from_numpy(np.stack(vols, axis=0)).unsqueeze(0)           # (1,4,D,H,W)
    mask_3ch_t = torch.from_numpy(mask_3ch).unsqueeze(0)                          # (1,3,D,H,W)
    return img_t, mask_3ch_t, seg_r.astype(np.float32)


def extract_tumor_centered_patch(img_t, mask_t, patch_size=TARGET_SIZE):
    """
    Extract a patch centered on the tumor centroid (with jitter).
    If tumor is very small or volume == patch_size, return the full volume.
    """
    D, H, W = img_t.shape[2:]
    if D <= patch_size and H <= patch_size and W <= patch_size:
        return img_t, mask_t

    # Find tumor centroid from WT channel
    wt = mask_t[0, 0].numpy()  # WT channel
    coords = np.argwhere(wt > 0.5)
    if len(coords) < 10:
        return img_t, mask_t

    centroid = coords.mean(axis=0).astype(int)
    # Add random jitter (±15 voxels) so the network doesn't memorise position
    jitter = np.random.randint(-15, 16, size=3)
    centre = centroid + jitter

    half = patch_size // 2
    starts = [max(0, min(c - half, s - patch_size)) for c, s in zip(centre, [D, H, W])]

    img_p  = img_t[:, :, starts[0]:starts[0]+patch_size,
                         starts[1]:starts[1]+patch_size,
                         starts[2]:starts[2]+patch_size]
    mask_p = mask_t[:, :, starts[0]:starts[0]+patch_size,
                          starts[1]:starts[1]+patch_size,
                          starts[2]:starts[2]+patch_size]
    return img_p, mask_p


# ═══════════════════════════════════════════════════════════════════════════════
# 3-D Augmentation — Production Grade
# ═══════════════════════════════════════════════════════════════════════════════

def elastic_deformation_3d(image_np, mask_np, sigma=10, alpha=80):
    """
    Random elastic deformation on (C,D,H,W) image and (C,D,H,W) mask.
    """
    shape = mask_np.shape[1:]  # (D,H,W) — mask is (3,D,H,W)
    dz = gaussian_filter(np.random.randn(*shape) * alpha, sigma=sigma, mode="constant")
    dy = gaussian_filter(np.random.randn(*shape) * alpha, sigma=sigma, mode="constant")
    dx = gaussian_filter(np.random.randn(*shape) * alpha, sigma=sigma, mode="constant")

    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]),
                           np.arange(shape[2]), indexing="ij")
    indices = [np.clip(z+dz, 0, shape[0]-1),
               np.clip(y+dy, 0, shape[1]-1),
               np.clip(x+dx, 0, shape[2]-1)]

    for c in range(image_np.shape[0]):
        image_np[c] = map_coordinates(image_np[c], indices, order=1, mode="reflect")
    for c in range(mask_np.shape[0]):
        mask_np[c] = map_coordinates(mask_np[c], indices, order=0, mode="reflect")
    return image_np, mask_np


def augment(img_t, msk_t):
    """
    Full augmentation pipeline for (1,4,D,H,W) image + (1,3,D,H,W) mask.
    """
    img_np = img_t.squeeze(0).numpy().copy()    # (4,D,H,W)
    msk_np = msk_t.squeeze(0).numpy().copy()    # (3,D,H,W)

    # 1. Random 3-axis flips
    for ax in range(1, 4):
        if random.random() > 0.5:
            img_np = np.flip(img_np, axis=ax).copy()
            msk_np = np.flip(msk_np, axis=ax).copy()  # same axis for (C,D,H,W)

    # 2. Random 90° rotations in axial plane
    k = random.randint(0, 3)
    if k:
        img_np = np.rot90(img_np, k=k, axes=(2, 3)).copy()
        msk_np = np.rot90(msk_np, k=k, axes=(2, 3)).copy()

    # 3. Elastic deformation (15% probability)
    if random.random() < 0.15:
        img_np, msk_np = elastic_deformation_3d(img_np, msk_np, sigma=10, alpha=80)

    # 4. Gaussian noise (35%)
    if random.random() < 0.35:
        noise_sigma = random.uniform(0.02, 0.06)
        noise = np.random.randn(*img_np.shape).astype(np.float32) * noise_sigma
        img_np = img_np + noise

    # 5. Intensity scaling + shift (per channel, 40%)
    for c in range(4):
        if random.random() < 0.40:
            scale = random.uniform(0.85, 1.15)
            shift = random.uniform(-0.1, 0.1)
            img_np[c] = img_np[c] * scale + shift

    # 6. Gamma correction (per channel, 25%)
    for c in range(4):
        if random.random() < 0.25:
            gamma = random.uniform(0.7, 1.5)
            mn, mx = img_np[c].min(), img_np[c].max()
            if mx - mn > 1e-8:
                norm = (img_np[c] - mn) / (mx - mn)
                img_np[c] = np.power(norm.clip(0, 1), gamma) * (mx - mn) + mn

    # Re-binarise mask channels (deformation may introduce intermediate values)
    msk_np = (msk_np > 0.5).astype(np.float32)

    return (torch.from_numpy(img_np.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(msk_np).unsqueeze(0))


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics — Multi-Class
# ═══════════════════════════════════════════════════════════════════════════════

def dice_per_channel(pred, target, thresh=0.5):
    """
    Compute Dice per output channel.
    pred   : (1, 3, D, H, W) sigmoid probabilities
    target : (1, 3, D, H, W) binary
    Returns: dict {WT: float, TC: float, ET: float}
    """
    names = ["WT", "TC", "ET"]
    results = {}
    for c, name in enumerate(names):
        p = (pred[:, c] > thresh).float().reshape(-1)
        t = target[:, c].reshape(-1)
        inter = (p * t).sum().item()
        denom = p.sum().item() + t.sum().item()
        results[name] = 2.0 * inter / denom if denom > 0 else 1.0
    return results


def dice_from_raw(pred_prob, seg_raw, thresh=0.5):
    """
    Multi-class Dice from 3-channel prediction + raw BraTS labels.
    pred_prob : (1, 3, D, H, W) tensor
    seg_raw   : (D, H, W) ndarray with BraTS labels {0,1,2,4}
    """
    target = brats_to_3channel(seg_raw)
    target_t = torch.from_numpy(target).unsqueeze(0)
    return dice_per_channel(pred_prob, target_t, thresh)


def iou_binary(pred, target, c=0, thresh=0.5):
    p = (pred[:, c] > thresh).float().reshape(-1)
    t = target[:, c].reshape(-1)
    inter = (p * t).sum().item()
    union = p.sum().item() + t.sum().item() - inter
    return inter / union if union > 0 else 1.0


def precision_recall(pred, target, c=0, thresh=0.5):
    p = (pred[:, c] > thresh).float().reshape(-1)
    t = target[:, c].reshape(-1)
    tp = (p * t).sum().item()
    fp = (p * (1 - t)).sum().item()
    fn = ((1 - p) * t).sum().item()
    return tp / (tp + fp + 1e-8), tp / (tp + fn + 1e-8)


# ═══════════════════════════════════════════════════════════════════════════════
# Training Curves
# ═══════════════════════════════════════════════════════════════════════════════

def save_training_curves(tr_losses, val_wt, val_tc, val_et, val_ious, lrs,
                         best_dice, out_dir):
    """4-panel publication-quality training curves."""
    BG = "#0d1117"
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
    for ax in axes.flat:
        ax.set_facecolor(BG)
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values(): spine.set_edgecolor("#444")

    epochs = range(1, len(tr_losses) + 1)

    # 1) Loss
    axes[0,0].plot(epochs, tr_losses, color="#00c9ff", lw=2, label="Dice+Tversky+Focal")
    axes[0,0].set_title("Training Loss", fontweight="bold")
    axes[0,0].set_xlabel("Epoch"); axes[0,0].set_ylabel("Loss")
    axes[0,0].legend(facecolor="#1e2935", labelcolor="white")

    # 2) Multi-class Dice
    axes[0,1].plot(epochs, val_wt, color="#f1c40f", lw=2, label=f"WT (best={max(val_wt):.4f})")
    axes[0,1].plot(epochs, val_tc, color="#e74c3c", lw=2, label=f"TC (best={max(val_tc):.4f})")
    axes[0,1].plot(epochs, val_et, color="#2ecc71", lw=2, label=f"ET (best={max(val_et):.4f})")
    axes[0,1].axhline(best_dice, ls="--", color="#ff6b6b", alpha=0.5)
    axes[0,1].set_title("Validation Dice (WT / TC / ET)", fontweight="bold")
    axes[0,1].set_xlabel("Epoch"); axes[0,1].set_ylabel("Dice")
    axes[0,1].legend(facecolor="#1e2935", labelcolor="white", fontsize=8)
    axes[0,1].set_ylim(0, 1)

    # 3) IoU
    axes[1,0].plot(epochs, val_ious, color="#e67e22", lw=2, label=f"IoU (best={max(val_ious):.4f})")
    axes[1,0].set_title("Validation IoU (WT)", fontweight="bold")
    axes[1,0].set_xlabel("Epoch"); axes[1,0].set_ylabel("IoU")
    axes[1,0].legend(facecolor="#1e2935", labelcolor="white")

    # 4) LR
    axes[1,1].plot(epochs, lrs, color="#9b59b6", lw=2)
    axes[1,1].set_title("Learning Rate (CosineAnnealing)", fontweight="bold")
    axes[1,1].set_xlabel("Epoch"); axes[1,1].set_ylabel("LR")
    axes[1,1].ticklabel_format(axis="y", style="scientific", scilimits=(0,0))

    avg = (max(val_wt) + max(val_tc) + max(val_et)) / 3
    plt.suptitle(f"Multi-Class Fine-Tuning · Mean Dice = {avg:.4f}",
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "training_curves_finetune.png")
    plt.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Main Training Loop
# ═══════════════════════════════════════════════════════════════════════════════

def train(args):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n{'='*72}")
    print(f"  🧠  MULTI-CLASS CLINICAL FINE-TUNING — 3D Attention U-Net")
    print(f"{'='*72}")
    print(f"  Device        : {device}")
    print(f"  Epochs        : {args.epochs}")
    print(f"  LR            : {LR_INIT} → {LR_MIN} (cosine)")
    print(f"  Volume        : {TARGET_SIZE}³")
    print(f"  Output Ch     : {OUT_CHANNELS} (WT / TC / ET)")
    print(f"  Loss          : {DICE_W}×Dice + {TVERSKY_W}×Tversky(α={TVERSKY_ALPHA}) + {FOCAL_W}×Focal")
    print(f"  Ch Weights    : {CHANNEL_WEIGHTS}")
    print(f"  Patch Ratio   : {TUMOR_PATCH_RATIO*100:.0f}% tumor-centered")
    print(f"  Grad Clip     : {GRAD_CLIP}")
    print(f"  Save as       : {os.path.basename(CKPT_SAVE)}")
    print(f"{'='*72}\n")

    # ── Build model with 3 output channels ───────────────────────────────
    from attention_unet_3d import build_model
    model = build_model(in_channels=4, out_channels=OUT_CHANNELS,
                        base_filters=16, device=str(device))

    # ── Load checkpoint (strict=False — new output heads get random init) ─
    ckpt_path = None
    for cpath in CKPT_CANDIDATES:
        if os.path.exists(cpath):
            ckpt_path = cpath
            break

    if ckpt_path:
        ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state", ckpt)

        # strict=False only handles missing/extra keys, NOT shape mismatches.
        # We must manually drop keys whose shapes don't match (the 1→3 output heads).
        model_state = model.state_dict()
        filtered    = {}
        skipped     = []
        for k, v in state.items():
            if k in model_state and v.shape == model_state[k].shape:
                filtered[k] = v
            else:
                skipped.append(k)

        msg = model.load_state_dict(filtered, strict=False)
        print(f"  Loaded: {os.path.basename(ckpt_path)}")
        print(f"     Transferred weights           : {len(filtered)}")
        print(f"     Skipped (shape mismatch)       : {len(skipped)}")
        if skipped:
            print(f"     Skipped keys                  : {skipped}")
        print(f"     Remaining missing (rand init)  : {len(msg.missing_keys)}")
        if msg.missing_keys:
            new_layers = set(k.split(".")[0] for k in msg.missing_keys)
            print(f"     Randomly initialised layers   : {new_layers}")
    else:
        print(f"  No checkpoint found! Training from scratch.")
    print()

    # ── Collect patients ─────────────────────────────────────────────────
    all_dirs = sorted([
        os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT)
        if d.startswith("BraTS20_Training_") and os.path.isdir(os.path.join(DATA_ROOT, d))
    ])
    valid_dirs = [
        d for d in all_dirs
        if all(find_file(d, m) for m in MODALITIES + ["seg"])
    ][:args.max_patients]

    n = len(valid_dirs)
    n_val = max(1, n // 8)
    random.shuffle(valid_dirs)
    tr_dirs  = valid_dirs[n_val:]
    val_dirs = valid_dirs[:n_val]
    print(f"  Dataset: {n} patients → {len(tr_dirs)} train / {len(val_dirs)} val\n")

    # ── Optimiser + Scheduler ────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=LR_MIN)
    criterion = HybridLoss()

    # ── Tracking ─────────────────────────────────────────────────────────
    best_dice     = 0.0
    patience_cnt  = 0
    tr_losses     = []
    val_dices_wt  = []
    val_dices_tc  = []
    val_dices_et  = []
    val_ious      = []
    lrs           = []
    total_t0      = time.time()

    # ═══════════════════════════════════════════════════════════════════════
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()

        # ── TRAIN ────────────────────────────────────────────────────────
        model.train()
        ep_loss = 0.0
        n_ok    = 0
        random.shuffle(tr_dirs)

        for i, pdir in enumerate(tr_dirs):
            try:
                img, msk, _ = load_patient(pdir)

                # Patch-based: 70% tumor-centered, 30% random
                if random.random() < TUMOR_PATCH_RATIO:
                    img, msk = extract_tumor_centered_patch(img, msk, TARGET_SIZE)

                img, msk = augment(img, msk)
                img = img.to(device)
                msk = msk.to(device)

                optimizer.zero_grad()
                outputs = model(img)  # (main, ds4, ds3, ds2) in train mode
                loss = deep_supervised_loss(outputs, msk, criterion)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                optimizer.step()

                ep_loss += loss.item()
                n_ok += 1

                if (i+1) % 5 == 0 or (i+1) == len(tr_dirs):
                    pct = int(100 * (i+1) / len(tr_dirs))
                    bar = "█" * (pct//3) + "░" * (33 - pct//3)
                    print(f"\r    [{bar}] {pct:3d}% ({i+1}/{len(tr_dirs)}) "
                          f"loss={loss.item():.4f}", end="", flush=True)

            except Exception as exc:
                print(f"\n    [SKIP] {os.path.basename(pdir)}: {exc}")

        print()
        avg_loss = ep_loss / max(n_ok, 1)
        tr_losses.append(avg_loss)

        # ── VALIDATE ─────────────────────────────────────────────────────
        model.eval()
        v_wt, v_tc, v_et, v_iou = 0.0, 0.0, 0.0, 0.0
        v_prec, v_rec = 0.0, 0.0
        n_val_ok = 0

        with torch.no_grad():
            for pdir in val_dirs:
                try:
                    img, msk, seg_raw = load_patient(pdir)
                    img = img.to(device)
                    msk = msk.to(device)
                    out = model(img)  # (1, 3, D, H, W)

                    dc = dice_per_channel(out, msk)
                    v_wt += dc["WT"]
                    v_tc += dc["TC"]
                    v_et += dc["ET"]
                    v_iou += iou_binary(out, msk, c=0)
                    p, r = precision_recall(out, msk, c=0)
                    v_prec += p
                    v_rec  += r
                    n_val_ok += 1
                except Exception:
                    pass

        nv = max(n_val_ok, 1)
        d_wt = v_wt / nv
        d_tc = v_tc / nv
        d_et = v_et / nv
        iou_ = v_iou / nv
        prec_ = v_prec / nv
        rec_  = v_rec / nv

        val_dices_wt.append(d_wt)
        val_dices_tc.append(d_tc)
        val_dices_et.append(d_et)
        val_ious.append(iou_)

        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        lrs.append(lr_now)
        ep_time = time.time() - ep_t0

        print(f"  Epoch {epoch:02d}/{args.epochs}  │  "
              f"Loss={avg_loss:.4f}  │  "
              f"WT={d_wt:.4f}  TC={d_tc:.4f}  ET={d_et:.4f}  │  "
              f"IoU={iou_:.4f}  P={prec_:.3f}  R={rec_:.3f}  │  "
              f"LR={lr_now:.2e}  │  {ep_time:.0f}s")

        # ── Save best (by mean of WT+TC+ET) ──────────────────────────────
        mean_dice = (d_wt + d_tc + d_et) / 3.0
        if mean_dice > best_dice:
            best_dice = mean_dice
            patience_cnt = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_dice_wt": d_wt,
                "val_dice_tc": d_tc,
                "val_dice_et": d_et,
                "val_mean_dice": mean_dice,
                "val_iou":     iou_,
                "args": {
                    "base_filters": 16,
                    "in_channels": 4,
                    "out_channels": OUT_CHANNELS,
                    "target_size": TARGET_SIZE,
                    "loss": "Dice+Tversky+Focal",
                    "tversky_alpha": TVERSKY_ALPHA,
                    "tversky_beta": TVERSKY_BETA,
                },
            }, CKPT_SAVE)
            print(f"  ✅  New best → Mean={best_dice:.4f} (WT={d_wt:.4f} TC={d_tc:.4f} ET={d_et:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n  ⏹  Early stopping at epoch {epoch}")
                break

    # ═══════════════════════════════════════════════════════════════════════
    total_time = time.time() - total_t0

    curve_path = save_training_curves(
        tr_losses, val_dices_wt, val_dices_tc, val_dices_et,
        val_ious, lrs, best_dice, OUTPUT_DIR)

    print(f"\n{'='*72}")
    print(f"  🏁  MULTI-CLASS FINE-TUNING COMPLETE")
    print(f"{'='*72}")
    print(f"  Total time          : {total_time/60:.1f} min")
    print(f"  Best Mean Dice      : {best_dice:.4f}")
    print(f"  Best Dice_WT        : {max(val_dices_wt):.4f}")
    print(f"  Best Dice_TC        : {max(val_dices_tc):.4f}")
    print(f"  Best Dice_ET        : {max(val_dices_et):.4f}")
    print(f"  Best IoU            : {max(val_ious):.4f}")
    print(f"  Model saved         : {CKPT_SAVE}")
    print(f"  Curves saved        : {curve_path}")
    print(f"{'='*72}\n")


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-class clinical fine-tuning: 3D Attention U-Net for BraTS2020")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"Training epochs (default {EPOCHS})")
    parser.add_argument("--max_patients", type=int, default=100,
                        help="Max patients to load (default 100)")
    args = parser.parse_args()
    train(args)
