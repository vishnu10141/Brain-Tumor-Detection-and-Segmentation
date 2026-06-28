"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : train_3d_model.py
  Purpose: Train the 3D Attention U-Net with combined Dice + BCE loss
           CPU-optimised mode (15 epochs, 96^3 volume, no AMP)
===========================================================================

  Pipeline
  --------
  1. Load multi-modal dataset via dataset_loader_4modal.py
  2. Build Attention U-Net 3D via attention_unet_3d.py
  3. Train for 15 epochs on CPU
  4. Print: epoch / train loss / val loss / dice score
  5. Save best model to models/attention_unet_3d.pth
  6. Save training curves to outputs/training_curves.png

  Run
  ---
    python train_3d_model.py

  Notes
  -----
  - Default batch_size=1. CPU training at 96^3 needs ~400 MB RAM per sample.
  - Increase --epochs or --target_size when training on a GPU machine.
  - Mixed-precision (AMP) is disabled; CPU does not support GradScaler.
===========================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
# AMP (GradScaler / autocast) is GPU-only and is NOT imported here.

# -- Local modules -----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from dataset_loader_4modal import get_dataloaders
from attention_unet_3d import build_model


# ===========================================================================
# Loss functions
# ===========================================================================

class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred   = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        return 1.0 - dice


class DiceBCELoss(nn.Module):
    """
    Combined Dice + Binary Cross-Entropy loss.
    Empirically the best choice for medical segmentation (imbalanced classes).
    """

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice_loss  = DiceLoss()
        self.bce_loss   = nn.BCELoss()
        self.dw = dice_weight
        self.bw = bce_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.dw * self.dice_loss(pred, target)
            + self.bw * self.bce_loss(pred, target)
        )


# ===========================================================================
# Metrics
# ===========================================================================

def dice_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute the Dice similarity coefficient.

        DSC = 2 * |P & T| / (|P| + |T|)

    Parameters
    ----------
    pred      : (B, 1, D, H, W) float32 probabilities
    target    : (B, 1, D, H, W) float32 binary ground truth
    threshold : binarisation threshold for predictions
    """
    pred_bin = (pred > threshold).float()
    target_b = (target > 0.5).float()

    pred_bin = pred_bin.view(-1)
    target_b = target_b.view(-1)

    intersection = (pred_bin * target_b).sum().item()
    union        = pred_bin.sum().item() + target_b.sum().item()

    if union < 1e-6:
        return 1.0 if intersection < 1e-6 else 0.0
    return 2.0 * intersection / union


# ===========================================================================
# Epoch loops
# ===========================================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    """CPU-only training loop (no AMP / GradScaler)."""
    model.train()
    total_loss = 0.0
    n_batches  = len(loader)

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss  = criterion(preds, masks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        # Inline progress bar
        done    = batch_idx + 1
        bar_len = 30
        filled  = int(bar_len * done / n_batches)
        bar     = "#" * filled + "-" * (bar_len - filled)
        print(
            f"\r    Batch [{done:>3}/{n_batches}] |{bar}| "
            f"Loss: {loss.item():.4f}",
            end="",
            flush=True,
        )

    print()   # newline after inline bar
    return total_loss / n_batches


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    n_batches  = len(loader)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        preds      = model(images)
        loss       = criterion(preds, masks)
        total_loss += loss.item()
        total_dice += dice_score(preds, masks)

    return total_loss / n_batches, total_dice / n_batches


# ===========================================================================
# Visualization helpers
# ===========================================================================

def save_training_curves(
    train_losses, val_losses, val_dices, out_dir
):
    """Save a three-panel training summary plot."""
    epochs = list(range(1, len(train_losses) + 1))

    BG       = "#0d1117"
    GRID_COL = "#1e2935"
    ANNOT    = "#e8eaed"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=BG)
    fig.suptitle(
        "3D Attention U-Net -- Training Summary",
        color="white", fontsize=14, fontweight="bold",
    )

    data_cfg = [
        (axes[0], train_losses, "#00c9ff", "Train Loss",      "Epoch", "Loss"),
        (axes[1], val_losses,   "#ff6b6b", "Val Loss",        "Epoch", "Loss"),
        (axes[2], val_dices,    "#ffd166", "Val Dice Score",  "Epoch", "Dice"),
    ]

    for ax, values, color, title, xlabel, ylabel in data_cfg:
        ax.set_facecolor(BG)
        ax.tick_params(colors=ANNOT)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
        ax.grid(color=GRID_COL, linewidth=0.5, linestyle="--", alpha=0.6)
        ax.plot(epochs, values, color=color, linewidth=2.0)
        ax.fill_between(epochs, values, alpha=0.12, color=color)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, color=ANNOT)
        ax.set_ylabel(ylabel, color=ANNOT)
        if values:
            ax.annotate(
                f"Final: {values[-1]:.4f}",
                xy=(epochs[-1], values[-1]),
                xytext=(-70, 10), textcoords="offset points",
                color=color, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
            )

    plt.tight_layout()
    out_path = os.path.join(out_dir, "training_curves.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Training curves saved --> {out_path}")


# ===========================================================================
# Main training entry-point
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Train 3D Attention U-Net on BraTS 2020"
    )
    p.add_argument(
        "--data_root", type=str,
        default=r"E:\archive\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData",
        help="Path to BraTS training data folder",
    )
    p.add_argument("--target_size",  type=int,   default=96,    help="Volume cube size")
    p.add_argument("--epochs",       type=int,   default=15,    help="Training epochs")
    p.add_argument("--batch_size",   type=int,   default=1,     help="Batch size")
    p.add_argument("--lr",           type=float, default=1e-4,  help="Learning rate")
    p.add_argument("--base_filters", type=int,   default=16,    help="Base feature maps")
    p.add_argument(
        "--max_patients", type=int, default=0,
        help="Limit patients for quick test (0 = use all)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # ── Paths ──────────────────────────────────────────────────────────────
    MODEL_DIR  = os.path.join(BASE_DIR, "models")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    EXISTING_MODEL_PATH = os.path.join(MODEL_DIR, "attention_unet_3d.pth")
    MODEL_PATH = os.path.join(MODEL_DIR, "attention_unet_3d_refined.pth")
    os.makedirs(MODEL_DIR,  exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Device  (CPU-forced; AMP disabled) ────────────────────────────────
    device  = torch.device("cpu")
    n_cores = os.cpu_count() or 1

    print()
    print("=" * 65)
    print("   BRAIN TUMOR AI - 3D Attention U-Net Training (CPU mode)")
    print("=" * 65)
    print(f"  Device       : {device}")
    print(f"  Mixed-prec   : disabled (CPU-only mode)")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  LR           : {args.lr}")
    print(f"  Target size  : {args.target_size}^3")
    print(f"  Base filters : {args.base_filters}")
    print(f"  CPU cores    : {n_cores}")

    # ── Dataset ────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  TASK 1+2 -- Loading Multi-Modal Dataset")
    print(f"{'='*65}")

    data_root = args.data_root

    # Optional patient limit for quick testing
    if args.max_patients > 0:
        import random as _rnd
        from dataset_loader_4modal import BraTS3DDataset
        from torch.utils.data import DataLoader

        all_dirs = sorted([
            os.path.join(data_root, d)
            for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d))
            and d.startswith("BraTS20_Training_")
        ])
        _rnd.seed(42)
        _rnd.shuffle(all_dirs)
        subset = all_dirs[:args.max_patients]
        n_val  = max(1, len(subset) // 6)
        val_dirs   = subset[:n_val]
        train_dirs = subset[n_val:]
        _nw = n_cores
        train_loader = DataLoader(
            BraTS3DDataset(train_dirs, args.target_size, augment=True),
            batch_size          = args.batch_size,
            shuffle             = True,
            num_workers         = _nw,
            pin_memory          = False,
            persistent_workers  = (_nw > 0),
        )
        val_loader = DataLoader(
            BraTS3DDataset(val_dirs, args.target_size, augment=False),
            batch_size          = args.batch_size,
            shuffle             = False,
            num_workers         = _nw,
            pin_memory          = False,
            persistent_workers  = (_nw > 0),
        )
        print(f"  [Quick-test] Using {len(train_dirs)} train / {len(val_dirs)} val patients")
    else:
        train_loader, val_loader = get_dataloaders(
            data_root           = data_root,
            target_size         = args.target_size,
            batch_size          = args.batch_size,
            num_workers         = n_cores,
            # pin_memory=False and persistent_workers handled inside get_dataloaders
        )

    # ── Model ──────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  TASK 3 -- Building 3D Attention U-Net")
    print(f"{'='*65}")
    model = build_model(
        in_channels  = 4,
        out_channels = 1,
        base_filters = args.base_filters,
        device       = str(device),
    )
    
    if os.path.exists(EXISTING_MODEL_PATH):
        print(f"\n  [*] Found existing model weights at {EXISTING_MODEL_PATH}.")
        print(f"      Loading weights to continue training...")
        ckpt = torch.load(EXISTING_MODEL_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state"], strict=False)
        print(f"      Weights loaded successfully.")

    # ── Loss + Optimiser ───────────────────────────────────────────────────
    criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    print(f"\n  Loss         : Dice (0.5) + BCE (0.5)")
    print(f"  Optimizer    : Adam (lr={args.lr}, wd=1e-5)")
    print(f"  Scheduler    : CosineAnnealingLR")

    # ── Training loop ──────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  TASK 4+5 -- Training")
    print(f"{'='*65}\n")

    best_dice       = 0.0
    train_losses    = []
    val_losses      = []
    val_dices       = []

    for epoch in range(1, args.epochs + 1):
        t_start = time.time()

        # Train
        print(f"\n  Epoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        # Validate
        val_loss, val_dice = validate(model, val_loader, criterion, device)

        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_dices.append(val_dice)

        elapsed = time.time() - t_start
        lr_now  = scheduler.get_last_lr()[0]

        print(f"  Train Loss       : {train_loss:.4f}")
        print(f"  Validation Loss  : {val_loss:.4f}")
        print(f"  Dice Score       : {val_dice:.4f}")
        print(f"  LR               : {lr_now:.2e}   Time: {elapsed:.1f}s")

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "epoch":        epoch,
                    "model_state":  model.state_dict(),
                    "optim_state":  optimizer.state_dict(),
                    "best_dice":    best_dice,
                    "train_losses": train_losses,
                    "val_losses":   val_losses,
                    "val_dices":    val_dices,
                    "args":         vars(args),
                },
                MODEL_PATH,
            )
            print(f"    [*] Best model saved  Dice={best_dice:.4f} --> {MODEL_PATH}")

    # ── Save curves ────────────────────────────────────────────────────────
    save_training_curves(train_losses, val_losses, val_dices, OUTPUT_DIR)

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  TRAINING COMPLETE")
    print(f"{'='*65}")
    print(f"  Best Val Dice : {best_dice:.4f}")
    print(f"  Model saved   --> {MODEL_PATH}")
    print(f"  Curves saved  --> {OUTPUT_DIR}/training_curves.png\n")


if __name__ == "__main__":
    main()
