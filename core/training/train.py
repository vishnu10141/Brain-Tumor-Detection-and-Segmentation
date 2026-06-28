"""
train.py — Training Pipeline with AMP + Deep Supervision
==========================================================
AdamW + CosineAnnealing + gradient clipping + early stopping.
Supports Tesla T4 (Kaggle) and CPU fallback.

Works with BOTH CLI args AND direct function calls:
  CLI:    python brain_tumor_ai/training/train.py --epochs 40
  Kaggle: from brain_tumor_ai.training.train import main; main()
"""

from __future__ import annotations

import os
import sys
import time
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG, IS_KAGGLE
from brain_tumor_ai.models.residual_attention_unet_v3_2 import build_model
from brain_tumor_ai.training.losses import HybridSegLoss, deep_supervised_loss
from brain_tumor_ai.training.dataset import get_dataloaders


# ─────────────────────────────────────────────────────────────────────────────
# Dice metrics
# ─────────────────────────────────────────────────────────────────────────────

def dice_regions(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """WT / TC / ET regional Dice scores."""
    pred_l = pred.argmax(dim=1)
    results = {}
    # WT = 1+2+3
    wt_p = (pred_l > 0).float().reshape(-1)
    wt_t = (target > 0).float().reshape(-1)
    wt_i = (wt_p * wt_t).sum().item()
    wt_d = wt_p.sum().item() + wt_t.sum().item()
    results["WT"] = 2 * wt_i / wt_d if wt_d > 0 else 1.0
    # TC = 2+3
    tc_p = ((pred_l == 2) | (pred_l == 3)).float().reshape(-1)
    tc_t = ((target == 2) | (target == 3)).float().reshape(-1)
    tc_i = (tc_p * tc_t).sum().item()
    tc_d = tc_p.sum().item() + tc_t.sum().item()
    results["TC"] = 2 * tc_i / tc_d if tc_d > 0 else 1.0
    # ET = 3
    et_p = (pred_l == 3).float().reshape(-1)
    et_t = (target == 3).float().reshape(-1)
    et_i = (et_p * et_t).sum().item()
    et_d = et_p.sum().item() + et_t.sum().item()
    results["ET"] = 2 * et_i / et_d if et_d > 0 else 1.0
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Training curve plot
# ─────────────────────────────────────────────────────────────────────────────

def save_curves(tr_losses, val_wt, val_tc, val_et, lrs, best, out_dir):
    BG = "#0d1117"
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
    for ax in axes.flat:
        ax.set_facecolor(BG)
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for s in ax.spines.values():
            s.set_edgecolor("#444")
    epochs = range(1, len(tr_losses) + 1)

    axes[0, 0].plot(epochs, tr_losses, color="#00c9ff", lw=2)
    axes[0, 0].set_title("Training Loss", fontweight="bold")
    axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("Loss")

    axes[0, 1].plot(epochs, val_wt, color="#2196F3", lw=2, label=f"WT={max(val_wt):.4f}")
    axes[0, 1].plot(epochs, val_tc, color="#F44336", lw=2, label=f"TC={max(val_tc):.4f}")
    axes[0, 1].plot(epochs, val_et, color="#FFC107", lw=2, label=f"ET={max(val_et):.4f}")
    axes[0, 1].set_title("Validation Dice", fontweight="bold")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].legend(facecolor="#1e2935", labelcolor="white")

    mean_d = [(w + t + e) / 3 for w, t, e in zip(val_wt, val_tc, val_et)]
    axes[1, 0].plot(epochs, mean_d, color="#e67e22", lw=2, label=f"Best={max(mean_d):.4f}")
    axes[1, 0].set_title("Mean Dice", fontweight="bold")
    axes[1, 0].legend(facecolor="#1e2935", labelcolor="white")

    axes[1, 1].plot(epochs, lrs, color="#9b59b6", lw=2)
    axes[1, 1].set_title("Learning Rate", fontweight="bold")
    axes[1, 1].ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

    plt.suptitle(f"Residual U-Net v3.2 — Best={best:.4f}",
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    plt.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop — works with or without CLI args
# ─────────────────────────────────────────────────────────────────────────────

def main(args=None, epochs=None, data_root=None, max_patients=None):
    """
    Entry point for training. Works THREE ways:

    1. CLI:     python train.py --epochs 40 --max_patients 100
    2. Kaggle:  from brain_tumor_ai.training.train import main; main()
    3. Direct:  main(epochs=10, max_patients=50)

    All parameters are optional — defaults come from CFG.
    """
    # ── Resolve parameters: explicit kwargs > args > CFG defaults ──
    _epochs = epochs or (getattr(args, "epochs", None) if args else None) or CFG.epochs
    _data_root = data_root or (getattr(args, "data_root", None) if args else None) or CFG.data_root
    _max_patients = max_patients or (getattr(args, "max_patients", None) if args else None) or CFG.max_patients

    random.seed(CFG.seed)
    np.random.seed(CFG.seed)
    torch.manual_seed(CFG.seed)

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    os.makedirs(CFG.model_dir, exist_ok=True)
    os.makedirs(CFG.output_dir, exist_ok=True)

    total_params = None  # will be set after model build

    print(f"\n{'='*72}")
    print(f"  Residual Attention U-Net v3.2 Training")
    print(f"{'='*72}")
    print(f"  Environment : {'Kaggle' if IS_KAGGLE else 'Local'}")
    print(f"  Device      : {device}  (AMP={'enabled' if use_amp else 'disabled'})")
    print(f"  Epochs      : {_epochs}")
    print(f"  Patch size  : {CFG.target_size}³")
    print(f"  Base filters: {CFG.base_filters}")
    print(f"  Batch size  : {CFG.batch_size}")
    print(f"  LR          : {CFG.lr_init} → {CFG.lr_min} (cosine)")
    print(f"  Loss        : 0.35D + 0.30T + 0.20CE + 0.10B + 0.05F")
    print(f"  Patience    : {CFG.patience}")
    print(f"  Data root   : {_data_root}")
    print(f"  Model dir   : {CFG.model_dir}")
    print(f"  Output dir  : {CFG.output_dir}")
    print(f"{'='*72}\n")

    model = build_model(CFG.in_channels, CFG.num_classes,
                        CFG.base_filters, str(device))

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU         : {gpu_name} ({gpu_mem:.1f} GB)\n")

    # ── Resume from checkpoint if available ──
    best_ckpt = CFG.checkpoint_path
    for ckpt_path in [best_ckpt, CFG.last_checkpoint_path, CFG.legacy_checkpoint]:
        if os.path.exists(ckpt_path):
            try:
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                state = ckpt.get("model_state", ckpt)
                sd = model.state_dict()
                loaded = {k: v for k, v in state.items()
                          if k in sd and v.shape == sd[k].shape}
                model.load_state_dict(loaded, strict=False)
                print(f"  Resumed: {len(loaded)} weights from {os.path.basename(ckpt_path)}\n")
            except Exception as e:
                print(f"  [WARN] Could not load {os.path.basename(ckpt_path)}: {e}\n")
            break

    # ── Data loaders ──
    tr_loader, val_loader = get_dataloaders(
        _data_root, target_size=CFG.target_size, batch_size=CFG.batch_size,
        num_workers=0, max_patients=_max_patients)

    print(f"  Train steps : {len(tr_loader)} per epoch")
    print(f"  Val steps   : {len(val_loader)} per epoch\n")

    optimizer = optim.AdamW(model.parameters(), lr=CFG.lr_init,
                            weight_decay=CFG.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=_epochs, eta_min=CFG.lr_min)
    criterion = HybridSegLoss()

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_dice, patience_cnt = 0.0, 0
    tr_losses, val_wt, val_tc, val_et, lrs = [], [], [], [], []
    t0 = time.time()

    for epoch in range(1, _epochs + 1):
        ep_t0 = time.time()

        # ── Train ──
        model.train()
        ep_loss, n_ok = 0.0, 0
        for i, (img, seg) in enumerate(tr_loader):
            img, seg = img.to(device), seg.to(device)
            optimizer.zero_grad()

            try:
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        outputs = model(img)
                        loss = deep_supervised_loss(outputs, seg, criterion)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(img)
                    loss = deep_supervised_loss(outputs, seg, criterion)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
                    optimizer.step()

                ep_loss += loss.item()
                n_ok += 1
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n  [WARN] GPU OOM at step {i+1} — skipping batch")
                    torch.cuda.empty_cache()
                    continue
                raise

            if (i + 1) % 5 == 0 or (i + 1) == len(tr_loader):
                pct = int(100 * (i + 1) / len(tr_loader))
                bar = "█" * (pct // 3) + "░" * (33 - pct // 3)
                print(f"\r    [{bar}] {pct:3d}% loss={loss.item():.4f}",
                      end="", flush=True)
        print()
        avg_loss = ep_loss / max(n_ok, 1)
        tr_losses.append(avg_loss)

        # ── Validate ──
        model.eval()
        v_wt, v_tc, v_et, n_val = 0, 0, 0, 0
        with torch.no_grad():
            for img, seg in val_loader:
                img, seg = img.to(device), seg.to(device)
                out = model(img)
                dc = dice_regions(out, seg)
                v_wt += dc["WT"]; v_tc += dc["TC"]; v_et += dc["ET"]
                n_val += 1

        nv = max(n_val, 1)
        d_wt, d_tc, d_et = v_wt / nv, v_tc / nv, v_et / nv
        val_wt.append(d_wt); val_tc.append(d_tc); val_et.append(d_et)

        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        lrs.append(lr_now)

        mean_d = (d_wt + d_tc + d_et) / 3
        elapsed = time.time() - ep_t0
        print(f"  Epoch {epoch:02d}/{_epochs}  Loss={avg_loss:.4f}  "
              f"WT={d_wt:.4f}  TC={d_tc:.4f}  ET={d_et:.4f}  "
              f"Mean={mean_d:.4f}  LR={lr_now:.2e}  {elapsed:.0f}s")

        # ── Save last checkpoint every epoch ──
        os.makedirs(os.path.dirname(CFG.last_checkpoint_path), exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "dice_wt": d_wt, "dice_tc": d_tc, "dice_et": d_et,
            "mean_dice": mean_d,
            "args": {
                "architecture": "ResidualUNet3D_v3.2",
                "in_channels": CFG.in_channels,
                "num_classes": CFG.num_classes,
                "base_filters": CFG.base_filters,
                "target_size": CFG.target_size,
            },
        }, CFG.last_checkpoint_path)

        # ── Save best checkpoint ──
        if mean_d > best_dice:
            best_dice = mean_d
            patience_cnt = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "dice_wt": d_wt, "dice_tc": d_tc, "dice_et": d_et,
                "mean_dice": mean_d,
                "args": {
                    "architecture": "ResidualUNet3D_v3.2",
                    "in_channels": CFG.in_channels,
                    "num_classes": CFG.num_classes,
                    "base_filters": CFG.base_filters,
                    "target_size": CFG.target_size,
                },
            }, CFG.checkpoint_path)
            print(f"  >> Best model saved: Mean={best_dice:.4f}")
        else:
            patience_cnt += 1
            if patience_cnt >= CFG.patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    total = time.time() - t0
    curve_path = save_curves(tr_losses, val_wt, val_tc, val_et, lrs,
                             best_dice, CFG.output_dir)

    print(f"\n{'='*72}")
    print(f"  Training Complete")
    print(f"  Time        : {total/60:.1f} min")
    print(f"  Best Dice   : WT={max(val_wt):.4f}  TC={max(val_tc):.4f}  "
          f"ET={max(val_et):.4f}  Mean={best_dice:.4f}")
    print(f"  Best model  : {CFG.checkpoint_path}")
    print(f"  Last model  : {CFG.last_checkpoint_path}")
    print(f"  Curves      : {curve_path}")
    print(f"{'='*72}\n")

    return best_dice


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Residual Attention U-Net v3.2 on BraTS2020")
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"Training epochs (default: {CFG.epochs})")
    parser.add_argument("--max_patients", type=int, default=None,
                        help=f"Max patients to use (default: {CFG.max_patients})")
    parser.add_argument("--data_root", type=str, default=None,
                        help=f"Dataset path (default: {CFG.data_root})")
    main(parser.parse_args())
