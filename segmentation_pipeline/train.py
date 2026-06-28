"""
train.py — Training Pipeline v2 (AMP + Boundary Sampling)
===========================================================
ResidualUNet3D v2 training with:
  - Mixed precision (AMP) when CUDA is available
  - HybridLoss: 0.4 Dice + 0.3 Tversky + 0.2 CE + 0.1 Boundary
  - Deep supervision (4 heads)
  - Multi-class Dice tracking (WT/TC/ET)
  - CosineAnnealing + gradient clipping
  - Early stopping (patience=8)
  - 4-panel training curves

Usage:
  python segmentation_pipeline/train.py [--epochs 50] [--max_patients 200]
"""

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

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_ROOT  = os.path.join(os.path.dirname(BASE_DIR), "MICCAI_BraTS2020_TrainingData")

sys.path.insert(0, BASE_DIR)
from model   import build_resunet
from losses  import HybridSegLoss, deep_supervised_loss
from dataset import get_dataloaders

EPOCHS       = 50
LR_INIT      = 1e-4
LR_MIN       = 1e-6
WEIGHT_DECAY = 1e-5
GRAD_CLIP    = 1.0
PATIENCE     = 8
SEED         = 42


def dice_regions(pred, target):
    """WT/TC/ET Dice from softmax pred and int64 target."""
    pred_l = pred.argmax(dim=1)
    results = {}
    # WT = classes 1,2,3
    wt_p = (pred_l > 0).float().reshape(-1)
    wt_t = (target > 0).float().reshape(-1)
    wt_i = (wt_p * wt_t).sum().item()
    wt_d = wt_p.sum().item() + wt_t.sum().item()
    results["WT"] = 2 * wt_i / wt_d if wt_d > 0 else 1.0
    # TC = classes 2,3
    tc_p = ((pred_l == 2) | (pred_l == 3)).float().reshape(-1)
    tc_t = ((target == 2) | (target == 3)).float().reshape(-1)
    tc_i = (tc_p * tc_t).sum().item()
    tc_d = tc_p.sum().item() + tc_t.sum().item()
    results["TC"] = 2 * tc_i / tc_d if tc_d > 0 else 1.0
    # ET = class 3
    et_p = (pred_l == 3).float().reshape(-1)
    et_t = (target == 3).float().reshape(-1)
    et_i = (et_p * et_t).sum().item()
    et_d = et_p.sum().item() + et_t.sum().item()
    results["ET"] = 2 * et_i / et_d if et_d > 0 else 1.0
    return results


def save_curves(tr_losses, val_wt, val_tc, val_et, lrs, best, out_dir):
    BG = "#0d1117"
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
    for ax in axes.flat:
        ax.set_facecolor(BG); ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for s in ax.spines.values(): s.set_edgecolor("#444")
    epochs = range(1, len(tr_losses) + 1)

    axes[0,0].plot(epochs, tr_losses, color="#00c9ff", lw=2)
    axes[0,0].set_title("Training Loss (D+T+CE+B)", fontweight="bold")
    axes[0,0].set_xlabel("Epoch"); axes[0,0].set_ylabel("Loss")

    axes[0,1].plot(epochs, val_wt, color="#f1c40f", lw=2, label="WT=%.4f" % max(val_wt))
    axes[0,1].plot(epochs, val_tc, color="#e74c3c", lw=2, label="TC=%.4f" % max(val_tc))
    axes[0,1].plot(epochs, val_et, color="#2ecc71", lw=2, label="ET=%.4f" % max(val_et))
    axes[0,1].set_title("Validation Dice", fontweight="bold"); axes[0,1].set_ylim(0,1)
    axes[0,1].legend(facecolor="#1e2935", labelcolor="white")

    mean_d = [(w+t+e)/3 for w,t,e in zip(val_wt, val_tc, val_et)]
    axes[1,0].plot(epochs, mean_d, color="#e67e22", lw=2, label="Best=%.4f" % max(mean_d))
    axes[1,0].set_title("Mean Dice", fontweight="bold")
    axes[1,0].legend(facecolor="#1e2935", labelcolor="white")

    axes[1,1].plot(epochs, lrs, color="#9b59b6", lw=2)
    axes[1,1].set_title("Learning Rate", fontweight="bold")
    axes[1,1].ticklabel_format(axis="y", style="scientific", scilimits=(0,0))

    plt.suptitle("ResUNet v2 Training - Best=%.4f" % best,
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    plt.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    return path


def main(args):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "="*72)
    print("  Residual Attention U-Net v2 Training")
    print("="*72)
    print("  Device   : %s  (AMP=%s)" % (device, use_amp))
    print("  Epochs   : %d" % args.epochs)
    print("  LR       : %s -> %s" % (LR_INIT, LR_MIN))
    print("  Loss     : 0.4D + 0.3T + 0.2CE + 0.1B")
    print("  Patience : %d" % PATIENCE)
    print("="*72 + "\n")

    model = build_resunet(in_channels=4, num_classes=4,
                          base_filters=32, device=str(device))

    ckpt_path = os.path.join(MODEL_DIR, "brain_tumor_segmentation_final.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        model_sd = model.state_dict()
        filtered = {k: v for k, v in state.items()
                    if k in model_sd and v.shape == model_sd[k].shape}
        model.load_state_dict(filtered, strict=False)
        print("  Resumed from checkpoint (%d weights loaded)\n" % len(filtered))

    data_root = args.data_root or DATA_ROOT
    train_loader, val_loader = get_dataloaders(
        data_root, target_size=128, batch_size=1,
        num_workers=0, max_patients=args.max_patients)

    optimizer = optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=LR_MIN)
    criterion = HybridSegLoss()

    # AMP scaler (only used on CUDA)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_dice, patience_cnt = 0.0, 0
    tr_losses, val_wt, val_tc, val_et, lrs = [], [], [], [], []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()

        # ── Train ──
        model.train()
        ep_loss, n_ok = 0.0, 0
        for i, (img, seg) in enumerate(train_loader):
            img = img.to(device); seg = seg.to(device)
            optimizer.zero_grad()

            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(img)
                    loss = deep_supervised_loss(outputs, seg, criterion)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(img)
                loss = deep_supervised_loss(outputs, seg, criterion)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                optimizer.step()

            ep_loss += loss.item(); n_ok += 1

            if (i+1) % 5 == 0 or (i+1) == len(train_loader):
                pct = int(100*(i+1)/len(train_loader))
                bar = "#"*(pct//3) + "-"*(33-pct//3)
                print("\r    [%s] %3d%% loss=%.4f" % (bar, pct, loss.item()),
                      end="", flush=True)
        print()
        avg_loss = ep_loss / max(n_ok, 1)
        tr_losses.append(avg_loss)

        # ── Validate ──
        model.eval()
        v_wt, v_tc, v_et, n_val = 0, 0, 0, 0
        with torch.no_grad():
            for img, seg in val_loader:
                img = img.to(device); seg = seg.to(device)
                out = model(img)
                dc = dice_regions(out, seg)
                v_wt += dc["WT"]; v_tc += dc["TC"]; v_et += dc["ET"]
                n_val += 1

        nv = max(n_val, 1)
        d_wt, d_tc, d_et = v_wt/nv, v_tc/nv, v_et/nv
        val_wt.append(d_wt); val_tc.append(d_tc); val_et.append(d_et)

        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        lrs.append(lr_now)

        mean_d = (d_wt + d_tc + d_et) / 3
        ep_s = time.time() - ep_t0
        print("  Epoch %02d/%d  Loss=%.4f  WT=%.4f  TC=%.4f  ET=%.4f  "
              "Mean=%.4f  LR=%.2e  %ds" %
              (epoch, args.epochs, avg_loss, d_wt, d_tc, d_et, mean_d, lr_now, ep_s))

        if mean_d > best_dice:
            best_dice = mean_d; patience_cnt = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "dice_wt": d_wt, "dice_tc": d_tc, "dice_et": d_et,
                "mean_dice": mean_d,
                "args": {
                    "architecture": "ResidualUNet3D_v2",
                    "in_channels": 4, "num_classes": 4,
                    "base_filters": 32, "target_size": 128,
                },
            }, ckpt_path)
            print("  >> Best saved: Mean=%.4f" % best_dice)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print("\n  Early stopping at epoch %d" % epoch)
                break

    total = time.time() - t0
    curve_path = save_curves(tr_losses, val_wt, val_tc, val_et, lrs,
                             best_dice, OUTPUT_DIR)

    print("\n" + "="*72)
    print("  Training Complete")
    print("  Time  : %.1f min" % (total/60))
    print("  Best  : WT=%.4f  TC=%.4f  ET=%.4f  Mean=%.4f" %
          (max(val_wt), max(val_tc), max(val_et), best_dice))
    print("  Model : %s" % ckpt_path)
    print("  Curves: %s" % curve_path)
    print("="*72 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max_patients", type=int, default=200)
    parser.add_argument("--data_root", type=str, default=None)
    main(parser.parse_args())
