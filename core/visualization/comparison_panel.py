"""
comparison_panel.py — Radiology-Grade Multi-Modality Comparison Panel
======================================================================
Professional panel showing all 4 MRI modalities + GT vs AI Prediction
with per-class alpha blending and clinical annotations.

Layout:
  Row 1: FLAIR | T1 | T1ce | T2
  Row 2: Ground Truth | AI Prediction | Difference | Legend/Metrics

All rendering uses per-class RGBA compositing so brain anatomy
remains visible through the overlay.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import zoom as ndi_zoom

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.visualization.overlays import (
    best_axial_slice, prep_mri, prep_mask, overlay_on_ax, style_ax,
    LEGEND_COLORS, LEGEND_LABELS, _create_rgba_overlay, _alpha_blend
)

UPS = CFG.upsample_factor


def _prep_modality(vol: np.ndarray, idx: int) -> np.ndarray:
    """Extract, normalize, and upscale a slice from any modality volume."""
    slc = vol[idx].astype(np.float32)
    brain = slc > 0
    if brain.sum() > 100:
        lo, hi = np.percentile(slc[brain], (1, 99))
    else:
        lo, hi = np.percentile(slc, (1, 99))
    slc = np.clip(slc, lo, hi)
    if hi > lo:
        slc = (slc - lo) / (hi - lo)
    slc = ndi_zoom(slc, UPS, order=3)
    return slc


def generate_comparison_panel(
    modality_vols: dict,
    mask_pred: np.ndarray,
    seg_gt: np.ndarray | None,
    patient_id: str,
    out_path: str,
    slice_idx: int | None = None,
    metrics: dict | None = None,
) -> str:
    """
    Generate a 2-row radiology comparison panel.

    Row 1: FLAIR | T1 | T1ce | T2   (MRI modalities at best tumor slice)
    Row 2: GT | Prediction | Difference | Legend+Metrics
    """
    # Select slice with maximum combined tumor area
    if slice_idx is None:
        combined = (mask_pred > 0).astype(int)
        if seg_gt is not None:
            combined = combined + (seg_gt > 0).astype(int)
        slice_idx = int(combined.sum(axis=(1, 2)).argmax())

    flair_vol = modality_vols.get("flair")
    t1_vol = modality_vols.get("t1")
    t1ce_vol = modality_vols.get("t1ce")
    t2_vol = modality_vols.get("t2")

    # Prepare MRI slices for all modalities
    mod_slices = {}
    for name, vol in [("FLAIR", flair_vol), ("T1", t1_vol),
                       ("T1ce", t1ce_vol), ("T2", t2_vol)]:
        if vol is not None:
            mod_slices[name] = _prep_modality(vol, slice_idx)

    # Prepare masks
    pred_slc = prep_mask(mask_pred, slice_idx)
    gt_slc = prep_mask(seg_gt, slice_idx) if seg_gt is not None else None
    has_gt = gt_slc is not None

    flair_slc = mod_slices.get("FLAIR")

    # ── Create figure ──
    nrows = 2 if has_gt else 1
    fig, axes = plt.subplots(nrows, 4, figsize=(28, 7 * nrows),
                              facecolor=CFG.dark_bg)
    if nrows == 1:
        axes = axes.reshape(1, -1)

    # ── Row 1: MRI modalities ──
    for col, name in enumerate(["FLAIR", "T1", "T1ce", "T2"]):
        ax = axes[0, col]
        style_ax(ax)
        slc = mod_slices.get(name)
        if slc is not None:
            ax.imshow(slc, cmap="gray", interpolation="bicubic",
                      origin="lower", vmin=0, vmax=1)
        ax.set_title(name, color="white", fontsize=16,
                     fontweight="bold", pad=12)

    # ── Row 2: GT vs Prediction ──
    if has_gt and flair_slc is not None:
        # Ground Truth
        ax_gt = axes[1, 0]
        style_ax(ax_gt)
        overlay_on_ax(ax_gt, flair_slc, gt_slc)
        ax_gt.set_title("Ground Truth", color="#4CAF50", fontsize=16,
                        fontweight="bold", pad=12)

        # AI Prediction
        ax_pred = axes[1, 1]
        style_ax(ax_pred)
        overlay_on_ax(ax_pred, flair_slc, pred_slc)
        ax_pred.set_title("AI Prediction", color="#00c9ff", fontsize=16,
                          fontweight="bold", pad=12)

        # Difference map
        ax_diff = axes[1, 2]
        style_ax(ax_diff)
        mri_rgb = np.stack([flair_slc] * 3, axis=-1)

        agree = ((gt_slc > 0) & (pred_slc > 0)).astype(float)
        gt_only = ((gt_slc > 0) & (pred_slc == 0)).astype(float)
        pred_only = ((gt_slc == 0) & (pred_slc > 0)).astype(float)

        diff_rgba = np.zeros((*flair_slc.shape, 4), dtype=np.float32)
        # Green = agreement, Red = missed (GT only), Magenta = FP (pred only)
        diff_rgba[..., 1] += agree * 0.6
        diff_rgba[..., 3] += agree * 0.45
        diff_rgba[..., 0] += gt_only * 0.95
        diff_rgba[..., 3] += gt_only * 0.55
        diff_rgba[..., 0] += pred_only * 0.9
        diff_rgba[..., 2] += pred_only * 0.7
        diff_rgba[..., 3] += pred_only * 0.5
        diff_rgba[..., 3] = np.clip(diff_rgba[..., 3], 0, 1)

        blended_diff = _alpha_blend(mri_rgb, diff_rgba)
        ax_diff.imshow(blended_diff, interpolation="bilinear", origin="lower")
        ax_diff.set_title("Difference", color="#FF9800", fontsize=16,
                          fontweight="bold", pad=12)

        # Legend + optional metrics
        ax_leg = axes[1, 3]
        style_ax(ax_leg)
        ax_leg.set_facecolor("#0d1220")

        patches = [
            mpatches.Patch(color=LEGEND_COLORS[c], label=LEGEND_LABELS[c])
            for c in (1, 2, 3)
        ]
        patches.extend([
            mpatches.Patch(color="#4CAF50", label="Agreement"),
            mpatches.Patch(color="#FF0000", label="Missed (FN)"),
            mpatches.Patch(color="#FF00CC", label="False Positive"),
        ])
        ax_leg.legend(handles=patches, loc="center",
                      facecolor="#12182a", edgecolor="#334455",
                      labelcolor="white", fontsize=12,
                      framealpha=0.95, borderpad=1.2)

        # Add metrics text if available
        if metrics:
            dice = metrics.get("WT_dice", "N/A")
            vol = metrics.get("total_vol_cm3", metrics.get("total_vol_mm3", 0) / 1000)
            info = f"Dice (WT): {dice}\nVolume: {vol:.2f} cm³"
            ax_leg.text(0.5, 0.15, info, transform=ax_leg.transAxes,
                       ha="center", va="center", color="#8899aa",
                       fontsize=11, fontfamily="monospace",
                       bbox=dict(facecolor="#12182a", alpha=0.8,
                                edgecolor="#334455", boxstyle="round,pad=0.5"))

        ax_leg.set_title("Legend", color="white", fontsize=16,
                         fontweight="bold", pad=12)

    # ── Title & Save ──
    fig.suptitle(f"{patient_id}  |  Axial Slice {slice_idx}",
                 color="white", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".",
                exist_ok=True)
    plt.savefig(out_path, dpi=CFG.save_dpi, bbox_inches="tight",
                facecolor=CFG.dark_bg, pad_inches=0.15)
    plt.close(fig)
    return out_path
