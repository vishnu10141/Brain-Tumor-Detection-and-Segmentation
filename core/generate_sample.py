"""
generate_sample.py — Gold-Standard Clinical Visualization for One Patient
==========================================================================
Generates a professional, publication-quality visualization package for
a single BraTS patient:

  1. clinical_panel.png       — 4-modality + GT vs Prediction + Confidence + Error
  2. tumor_focus_overlay.png  — Zoomed tumor region with annotations
  3. explainability_heatmap.png — GradCAM++ heatmap overlay
  4. brain_tumor_3d.html      — Interactive 3D brain + tumor
  5. tumor_metrics_panel.png  — Clinical summary dashboard
  6. tumor_explanation.txt    — Human-readable AI explanation

Usage:
  python brain_tumor_ai/generate_sample.py
  python brain_tumor_ai/generate_sample.py --patient_dir path/to/patient
  python brain_tumor_ai/generate_sample.py --patient_idx 3 --output_dir my_output
"""

from __future__ import annotations
import os
import sys
import json
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "brain_tumor_ai" else SCRIPT_DIR
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import torch
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import zoom as ndi_zoom, binary_erosion, generate_binary_structure
from scipy.spatial.distance import cdist

from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.inference.predict import load_model, load_patient_all_modalities, run_inference
from brain_tumor_ai.analytics.tumor_metrics import compute_all_metrics

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# ── Design constants ──────────────────────────────────────────────────────────
DARK_BG   = "#0a0e18"
CARD_BG   = "#111827"
ACCENT    = "#00c9ff"
TEXT_MAIN = "#e8ecf1"
TEXT_DIM  = "#556677"
GRID_C    = "#1a2040"

CLASS_RGBA = {
    1: (0.13, 0.59, 0.95, 0.40),   # Edema  — blue
    2: (0.96, 0.26, 0.21, 0.55),   # Core   — red
    3: (1.00, 0.76, 0.03, 0.65),   # Enhancing — yellow
}
EDGE_RGBA = {
    1: (0.13, 0.59, 0.95, 0.92),
    2: (0.96, 0.26, 0.21, 0.96),
    3: (1.00, 0.76, 0.03, 0.96),
}
HEX = {1: "#2196F3", 2: "#F44336", 3: "#FFC107"}
LABELS = {1: "Edema (WT)", 2: "Tumor Core (TC)", 3: "Enhancing (ET)"}

DPI = 400


# ═══════════════════════════════════════════════════════════════════════════════
# Core helpers
# ═══════════════════════════════════════════════════════════════════════════════

def best_slice(mask: np.ndarray, axis: int = 0) -> int:
    counts = (mask > 0).sum(axis=tuple(i for i in range(mask.ndim) if i != axis))
    idx = int(counts.argmax())
    return idx if counts[idx] > 0 else mask.shape[axis] // 2


def norm_slice(vol: np.ndarray, idx: int, axis: int = 0, up: float = 2.0) -> np.ndarray:
    """Extract, contrast-stretch (1–99 pct), then bicubic-upsample a slice."""
    slc = np.take(vol, idx, axis=axis).astype(np.float32)
    brain = slc[slc > 0]
    lo, hi = (np.percentile(brain, (1, 99)) if len(brain) > 100
              else (slc.min(), slc.max()))
    slc = np.clip(slc, lo, hi)
    if hi > lo:
        slc = (slc - lo) / (hi - lo)
    if up != 1.0:
        slc = ndi_zoom(slc, up, order=3)
    return slc


def mask_slice(mask: np.ndarray, idx: int, axis: int = 0, up: float = 2.0) -> np.ndarray:
    slc = np.take(mask, idx, axis=axis).astype(np.float32)
    if up != 1.0:
        slc = ndi_zoom(slc, up, order=0)
    return slc.astype(np.int32)


def make_rgba_overlay(mask_slc: np.ndarray) -> np.ndarray:
    """Per-class RGBA overlay with edge contours."""
    H, W = mask_slc.shape
    ov = np.zeros((H, W, 4), dtype=np.float32)
    struct = generate_binary_structure(2, 2)
    for cls in (1, 2, 3):
        reg = (mask_slc == cls)
        if not reg.any():
            continue
        rgba = CLASS_RGBA[cls]
        for c in range(4):
            ov[reg, c] = rgba[c]
        eroded = binary_erosion(reg, structure=struct, iterations=1)
        edges = reg & ~eroded
        era = EDGE_RGBA[cls]
        for c in range(4):
            ov[edges, c] = era[c]
    return ov


def alpha_blend(mri_gray: np.ndarray, ov_rgba: np.ndarray) -> np.ndarray:
    mri_rgb = np.stack([mri_gray] * 3, axis=-1)
    a = ov_rgba[..., 3:4]
    return np.clip(a * ov_rgba[..., :3] + (1 - a) * mri_rgb, 0, 1)


def style_ax(ax, title: str = "", title_color: str = TEXT_MAIN):
    ax.set_facecolor(DARK_BG)
    ax.axis("off")
    if title:
        ax.set_title(title, color=title_color, fontsize=11,
                     fontweight="bold", pad=8)


def legend_patches():
    return [mpatches.Patch(color=HEX[c], label=LABELS[c]) for c in (1, 2, 3)]


def annotate(ax, text: str, xy=(0.02, 0.97)):
    ax.text(*xy, text, transform=ax.transAxes, va="top", ha="left",
            color="white", fontsize=8, fontweight="bold",
            bbox=dict(facecolor="#12182a", alpha=0.82, edgecolor="none",
                      boxstyle="round,pad=0.25"))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Clinical Panel
# ═══════════════════════════════════════════════════════════════════════════════

def make_clinical_panel(pdata: dict, mask_pred: np.ndarray,
                        probs: np.ndarray, metrics: dict,
                        idx: int, out_path: str):
    """
    2-row diagnostic panel:
      Row 1: FLAIR | T1 | T1ce | T2            (MRI modalities)
      Row 2: GT overlay | Pred overlay | Confidence | Error map
    """
    pid     = pdata["patient_id"]
    flair   = pdata["flair_raw"]
    t1      = pdata["t1_raw"]
    t1ce    = pdata["t1ce_raw"]
    t2      = pdata["t2_raw"]
    seg_gt  = pdata.get("seg_gt")
    UP      = 2.0

    mri_slc  = norm_slice(flair, idx, up=UP)
    pred_slc = mask_slice(mask_pred, idx, up=UP)
    gt_slc   = mask_slice(seg_gt, idx, up=UP) if seg_gt is not None else np.zeros_like(pred_slc)

    fig = plt.figure(figsize=(28, 14), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.10, wspace=0.06,
                            left=0.03, right=0.97, top=0.91, bottom=0.08)

    # ── Row 1: Modalities ─────────────────────────────────────────────
    for col, (name, vol) in enumerate([("FLAIR", flair), ("T1", t1),
                                        ("T1ce", t1ce), ("T2", t2)]):
        ax = fig.add_subplot(gs[0, col])
        slc = norm_slice(vol, idx, up=UP) if vol is not None else mri_slc
        ax.imshow(slc, cmap="gray", vmin=0, vmax=1, interpolation="bicubic",
                  origin="lower")
        style_ax(ax, name)
        annotate(ax, f"Slice {idx}")

    # ── Row 2: GT | Pred | Confidence | Error ─────────────────────────
    # GT overlay
    ax_gt = fig.add_subplot(gs[1, 0])
    style_ax(ax_gt, "Ground Truth", "#4CAF50")
    ov_gt = make_rgba_overlay(gt_slc)
    ax_gt.imshow(alpha_blend(mri_slc, ov_gt), interpolation="bilinear", origin="lower")
    annotate(ax_gt, f"GT volume: {metrics.get('total_vol_cm3', 0):.2f} cm³")

    # Prediction overlay
    ax_pred = fig.add_subplot(gs[1, 1])
    style_ax(ax_pred, "AI Prediction", ACCENT)
    ov_pred = make_rgba_overlay(pred_slc)
    ax_pred.imshow(alpha_blend(mri_slc, ov_pred), interpolation="bilinear", origin="lower")
    wt_dice = metrics.get("WT_dice", 0)
    try: wt_dice = float(wt_dice)
    except: wt_dice = 0.0
    annotate(ax_pred, f"Dice (WT): {wt_dice:.3f}")

    # Confidence (max softmax probability)
    ax_conf = fig.add_subplot(gs[1, 2])
    style_ax(ax_conf, "Model Confidence", "#B39DDB")
    conf_vol = probs.max(axis=0)           # (D,H,W)
    conf_slc = np.take(conf_vol, idx, axis=0)
    conf_slc = ndi_zoom(conf_slc, UP, order=1)
    # Show brain only
    brain_mask = (mri_slc > 0.05)
    conf_masked = np.ma.array(conf_slc, mask=~brain_mask)
    cmap_conf = plt.cm.get_cmap("plasma")
    im = ax_conf.imshow(conf_masked, cmap=cmap_conf, vmin=0.5, vmax=1.0,
                        interpolation="bilinear", origin="lower")
    # Background
    ax_conf.imshow(mri_slc * 0.25, cmap="gray", vmin=0, vmax=1,
                   interpolation="bicubic", origin="lower", alpha=0.5, zorder=0)
    divider = make_axes_locatable(ax_conf)
    cax = divider.append_axes("right", size="4%", pad=0.05)
    cb = plt.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7, colors=TEXT_DIM)
    cb.set_label("Softmax P", color=TEXT_DIM, fontsize=8)
    cax.yaxis.set_tick_params(color=TEXT_DIM)
    plt.setp(cb.ax.yaxis.get_ticklines(), color=TEXT_DIM)
    annotate(ax_conf, f"Mean conf: {conf_slc[brain_mask].mean():.2f}" if brain_mask.any() else "")

    # Error map
    ax_err = fig.add_subplot(gs[1, 3])
    style_ax(ax_err, "Error Map", "#FF9800")
    mri_rgb = np.stack([mri_slc] * 3, axis=-1)
    err_rgba = np.zeros((*mri_slc.shape, 4), dtype=np.float32)
    gt_b   = (gt_slc > 0)
    pred_b = (pred_slc > 0)
    agree  = gt_b & pred_b
    fn_    = gt_b & ~pred_b
    fp_    = ~gt_b & pred_b
    err_rgba[agree, 1] = 0.8; err_rgba[agree, 3] = 0.50        # green
    err_rgba[fn_,   0] = 0.9; err_rgba[fn_,   3] = 0.65        # red
    err_rgba[fp_,   0] = 0.9; err_rgba[fp_,   2] = 0.8; err_rgba[fp_, 3] = 0.60  # magenta
    ax_err.imshow(alpha_blend(mri_slc, err_rgba), interpolation="bilinear", origin="lower")
    err_patches = [
        mpatches.Patch(color="#4CAF50", label="Correct"),
        mpatches.Patch(color="#FF0000", label="Missed (FN)"),
        mpatches.Patch(color="#FF00CC", label="False Pos (FP)"),
    ]
    ax_err.legend(handles=err_patches, loc="lower right", fontsize=7,
                  facecolor="#12182a", edgecolor="#334455",
                  labelcolor="white", framealpha=0.88, borderpad=0.5)
    if gt_b.any():
        total_gt = gt_b.sum()
        iou_2d   = agree.sum() / max((gt_b | pred_b).sum(), 1)
        annotate(ax_err, f"2D IoU: {iou_2d:.3f}")

    # ── Legend bar ────────────────────────────────────────────────────
    fig.legend(handles=legend_patches(), loc="lower center", ncol=3,
               facecolor="#12182a", edgecolor="#334455",
               labelcolor="white", fontsize=10, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.01))

    # ── Title ─────────────────────────────────────────────────────────
    subtitle = (f"Axial Slice {idx}  |  Volume: {metrics.get('total_vol_cm3',0):.2f} cm³  |  "
                f"Dice (WT): {wt_dice:.3f}  |  HD95: {metrics.get('WT_hausdorff95','N/A')} mm  |  "
                f"Hemisphere: {metrics.get('hemisphere','?')}")
    fig.suptitle(f"Brain.AI — {pid}", color=TEXT_MAIN, fontsize=16,
                 fontweight="bold", x=0.5, y=0.975)
    fig.text(0.5, 0.955, subtitle, ha="center", color=TEXT_DIM, fontsize=9)

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.12)
    plt.close(fig)
    print(f"  ✅ clinical_panel.png  → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Tumor Focus Overlay
# ═══════════════════════════════════════════════════════════════════════════════

def make_tumor_focus(pdata: dict, mask_pred: np.ndarray,
                     metrics: dict, idx: int, out_path: str):
    """Zoomed-in tumor region with boundary contours and annotations."""
    pid   = pdata["patient_id"]
    flair = pdata["flair_raw"]
    UP    = 4.0   # Higher upsample for detail

    mri_slc  = norm_slice(flair, idx, up=1.0)   # full res first
    pred_slc = mask_slice(mask_pred, idx, up=1.0)

    # Compute tight crop around tumor
    coords = np.argwhere(pred_slc > 0)
    if len(coords) > 0:
        r0, c0 = coords[:, 0].min(), coords[:, 1].min()
        r1, c1 = coords[:, 0].max(), coords[:, 1].max()
        pad = max(20, int(max(r1 - r0, c1 - c0) * 0.25))
        r0c, r1c = max(0, r0 - pad), min(mri_slc.shape[0], r1 + pad)
        c0c, c1c = max(0, c0 - pad), min(mri_slc.shape[1], c1 + pad)
    else:
        # No tumor — show center crop
        H, W = mri_slc.shape
        r0c, r1c = H // 4, 3 * H // 4
        c0c, c1c = W // 4, 3 * W // 4

    # Crop and upsample
    mri_crop  = ndi_zoom(mri_slc[r0c:r1c, c0c:c1c], UP, order=3)
    pred_crop = ndi_zoom(pred_slc[r0c:r1c, c0c:c1c].astype(np.float32), UP, order=0).astype(np.int32)

    ov   = make_rgba_overlay(pred_crop)
    comp = alpha_blend(mri_crop, ov)

    # Compute diameter in cropped-upsampled space
    diam_mm   = metrics.get("max_diameter_mm", 0)
    vol_cm3   = metrics.get("total_vol_cm3", 0)
    cx, cy, cz = (metrics.get("centroid_x", 0),
                  metrics.get("centroid_y", 0),
                  metrics.get("centroid_z", 0))
    hemisphere = metrics.get("hemisphere", "?")

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=DARK_BG)

    # Left: MRI only (zoomed)
    ax_mri = axes[0]
    style_ax(ax_mri, "MRI (FLAIR) — Tumor Region")
    ax_mri.imshow(mri_crop, cmap="gray", vmin=0, vmax=1,
                  interpolation="bicubic", origin="lower")
    # Draw bounding rectangle
    from matplotlib.patches import Rectangle
    rect_h  = (r1c - r0c) * UP
    rect_w  = (c1c - c0c) * UP
    # This is the full crop extent
    ax_mri.add_patch(Rectangle((0, 0), rect_w - 1, rect_h - 1,
                                linewidth=1.0, edgecolor=ACCENT,
                                facecolor="none", linestyle="--", alpha=0.6))

    # Right: Overlay with contours
    ax_ov = axes[1]
    style_ax(ax_ov, "AI Prediction — Tumor Boundaries")
    ax_ov.imshow(comp, interpolation="bilinear", origin="lower")

    # Draw class contours using matplotlib contour
    for cls in (1, 2, 3):
        binary = (pred_crop == cls).astype(np.float32)
        if binary.sum() > 0:
            ax_ov.contour(binary, levels=[0.5], colors=[HEX[cls]],
                          linewidths=1.5, alpha=0.95)

    # Annotations — tumor metrics
    ann_lines = [
        f"Volume:     {vol_cm3:.2f} cm³",
        f"Diameter:   {diam_mm:.1f} mm",
        f"Centroid:   ({cx:.0f}, {cy:.0f}, {cz:.0f})",
        f"Hemisphere: {hemisphere}",
    ]
    ann_text = "\n".join(ann_lines)
    ax_ov.text(0.98, 0.97, ann_text, transform=ax_ov.transAxes,
               va="top", ha="right", color=TEXT_MAIN, fontsize=9,
               fontfamily="monospace", fontweight="bold",
               bbox=dict(facecolor="#12182a", alpha=0.88, edgecolor=ACCENT,
                         boxstyle="round,pad=0.5", linewidth=0.8))

    # Legend
    ax_ov.legend(handles=legend_patches(), loc="lower right", fontsize=9,
                 facecolor="#12182a", edgecolor="#334455",
                 labelcolor="white", framealpha=0.90, borderpad=0.6)

    fig.suptitle(f"{pid} — Tumor Focus View  (Axial slice {idx})",
                 color=TEXT_MAIN, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.12)
    plt.close(fig)
    print(f"  ✅ tumor_focus_overlay.png → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Explainability Heatmap
# ═══════════════════════════════════════════════════════════════════════════════

def make_explainability(pdata: dict, model: torch.nn.Module,
                        device: torch.device, mask_pred: np.ndarray,
                        idx: int, out_path: str):
    """Clinical explainability: Segmentation overlay + refined Grad-CAM + boundary edges."""
    try:
        from brain_tumor_ai.visualization.explainability import GradCAMPP3D
        gcam = GradCAMPP3D(model)
        hmap = gcam.compute(pdata["tensor"], device, target_class=3)
        gcam.release()
    except Exception as e:
        print(f"  [WARN] GradCAM++ failed ({e}), using None")
        hmap = None

    flair = pdata["flair_raw"]
    mri_slc  = norm_slice(flair, idx, up=2.0)
    pred_slc = mask_slice(mask_pred, idx, up=2.0)
    pid = pdata["patient_id"]

    # Convert MRI to uint8 RGB
    mri_u8 = np.clip(mri_slc * 255, 0, 255).astype(np.uint8)
    mri_rgb = np.stack([mri_u8] * 3, axis=-1)
    mask_u8 = pred_slc.astype(np.uint8)

    # Clinical colors: 1=Core→Green, 2=Edema→Yellow, 3=Enhancing→Red
    clinical_colors = {
        1: np.array([0, 255, 0], dtype=np.float32),
        2: np.array([255, 255, 0], dtype=np.float32),
        3: np.array([255, 0, 0], dtype=np.float32),
    }

    # Layer 1: Segmentation overlay
    seg_ov = mri_rgb.astype(np.float32).copy()
    for label, clr in clinical_colors.items():
        region = (mask_u8 == label)
        if region.any():
            seg_ov[region] = 0.70 * seg_ov[region] + 0.30 * clr
    seg_ov = np.clip(seg_ov, 0, 255).astype(np.uint8)

    # Layer 2: Refined importance (Grad-CAM masked to tumor)
    composite = seg_ov.copy()
    if hmap is not None:
        import cv2
        cam_slc = np.take(hmap, idx, axis=0)
        cam_up = ndi_zoom(cam_slc, 2.0, order=1).astype(np.float32)
        cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)
        tumor_f = (mask_u8 > 0).astype(np.float32)
        cam_up = cam_up * tumor_f
        cam_up = cv2.GaussianBlur(cam_up, (0, 0), sigmaX=1.2)
        cam_up = cam_up * tumor_f
        if (cam_up > 0).any():
            thresh = np.percentile(cam_up[cam_up > 0], 70)
            cam_up[cam_up < thresh] = 0
        cmax = cam_up.max()
        if cmax > 1e-8:
            cam_up = cam_up / cmax
        # Apply inferno colormap
        import matplotlib.cm as mcm
        cmap_fn = mcm.get_cmap("inferno")
        lut = (cmap_fn(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        cam_u8 = np.clip(cam_up * 255, 0, 255).astype(np.uint8)
        heat_rgb = lut[cam_u8]
        active = (cam_up > 0).astype(np.float32)[:, :, np.newaxis]
        comp_f = composite.astype(np.float32)
        heat_f = heat_rgb.astype(np.float32)
        composite = np.clip(
            active * (0.75 * comp_f + 0.25 * heat_f) + (1 - active) * comp_f,
            0, 255
        ).astype(np.uint8)

    # Layer 3: Boundary edges (cyan with glow)
    import cv2
    tumor_bin = (mask_u8 > 0).astype(np.uint8) * 255
    if tumor_bin.any():
        for label in [1, 2, 3]:
            class_bin = (mask_u8 == label).astype(np.uint8) * 255
            if not class_bin.any():
                continue
            edges = cv2.Canny(class_bin, 50, 150)
            glow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            glow_e = cv2.dilate(edges, glow_k, iterations=1)
            glow_m = glow_e > 0
            glow_clr = np.array([0, 255*0.4, 255*0.4], dtype=np.float32)
            composite[glow_m] = np.clip(
                composite[glow_m].astype(np.float32) * 0.7 + glow_clr * 0.3,
                0, 255
            ).astype(np.uint8)
            composite[edges > 0] = (0, 255, 255)

    # Render 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), facecolor=DARK_BG)

    axes[0].imshow(mri_rgb, interpolation="bicubic", origin="lower")
    style_ax(axes[0], "Original MRI")

    axes[1].imshow(seg_ov, interpolation="bicubic", origin="lower")
    style_ax(axes[1], "Segmentation Overlay")
    axes[1].legend(handles=legend_patches(), loc="lower right", fontsize=8,
                   facecolor="#12182a", edgecolor="#334455",
                   labelcolor="white", framealpha=0.90)

    axes[2].imshow(composite, interpolation="bicubic", origin="lower")
    style_ax(axes[2], "Clinical Explainability")

    fig.suptitle(f"{pid} — Clinical Explainability  (Axial slice {idx})",
                 color=TEXT_MAIN, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.12)
    plt.close(fig)
    print(f"  ✅ clinical_explainability.png → {out_path}")



# ═══════════════════════════════════════════════════════════════════════════════
# 4. Interactive 3D HTML
# ═══════════════════════════════════════════════════════════════════════════════

def make_3d_html(mask_pred: np.ndarray, flair_vol: np.ndarray,
                 patient_id: str, metrics: dict,
                 voxel_spacing: tuple, out_path: str):
    """Interactive 3D brain + tumor in Plotly with anatomical axes."""
    if not (HAS_SKIMAGE and HAS_PLOTLY):
        print("  [SKIP] 3D: needs scikit-image + plotly")
        return

    sp = voxel_spacing
    traces = []

    # ── Brain surface from FLAIR ──────────────────────────────────────
    nonzero = flair_vol[flair_vol > 0]
    brain_thresh = np.percentile(nonzero, 8) if len(nonzero) > 100 else 0
    brain_binary = (flair_vol > brain_thresh).astype(np.float32)
    try:
        verts, faces, _, _ = marching_cubes(brain_binary, level=0.5,
                                            step_size=3, spacing=sp)
        traces.append(go.Mesh3d(
            x=verts[:,0], y=verts[:,1], z=verts[:,2],
            i=faces[:,0], j=faces[:,1], k=faces[:,2],
            color="rgba(180,190,210,1)",
            opacity=0.07,
            name="Brain Surface",
            flatshading=False,
            showlegend=True,
            lighting=dict(ambient=0.55, diffuse=0.50, specular=0.15,
                          roughness=0.85),
            lightposition=dict(x=0, y=200, z=200),
        ))
    except Exception:
        pass

    # ── Tumor sub-regions ─────────────────────────────────────────────
    CLASS_COLOR = {1: "#2196F3", 2: "#F44336", 3: "#FFC107"}
    CLASS_OPAC  = {1: 0.45, 2: 0.80, 3: 0.95}
    for cls in (1, 2, 3):
        binary = (mask_pred == cls).astype(np.float32)
        if binary.sum() < 20:
            continue
        try:
            verts, faces, _, _ = marching_cubes(binary, level=0.5,
                                                step_size=2, spacing=sp)
            traces.append(go.Mesh3d(
                x=verts[:,0], y=verts[:,1], z=verts[:,2],
                i=faces[:,0], j=faces[:,1], k=faces[:,2],
                color=CLASS_COLOR[cls],
                opacity=CLASS_OPAC[cls],
                name=LABELS[cls],
                flatshading=False,
                showlegend=True,
                lighting=dict(ambient=0.35, diffuse=0.65, specular=0.28,
                              roughness=0.55, fresnel=0.1),
                lightposition=dict(x=100, y=200, z=150),
            ))
        except Exception:
            pass

    # ── Centroid marker ───────────────────────────────────────────────
    coords = np.argwhere(mask_pred > 0)
    if len(coords) > 0:
        cen = coords.mean(axis=0) * np.array(sp)
        traces.append(go.Scatter3d(
            x=[cen[0]], y=[cen[1]], z=[cen[2]],
            mode="markers+text",
            marker=dict(size=8, color="#00FF88", symbol="diamond",
                        line=dict(width=2, color="white")),
            text=[f"Centroid<br>({cen[0]:.1f}, {cen[1]:.1f}, {cen[2]:.1f}) mm"],
            textposition="top center",
            textfont=dict(size=9, color="#ccddee"),
            name="Centroid",
            showlegend=True,
        ))

        # Bounding box wireframe
        mn = coords.min(axis=0).astype(float) * np.array(sp)
        mx = coords.max(axis=0).astype(float) * np.array(sp)
        corners = [(mn[0], mn[1], mn[2]), (mx[0], mn[1], mn[2]),
                   (mx[0], mx[1], mn[2]), (mn[0], mx[1], mn[2]),
                   (mn[0], mn[1], mx[2]), (mx[0], mn[1], mx[2]),
                   (mx[0], mx[1], mx[2]), (mn[0], mx[1], mx[2])]
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                 (0,4),(1,5),(2,6),(3,7)]
        for i, (a, b) in enumerate(edges):
            ca, cb = corners[a], corners[b]
            traces.append(go.Scatter3d(
                x=[ca[0],cb[0]], y=[ca[1],cb[1]], z=[ca[2],cb[2]],
                mode="lines",
                line=dict(color="rgba(0,201,255,0.35)", width=2),
                showlegend=(i==0), name="Bounding Box" if i==0 else None,
                hoverinfo="skip",
            ))

    vol_cm3 = metrics.get("total_vol_cm3", 0)
    diam_mm = metrics.get("max_diameter_mm", 0)
    hemi    = metrics.get("hemisphere", "?")
    wt_dice = metrics.get("WT_dice", "N/A")
    try: wt_dice = f"{float(wt_dice):.3f}"
    except: pass

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=(f"<b>🧠 {patient_id}</b> — 3D Brain + Tumor<br>"
                  f"<span style='font-size:11px; color:#8899aa'>"
                  f"Volume: {vol_cm3:.2f} cm³  |  Diameter: {diam_mm:.1f} mm  |  "
                  f"Hemisphere: {hemi}  |  Dice: {wt_dice}</span>"),
            font=dict(size=16, color="white"), x=0.5),
        scene=dict(
            xaxis=dict(title="Superior→Inferior (mm)",
                       backgroundcolor="#0a0e18", gridcolor="#1a2040",
                       showbackground=True, color="#667788", zerolinecolor="#334455"),
            yaxis=dict(title="Posterior→Anterior (mm)",
                       backgroundcolor="#0a0e18", gridcolor="#1a2040",
                       showbackground=True, color="#667788", zerolinecolor="#334455"),
            zaxis=dict(title="Right→Left (mm)",
                       backgroundcolor="#0a0e18", gridcolor="#1a2040",
                       showbackground=True, color="#667788", zerolinecolor="#334455"),
            bgcolor="#0a0e18",
            camera=dict(eye=dict(x=1.6, y=1.4, z=0.9)),
            aspectmode="data",
        ),
        paper_bgcolor="#0a0e18", plot_bgcolor="#0a0e18",
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(18,24,42,0.85)", bordercolor="rgba(255,255,255,0.1)",
                    borderwidth=1, font=dict(size=11, color="white"),
                    x=0.02, y=0.98),
        margin=dict(l=0, r=0, t=80, b=0),
        width=1280, height=860,
    )
    fig.write_html(out_path, include_plotlyjs=True, full_html=True,
                   config={"displayModeBar": True, "scrollZoom": True})
    print(f"  ✅ brain_tumor_3d.html → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Metrics Panel
# ═══════════════════════════════════════════════════════════════════════════════

def make_metrics_panel(metrics: dict, out_path: str):
    """Clinical summary dashboard — styled metric cards."""
    pid = metrics.get("patient_id", "Unknown")

    def _f(k, default=0, fmt=".2f"):
        v = metrics.get(k, default)
        try: return format(float(v), fmt)
        except: return str(v)

    cards = [
        ("Total Volume",       f"{_f('total_vol_cm3')} cm³",    f"{_f('total_vol_mm3', fmt='.0f')} mm³",   "#00c9ff"),
        ("Edema",              f"{_f('edema_vol_cm3')} cm³",    f"{_f('edema_pct', fmt='.1f')}% of total",  "#2196F3"),
        ("Tumor Core",         f"{_f('core_vol_cm3')} cm³",     f"{_f('core_pct', fmt='.1f')}% of total",  "#F44336"),
        ("Enhancing",          f"{_f('enhancing_vol_cm3')} cm³",f"{_f('enhancing_pct', fmt='.1f')}% of total","#FFC107"),
        ("Max Diameter",       f"{_f('max_diameter_mm', fmt='.1f')} mm", "",                                "#9C27B0"),
        ("Hemisphere",         str(metrics.get("hemisphere","?")), "",                                    "#4CAF50"),
        ("Dice Score (WT)",    _f("WT_dice", fmt=".4f"),        f"IoU: {_f('WT_iou', fmt='.4f')}",         "#00BCD4"),
        ("Hausdorff95 (WT)",   f"{_f('WT_hausdorff95', fmt='.1f')} mm", f"HD95 (TC): {_f('TC_hausdorff95', fmt='.1f')} mm","#FF9800"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(20, 7), facecolor=DARK_BG)

    for ax, (label, value, sub, color) in zip(axes.flat, cards):
        ax.set_facecolor(CARD_BG)
        ax.axis("off")
        # Accent bar on left
        ax.axvline(0.04, color=color, linewidth=5, transform=ax.transAxes, clip_on=False)
        ax.text(0.12, 0.68, label.upper(), transform=ax.transAxes,
                va="center", ha="left", color=TEXT_DIM,
                fontsize=8, fontweight="normal", letterspacing=1)
        ax.text(0.12, 0.42, value, transform=ax.transAxes,
                va="center", ha="left", color=color,
                fontsize=22, fontweight="bold")
        if sub:
            ax.text(0.12, 0.18, sub, transform=ax.transAxes,
                    va="center", ha="left", color=TEXT_DIM, fontsize=8)

    # Centroid card replaces the 9th slot if any remain
    cx, cy, cz = (metrics.get("centroid_x",0), metrics.get("centroid_y",0),
                  metrics.get("centroid_z",0))

    fig.suptitle(f"Brain.AI — Clinical Metrics Summary\n{pid}",
                 color=TEXT_MAIN, fontsize=15, fontweight="bold",
                 y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.18)
    plt.close(fig)
    print(f"  ✅ tumor_metrics_panel.png → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Tumor Explanation Text
# ═══════════════════════════════════════════════════════════════════════════════

def make_explanation(metrics: dict, pdata: dict, out_path: str):
    pid       = metrics.get("patient_id", "Unknown")
    vol_cm3   = metrics.get("total_vol_cm3", 0)
    vol_mm3   = metrics.get("total_vol_mm3", 0)
    hemi      = metrics.get("hemisphere", "unknown")
    diam_mm   = metrics.get("max_diameter_mm", 0)
    edema_v   = metrics.get("edema_vol_cm3", 0)
    core_v    = metrics.get("core_vol_cm3", 0)
    enh_v     = metrics.get("enhancing_vol_cm3", 0)
    wt_dice   = metrics.get("WT_dice", None)
    wt_hd95   = metrics.get("WT_hausdorff95", None)

    try: wt_dice_f = float(wt_dice)
    except: wt_dice_f = None

    hemi_str = f"{hemi}" if hemi != "unknown" else "an indeterminate"

    # Build explanation
    sentences = []
    if vol_cm3 > 0:
        sentences.append(
            f"The AI model identified a tumor occupying approximately {vol_cm3:.1f} cm³ "
            f"({vol_mm3:,.0f} mm³) within the {hemi_str} cerebral hemisphere."
        )
    else:
        sentences.append("The AI model did not detect significant tumor regions in this scan.")

    if diam_mm > 0:
        sentences.append(f"The maximum tumor diameter is approximately {diam_mm:.1f} mm.")

    # Composition
    comp_parts = []
    if enh_v > 0.01: comp_parts.append(f"enhancing tumor ({enh_v:.2f} cm³)")
    if core_v > 0.01: comp_parts.append(f"tumor core ({core_v:.2f} cm³)")
    if edema_v > 0.01: comp_parts.append(f"surrounding edema ({edema_v:.2f} cm³)")
    if comp_parts:
        sentences.append(f"The lesion consists of {', '.join(comp_parts)}.")

    # Accuracy
    if wt_dice_f is not None:
        quality = ("high" if wt_dice_f >= 0.75 else
                   "moderate" if wt_dice_f >= 0.5 else "limited")
        sentences.append(
            f"The segmentation demonstrates {quality} agreement with the reference standard, "
            f"achieving a Dice similarity coefficient of {wt_dice_f:.3f} for the whole tumor region."
        )
    if wt_hd95 is not None:
        sentences.append(
            f"The 95th percentile Hausdorff distance is {float(wt_hd95):.1f} mm, "
            f"reflecting the surface accuracy of the predicted boundary."
        )

    sentences.append(
        "This analysis was generated automatically by Brain.AI (Residual Attention U-Net v3.2) "
        "and should be reviewed by a qualified clinician before clinical use."
    )

    explanation = " ".join(sentences)

    lines = [
        "=" * 70,
        f"  TUMOR EXPLANATION — {pid}",
        "=" * 70,
        "",
        explanation,
        "",
        "METRIC SUMMARY:",
        f"  Patient ID      : {pid}",
        f"  Total Volume    : {vol_cm3:.2f} cm³",
        f"  Max Diameter    : {diam_mm:.1f} mm",
        f"  Hemisphere      : {hemi}",
        f"  Enhancing Tumor : {enh_v:.2f} cm³",
        f"  Tumor Core      : {core_v:.2f} cm³",
        f"  Edema           : {edema_v:.2f} cm³",
        f"  Dice (WT)       : {wt_dice_f:.4f}" if wt_dice_f else "  Dice (WT)       : N/A",
        f"  HD95 (WT)       : {float(wt_hd95):.1f} mm" if wt_hd95 else "  HD95 (WT)       : N/A",
        "",
        "=" * 70,
        "  Generated by Brain.AI v3.2 — Residual Attention U-Net",
        "  NOT FOR CLINICAL USE WITHOUT PHYSICIAN REVIEW",
        "=" * 70,
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✅ tumor_explanation.txt → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Brain.AI — Gold-Standard Single Patient Visualization")
    parser.add_argument("--patient_dir",  default=None, help="Path to patient folder")
    parser.add_argument("--patient_idx",  type=int, default=1, help="Patient index (1-based)")
    parser.add_argument("--output_dir",   default=None, help="Output directory")
    parser.add_argument("--checkpoint",   default=None, help="Model checkpoint path")
    parser.add_argument("--no_tta",       action="store_true", help="Disable TTA")
    args = parser.parse_args()

    # ── Resolve patient directory ──────────────────────────────────────
    import glob
    if args.patient_dir:
        patient_dir = args.patient_dir
    else:
        pattern = os.path.join(CFG.data_root, "BraTS20_Training_*")
        dirs = sorted(glob.glob(pattern))
        dirs = [d for d in dirs if os.path.isdir(d)]
        if not dirs:
            print(f"ERROR: No patient dirs found in {CFG.data_root}")
            return
        idx = min(args.patient_idx - 1, len(dirs) - 1)
        patient_dir = dirs[idx]

    pid = os.path.basename(patient_dir)
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "final_results", "sample_patient"
    )
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  🧠 Brain.AI — Gold-Standard Visualization")
    print(f"  Patient : {pid}")
    print(f"  Output  : {out_dir}")
    print(f"{'='*70}")

    # ── Load model ───────────────────────────────────────────────────
    print("\n  Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device, args.checkpoint)
    print(f"  Device: {device}")

    # ── Load patient data ────────────────────────────────────────────
    print("  Loading MRI data (RAS orientation)...")
    pdata = load_patient_all_modalities(patient_dir)
    voxel_spacing = pdata.get("voxel_spacing", (1.0, 1.0, 1.0))
    pid = pdata["patient_id"]

    # ── Run inference ────────────────────────────────────────────────
    print(f"  Running inference (TTA={not args.no_tta})...")
    mask_pred, probs = run_inference(
        pdata["tensor"], model, device,
        use_tta=not args.no_tta,
        mri_volume=pdata.get("flair_raw"),
    )

    # ── Compute metrics ──────────────────────────────────────────────
    print("  Computing metrics...")
    metrics = compute_all_metrics(pid, mask_pred, pdata.get("seg_gt"),
                                  voxel_spacing=voxel_spacing)
    metrics["total_vol_cm3"]      = round(metrics.get("total_vol_mm3", 0) / 1000, 3)
    metrics["edema_vol_cm3"]      = round(metrics.get("edema_vol_mm3", 0) / 1000, 3)
    metrics["core_vol_cm3"]       = round(metrics.get("core_vol_mm3", 0) / 1000, 3)
    metrics["enhancing_vol_cm3"]  = round(metrics.get("enhancing_vol_mm3", 0) / 1000, 3)
    total = metrics.get("total_vol_mm3", 1) or 1
    metrics["edema_pct"]     = round(100 * metrics.get("edema_vol_mm3", 0) / total, 1)
    metrics["core_pct"]      = round(100 * metrics.get("core_vol_mm3", 0) / total, 1)
    metrics["enhancing_pct"] = round(100 * metrics.get("enhancing_vol_mm3", 0) / total, 1)

    with open(os.path.join(out_dir, "tumor_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Best axial slice
    combined = (mask_pred > 0).astype(int)
    if pdata.get("seg_gt") is not None:
        combined += (pdata["seg_gt"] > 0).astype(int)
    best_idx = int(combined.sum(axis=(1, 2)).argmax())
    if combined.sum(axis=(1, 2))[best_idx] == 0:
        best_idx = mask_pred.shape[0] // 2
    print(f"  Best tumor slice: axial {best_idx}")

    # ── Generate all outputs ─────────────────────────────────────────
    print("\n  Generating visualizations...")

    make_clinical_panel(pdata, mask_pred, probs, metrics, best_idx,
                        os.path.join(out_dir, "clinical_panel.png"))

    make_tumor_focus(pdata, mask_pred, metrics, best_idx,
                     os.path.join(out_dir, "tumor_focus_overlay.png"))

    make_explainability(pdata, model, device, mask_pred, best_idx,
                        os.path.join(out_dir, "explainability_heatmap.png"))

    make_3d_html(mask_pred, pdata["flair_raw"], pid, metrics, voxel_spacing,
                 os.path.join(out_dir, "brain_tumor_3d.html"))

    make_metrics_panel(metrics, os.path.join(out_dir, "tumor_metrics_panel.png"))

    make_explanation(metrics, pdata, os.path.join(out_dir, "tumor_explanation.txt"))

    # Save prediction NIfTI
    affine = pdata.get("affine") if pdata.get("affine") is not None else np.eye(4)
    nib.save(nib.Nifti1Image(mask_pred.astype(np.int16), affine),
             os.path.join(out_dir, "prediction.nii"))
    print(f"  ✅ prediction.nii")

    print(f"\n{'='*70}")
    print(f"  ✅ All outputs saved to: {out_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
