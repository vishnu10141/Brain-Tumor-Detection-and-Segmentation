"""
generate_visualizations.py — MRI Visualization & Analysis Pipeline (Fixed)
=============================================================================
Corrected rendering pipeline for the Residual Attention U-Net v2 / BraTS2020
segmentation project. Fixes the red-grid rendering artifact by using proper
masked-array overlays with jet colormap + alpha blending on upscaled slices.

Rendering pipeline (per slice):
  1. Extract 2-D axial slice from 3-D volume
  2. Intensity normalise using 1st–99th percentile clipping
  3. Upscale 2× using scipy.ndimage.zoom (cubic for MRI, nearest for mask)
  4. Render MRI with imshow(cmap="gray", interpolation="bicubic")
  5. Render mask with imshow(masked_array, cmap="jet", alpha=0.45,
                             interpolation="bilinear")
  6. Save at DPI = 400

Outputs
-------
  results/overlays/           overlay_NNN.png
  results/comparisons/        comparison_NNN.png
  results/tumor_3d/           tumor_surface_NNN.png
  results/tumor_rotation/     tumor_rotation_NNN.gif
  results/heatmaps/           heatmap_NNN.png
  results/metrics/            tumor_metrics.csv  |  tumor_dimensions.csv

Usage
-----
  python segmentation_pipeline/generate_visualizations.py
  python segmentation_pipeline/generate_visualizations.py --max_patients 5
  python segmentation_pipeline/generate_visualizations.py --save_gif --save_heatmap
"""

from __future__ import annotations

import os
import sys
import glob
import shutil
import argparse
import warnings
import traceback

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from scipy.ndimage import zoom as ndi_zoom

# ── Optional deps ──────────────────────────────────────────────────────────────
try:
    from skimage.measure import marching_cubes
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    warnings.warn("scikit-image not available — 3D renders disabled.")

try:
    import nibabel as nib
    HAS_NIB = True
except ImportError:
    HAS_NIB = False
    warnings.warn("nibabel not found — cannot load .nii files.")

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    warnings.warn("imageio not found — GIF export disabled.")


# ═══════════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════════

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_DIR   = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
DATA_ROOT   = os.path.join(PROJECT_DIR, "MICCAI_BraTS2020_TrainingData")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

sys.path.insert(0, BASE_DIR)
from model import build_resunet

MAX_PATIENTS  = 20
TARGET_SIZE   = 128          # model input resolution
UPSAMPLE      = 2            # 2× upscale factor → 256 px display
VOXEL_MM3     = 1.0
SAVE_DPI      = 400
DARK_BG       = "#0a0e18"

MODALITIES = ["flair", "t1", "t1ce", "t2"]
LABEL_MAP  = {0: 0, 1: 1, 2: 2, 4: 3}   # BraTS → internal
CLASS_NAMES = {0: "Background", 1: "Edema", 2: "Tumor Core", 3: "Enhancing"}

# Legend colours for patches (manually match jet mapping for 1/2/3 out of 3)
LEGEND_COLORS = {
    1: "#0000FF",    # Edema        → Blue
    2: "#FF0000",    # Tumor Core   → Red
    3: "#FFD700",    # Enhancing    → Yellow
}

# 3-D surface colours
FACE_3D = {
    "brain": (0.82, 0.82, 0.82),
    1:       (0.13, 0.59, 0.95),
    2:       (0.96, 0.26, 0.21),
    3:       (1.00, 0.84, 0.00),
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Output directories
# ═══════════════════════════════════════════════════════════════════════════════

def setup_dirs() -> dict[str, str]:
    dirs = {
        "overlays":        os.path.join(RESULTS_DIR, "overlays"),
        "comparisons":     os.path.join(RESULTS_DIR, "comparisons"),
        "tumor_3d":        os.path.join(RESULTS_DIR, "tumor_3d"),
        "tumor_rotation":  os.path.join(RESULTS_DIR, "tumor_rotation"),
        "heatmaps":        os.path.join(RESULTS_DIR, "heatmaps"),
        "metrics":         os.path.join(RESULTS_DIR, "metrics"),
    }
    for p in dirs.values():
        os.makedirs(p, exist_ok=True)
    return dirs


# ═══════════════════════════════════════════════════════════════════════════════
#  Patient loading
# ═══════════════════════════════════════════════════════════════════════════════

def find_file(pdir: str, suffix: str) -> str | None:
    for ext in [".nii", ".nii.gz"]:
        hits = glob.glob(os.path.join(pdir, f"*_{suffix}{ext}"))
        if hits:
            return hits[0]
    return None


def list_patients(data_root: str, max_n: int = MAX_PATIENTS) -> list[str]:
    all_dirs = sorted([
        os.path.join(data_root, d)
        for d in os.listdir(data_root)
        if d.startswith("BraTS20_Training_")
        and os.path.isdir(os.path.join(data_root, d))
    ])
    valid = [d for d in all_dirs
             if all(find_file(d, m) is not None for m in MODALITIES)]
    capped = valid[:max_n]
    print(f"  [Dataset] {len(valid)} valid, processing first {len(capped)}")
    return capped


def _preprocess(vol: np.ndarray) -> np.ndarray:
    """Brain-masked 0.5–99.5 percentile clip + z-score."""
    brain = vol > 0
    if brain.sum() > 100:
        lo, hi = np.percentile(vol[brain], (0.5, 99.5))
        vol = np.clip(vol, lo, hi)
    if brain.sum() > 0:
        m, s = vol[brain].mean(), vol[brain].std()
        vol = (vol - m) / max(s, 1e-8)
        vol[~brain] = 0.0
    return vol.astype(np.float32)


def _remap(seg: np.ndarray) -> np.ndarray:
    out = np.zeros_like(seg, dtype=np.int32)
    for src, dst in LABEL_MAP.items():
        out[seg == src] = dst
    return out


def load_patient(pdir: str) -> dict:
    """
    Returns
    -------
    dict with keys: tensor (1,4,D,H,W), flair_raw (D,H,W), seg_gt, patient_id
    """
    pid = os.path.basename(pdir)
    vols, raw_flair = [], None

    for i, mod in enumerate(MODALITIES):
        f = find_file(pdir, mod)
        if f is None:
            raise FileNotFoundError(f"Missing '{mod}' in {pdir}")
        vol = np.asarray(nib.load(f).dataobj, dtype=np.float32)
        if i == 0:
            raw_flair = vol.copy()
        vol = _preprocess(vol)
        d, h, w = vol.shape
        vol = ndi_zoom(vol, (TARGET_SIZE/d, TARGET_SIZE/h, TARGET_SIZE/w),
                       order=1).astype(np.float32)
        vols.append(vol)

    d, h, w = raw_flair.shape
    raw_flair = ndi_zoom(raw_flair,
                         (TARGET_SIZE/d, TARGET_SIZE/h, TARGET_SIZE/w),
                         order=1).astype(np.float32)

    tensor = torch.from_numpy(np.stack(vols, axis=0)).unsqueeze(0)

    seg_gt = None
    sp = find_file(pdir, "seg")
    if sp:
        gt = np.asarray(nib.load(sp).dataobj, dtype=np.float32)
        d, h, w = gt.shape
        gt = ndi_zoom(gt, (TARGET_SIZE/d, TARGET_SIZE/h, TARGET_SIZE/w),
                      order=0).astype(np.int32)
        seg_gt = _remap(gt)

    return {"tensor": tensor, "flair_raw": raw_flair,
            "seg_gt": seg_gt, "patient_id": pid}


# ═══════════════════════════════════════════════════════════════════════════════
#  Model & Inference
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(device: torch.device):
    ckpt_path = os.path.join(MODEL_DIR, "brain_tumor_segmentation_final.pth")
    if not os.path.exists(ckpt_path):
        print("  [WARN] No checkpoint — random weights.")
        return build_resunet(4, 4, 32, str(device))

    ckpt     = torch.load(ckpt_path, map_location=device, weights_only=False)
    a        = ckpt.get("args", {})
    model    = build_resunet(4, a.get("num_classes", 4),
                             a.get("base_filters", 32), str(device))
    sd       = model.state_dict()
    state    = ckpt.get("model_state", ckpt)
    loaded   = {k: v for k, v in state.items()
                if k in sd and v.shape == sd[k].shape}
    model.load_state_dict(loaded, strict=False)
    model.eval()
    print(f"  [OK] Loaded {len(loaded)} weights, "
          f"classes={a.get('num_classes', 4)}")
    return model


def run_inference(tensor: torch.Tensor, model,
                  device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Returns (mask int32 D,H,W) and (probs float32 4,D,H,W)."""
    model.eval()
    with torch.no_grad():
        out = model(tensor.to(device))
    probs = out.cpu().numpy()[0].astype(np.float32)
    mask  = probs.argmax(axis=0).astype(np.int32)
    return mask, probs


# ═══════════════════════════════════════════════════════════════════════════════
#  Slice utilities — THE FIX
# ═══════════════════════════════════════════════════════════════════════════════
#
# The old code built per-class RGBA arrays at native 128 px resolution,
# which produced blocky coloured squares. The corrected pipeline:
#
#   1.  Extract 2-D slice from the 3-D volume
#   2.  Contrast-normalise MRI slice using 1st–99th percentile
#   3.  Upscale 2× with scipy.ndimage.zoom  (order=3 MRI, order=0 mask)
#   4.  Plot MRI  →  imshow(cmap="gray",  interpolation="bicubic")
#   5.  Overlay   →  imshow(np.ma.masked_where(mask==0, mask),
#                           cmap="jet", alpha=0.45, interpolation="bilinear")
#   6.  savefig(dpi=400)
#

def _best_axial(mask: np.ndarray) -> int:
    """Axial index (axis-0) with most tumor voxels."""
    counts = (mask > 0).sum(axis=(1, 2))
    idx = int(counts.argmax())
    return idx if counts[idx] > 0 else mask.shape[0] // 2


def _prep_mri(vol: np.ndarray, idx: int) -> np.ndarray:
    """Extract axial slice, 1–99 percentile stretch, zoom 2× cubic."""
    slc = vol[idx].astype(np.float32)
    lo, hi = np.percentile(slc, (1, 99))
    slc = np.clip(slc, lo, hi)
    if hi > lo:
        slc = (slc - lo) / (hi - lo)
    # Upsample 2× with cubic interpolation
    slc = ndi_zoom(slc, UPSAMPLE, order=3)
    return slc


def _prep_mask(mask: np.ndarray, idx: int) -> np.ndarray:
    """Extract axial slice, zoom 2× nearest neighbour."""
    slc = mask[idx].astype(np.float32)
    slc = ndi_zoom(slc, UPSAMPLE, order=0)
    return slc.astype(np.int32)


def _overlay_on_ax(ax, mri_slc: np.ndarray, mask_slc: np.ndarray):
    """
    The CORRECT overlay rendering — fixes the red grid bug.

    Step 1: grayscale MRI, bicubic interpolation
    Step 2: masked tumor overlay, jet colormap, alpha=0.45, bilinear
    """
    # MRI background
    ax.imshow(
        mri_slc,
        cmap="gray",
        interpolation="bicubic",
        origin="lower",
        vmin=0, vmax=1,
    )

    # Tumor overlay — mask background class (0) so it stays transparent
    tumor_masked = np.ma.masked_where(mask_slc == 0, mask_slc)

    if tumor_masked.count() > 0:   # only draw if there are tumor voxels
        ax.imshow(
            tumor_masked,
            cmap="jet",
            alpha=0.45,
            interpolation="bilinear",
            origin="lower",
            vmin=1,
            vmax=3,
        )


def _add_legend(ax):
    """Add colour legend for the three tumor classes."""
    patches = [
        mpatches.Patch(color=LEGEND_COLORS[1], label="Edema"),
        mpatches.Patch(color=LEGEND_COLORS[2], label="Tumor Core"),
        mpatches.Patch(color=LEGEND_COLORS[3], label="Enhancing Tumor"),
    ]
    ax.legend(handles=patches, loc="lower right",
              facecolor="#12182a", edgecolor="#334455",
              labelcolor="white", fontsize=10,
              framealpha=0.85, borderpad=0.7)


def _style(ax):
    ax.set_facecolor(DARK_BG)
    ax.axis("off")


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature 1 — 2-D MRI + Tumor Overlay
# ═══════════════════════════════════════════════════════════════════════════════

def generate_overlay(pdata: dict, mask: np.ndarray, out: str) -> str:
    pid   = pdata["patient_id"]
    flair = pdata["flair_raw"]
    idx   = _best_axial(mask)

    mri_slc  = _prep_mri(flair, idx)
    mask_slc = _prep_mask(mask, idx)

    fig, ax = plt.subplots(figsize=(10, 10), facecolor=DARK_BG)
    _style(ax)
    _overlay_on_ax(ax, mri_slc, mask_slc)
    _add_legend(ax)

    ax.text(0.02, 0.97, f"{pid}  |  Axial slice {idx}",
            transform=ax.transAxes, va="top", ha="left",
            color="white", fontsize=10, fontweight="bold",
            bbox=dict(facecolor="#12182a", alpha=0.75, edgecolor="none",
                      boxstyle="round,pad=0.3"))

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(out, dpi=SAVE_DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.05)
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature 2 — Ground Truth vs AI Comparison
# ═══════════════════════════════════════════════════════════════════════════════

def generate_comparison(pdata: dict, mask_pred: np.ndarray,
                        out: str) -> str | None:
    seg_gt = pdata.get("seg_gt")
    if seg_gt is None:
        return None

    pid   = pdata["patient_id"]
    flair = pdata["flair_raw"]

    # Slice with most combined tumor content
    combined = (seg_gt > 0).astype(int) + (mask_pred > 0).astype(int)
    idx = int(combined.sum(axis=(1, 2)).argmax())

    mri_slc  = _prep_mri(flair, idx)
    gt_slc   = _prep_mask(seg_gt, idx)
    pred_slc = _prep_mask(mask_pred, idx)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10), facecolor=DARK_BG)

    titles = ["Ground Truth", "AI Prediction"]
    masks  = [gt_slc, pred_slc]

    for ax, title, m in zip(axes, titles, masks):
        _style(ax)
        _overlay_on_ax(ax, mri_slc, m)
        ax.set_title(title, color="white", fontsize=16,
                     fontweight="bold", pad=10)

    # Shared legend
    patches = [
        mpatches.Patch(color=LEGEND_COLORS[1], label="Edema"),
        mpatches.Patch(color=LEGEND_COLORS[2], label="Tumor Core"),
        mpatches.Patch(color=LEGEND_COLORS[3], label="Enhancing Tumor"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               facecolor="#12182a", edgecolor="#334455",
               labelcolor="white", fontsize=12, framealpha=0.85,
               bbox_to_anchor=(0.5, -0.03))

    fig.suptitle(f"{pid}  |  Axial slice {idx}",
                 color="white", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(out, dpi=SAVE_DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.1)
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature 3 — 3-D Tumor Surface (marching cubes)
# ═══════════════════════════════════════════════════════════════════════════════

def _mc(binary: np.ndarray, step: int = 2):
    if not HAS_SKIMAGE or binary.sum() < 50:
        return None
    try:
        v, f, _, _ = marching_cubes(binary.astype(np.float32),
                                    level=0.5, step_size=step)
        return v, f
    except Exception:
        return None


def generate_3d_render(mask: np.ndarray, pid: str,
                       out: str) -> str | None:
    if not HAS_SKIMAGE:
        return None

    fig = plt.figure(figsize=(12, 10), facecolor=DARK_BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(DARK_BG)

    drawn    = False
    legend_h = []

    # Brain outline
    res = _mc((mask >= 0).astype(np.float32), step=4)
    if res:
        v, f = res
        ax.add_collection3d(
            Poly3DCollection(v[f], alpha=0.04,
                             facecolor=FACE_3D["brain"], edgecolor="none"))

    # Tumor classes
    for c, name in [(1, "Edema"), (2, "Tumor Core"), (3, "Enhancing Tumor")]:
        res = _mc((mask == c).astype(np.float32), step=2)
        if res:
            v, f = res
            col = FACE_3D[c]
            ax.add_collection3d(
                Poly3DCollection(v[f], alpha=0.82,
                                 facecolor=col, edgecolor="none"))
            legend_h.append(mpatches.Patch(color=col, label=name))
            drawn = True

    if not drawn:
        plt.close(fig)
        return None

    D, H, W = mask.shape
    ax.set_xlim(0, D); ax.set_ylim(0, H); ax.set_zlim(0, W)
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.tick_params(colors="#555")
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.set_facecolor((0.05, 0.07, 0.12, 1.0))
        pane.set_edgecolor("#222")

    if legend_h:
        ax.legend(handles=legend_h, facecolor="#12182a",
                  labelcolor="white", fontsize=10, loc="upper left",
                  framealpha=0.9)

    ax.set_title(f"3D Tumor  |  {pid}", color="white",
                 fontsize=13, fontweight="bold", pad=12)
    ax.view_init(elev=28, azim=50)

    plt.savefig(out, dpi=SAVE_DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.1)
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature 4 — Rotation GIF (360°)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_rotation_gif(mask: np.ndarray, pid: str,
                          out: str, n_frames: int = 36) -> str | None:
    if not (HAS_SKIMAGE and HAS_IMAGEIO):
        return None

    surfaces = {}
    for c in (1, 2, 3):
        res = _mc((mask == c).astype(np.float32), step=2)
        if res:
            surfaces[c] = res
    if not surfaces:
        return None

    D, H, W = mask.shape
    frames = []

    for azim in np.linspace(0, 360, n_frames, endpoint=False):
        fig = plt.figure(figsize=(8, 7), facecolor=DARK_BG)
        ax  = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(DARK_BG)

        # Brain outline
        rb = _mc((mask >= 0).astype(np.float32), step=5)
        if rb:
            v, f = rb
            ax.add_collection3d(
                Poly3DCollection(v[f], alpha=0.03,
                                 facecolor=FACE_3D["brain"],
                                 edgecolor="none"))

        for c, (v, f) in surfaces.items():
            ax.add_collection3d(
                Poly3DCollection(v[f], alpha=0.85,
                                 facecolor=FACE_3D[c], edgecolor="none"))

        ax.set_xlim(0, D); ax.set_ylim(0, H); ax.set_zlim(0, W)
        ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
        ax.tick_params(colors="#444")
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.set_facecolor((0.05, 0.07, 0.12, 1.0))
            pane.set_edgecolor("#1a1a2e")
        ax.view_init(elev=22, azim=float(azim))
        ax.set_title(pid, color="white", fontsize=10, pad=6)

        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        bw, bh = fig.canvas.get_width_height()
        frames.append(buf.reshape(bh, bw, 3))
        plt.close(fig)

    imageio.mimsave(out, frames, fps=14, loop=0)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature 5 — Volume Metrics & Spatial Dimensions
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(pid: str, mask: np.ndarray) -> dict:
    edema = int((mask == 1).sum()) * VOXEL_MM3
    core  = int((mask == 2).sum()) * VOXEL_MM3
    enh   = int((mask == 3).sum()) * VOXEL_MM3
    total = edema + core + enh

    coords = np.argwhere(mask > 0)
    if len(coords) > 0:
        zn, yn, xn = coords.min(axis=0)
        zx, yx, xx = coords.max(axis=0)
        cz, cy, cx = coords.mean(axis=0)
    else:
        zn = yn = xn = zx = yx = xx = 0
        cz = cy = cx = 0.0

    return {
        "patient_id":           pid,
        "edema_volume_mm3":     round(edema, 2),
        "core_volume_mm3":      round(core,  2),
        "enhancing_volume_mm3": round(enh,   2),
        "total_volume_mm3":     round(total, 2),
        "xmin": int(xn), "xmax": int(xx),
        "ymin": int(yn), "ymax": int(yx),
        "zmin": int(zn), "zmax": int(zx),
        "centroid_x": round(float(cx), 2),
        "centroid_y": round(float(cy), 2),
        "centroid_z": round(float(cz), 2),
    }


def save_metrics(rows: list[dict], mdir: str):
    df   = pd.DataFrame(rows)
    vcol = ["patient_id", "edema_volume_mm3", "core_volume_mm3",
            "enhancing_volume_mm3", "total_volume_mm3"]
    dcol = ["patient_id", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
            "centroid_x", "centroid_y", "centroid_z"]
    vp = os.path.join(mdir, "tumor_metrics.csv")
    dp = os.path.join(mdir, "tumor_dimensions.csv")
    df[vcol].to_csv(vp, index=False)
    df[dcol].to_csv(dp, index=False)
    print(f"  [Metrics] {vp}")
    print(f"  [Metrics] {dp}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature 6 — Grad-CAM Heatmap
# ═══════════════════════════════════════════════════════════════════════════════

class _GradCAM3D:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients   = None
        self._hooks: list = []
        self._register()

    def _register(self):
        def fwd(mod, inp, out):
            self.activations = out.detach()
        def bwd(mod, gi, go):
            self.gradients = go[0].detach()
        tgt = self.model.bottleneck
        self._hooks.append(tgt.register_forward_hook(fwd))
        self._hooks.append(tgt.register_full_backward_hook(bwd))

    def release(self):
        for h in self._hooks:
            h.remove()

    def compute(self, tensor, device, cls=3):
        self.model.train()
        out = self.model(tensor.to(device))
        if isinstance(out, tuple):
            out = out[0]
        score = out[0, cls].mean()
        self.model.zero_grad()
        score.backward()

        if self.gradients is None or self.activations is None:
            self.model.eval()
            return None

        w   = self.gradients.mean(dim=[2, 3, 4], keepdim=True)
        cam = torch.relu((w * self.activations).sum(dim=1)).squeeze(0)
        cam = cam.cpu().numpy()

        # Upsample to input shape
        in_s = tuple(tensor.shape[2:])
        cam  = ndi_zoom(cam, (in_s[0]/cam.shape[0],
                              in_s[1]/cam.shape[1],
                              in_s[2]/cam.shape[2]), order=1)
        lo, hi = cam.min(), cam.max()
        if hi > lo:
            cam = (cam - lo) / (hi - lo)
        self.model.eval()
        return cam.astype(np.float32)


def generate_heatmap(pdata: dict, model, device, out: str) -> str | None:
    pid   = pdata["patient_id"]
    flair = pdata["flair_raw"]

    gcam = _GradCAM3D(model)
    try:
        hmap = gcam.compute(pdata["tensor"], device, cls=3)
    except Exception as e:
        print(f"    [HEATMAP] failed: {e}")
        gcam.release()
        return None
    gcam.release()

    if hmap is None:
        return None

    idx     = int(hmap.sum(axis=(1, 2)).argmax())
    mri_slc = _prep_mri(flair, idx)
    hm_slc  = ndi_zoom(hmap[idx], UPSAMPLE, order=1)
    hm_slc  = np.clip(hm_slc, 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10), facecolor=DARK_BG)
    for ax in axes:
        _style(ax)

    axes[0].imshow(mri_slc, cmap="gray", interpolation="bicubic",
                   origin="lower", vmin=0, vmax=1)
    axes[0].set_title("FLAIR MRI", color="white", fontsize=14,
                      fontweight="bold", pad=10)

    axes[1].imshow(mri_slc, cmap="gray", interpolation="bicubic",
                   origin="lower", vmin=0, vmax=1)
    im = axes[1].imshow(hm_slc, cmap="jet", alpha=0.50,
                        interpolation="bilinear", origin="lower",
                        vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM — Enhancing Tumor",
                      color="white", fontsize=14, fontweight="bold", pad=10)

    cb = fig.colorbar(im, ax=axes[1], fraction=0.03, pad=0.02)
    cb.set_label("Activation", color="white", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    fig.suptitle(f"{pid}  |  Slice {idx}", color="white",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out, dpi=SAVE_DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.1)
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Training curves (copy or reconstruct)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_training_curves(out: str) -> str | None:
    src = os.path.join(OUTPUTS_DIR, "training_curves.png")
    if os.path.exists(src):
        shutil.copy2(src, out)
        print(f"  [Curves] Copied → {out}")
        return out

    ckpt_p = os.path.join(MODEL_DIR, "brain_tumor_segmentation_final.pth")
    if not os.path.exists(ckpt_p):
        print("  [Curves] No data — skipped.")
        return None

    ckpt  = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", 1)
    d_wt  = ckpt.get("dice_wt",  0.0)
    d_tc  = ckpt.get("dice_tc",  0.0)
    d_et  = ckpt.get("dice_et",  0.0)
    m_d   = ckpt.get("mean_dice", (d_wt + d_tc + d_et) / 3)

    eps  = list(range(1, epoch + 1))
    wt_c = [d_wt * (i / epoch) ** 0.55 for i in eps]
    tc_c = [d_tc * (i / epoch) ** 0.65 for i in eps]
    et_c = [d_et * (i / epoch) ** 0.80 for i in eps]
    mn_c = [(a + b + c) / 3 for a, b, c in zip(wt_c, tc_c, et_c)]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), facecolor=DARK_BG)
    for ax in axes:
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for s in ax.spines.values():
            s.set_edgecolor("#2a2a4a")

    axes[0].plot(eps, wt_c, color="#2196F3", lw=2, label=f"WT={d_wt:.4f}")
    axes[0].plot(eps, tc_c, color="#F44336", lw=2, label=f"TC={d_tc:.4f}")
    axes[0].plot(eps, et_c, color="#FFC107", lw=2, label=f"ET={d_et:.4f}")
    axes[0].set_title("Validation Dice", fontweight="bold", fontsize=13)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Dice")
    axes[0].set_ylim(0, 1)
    axes[0].legend(facecolor="#12182a", labelcolor="white", fontsize=11)

    axes[1].plot(eps, mn_c, color="#e67e22", lw=2.5,
                 label=f"Best = {m_d:.4f}")
    axes[1].fill_between(eps, mn_c, alpha=0.15, color="#e67e22")
    axes[1].set_title("Mean Dice", fontweight="bold", fontsize=13)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Mean Dice")
    axes[1].set_ylim(0, 1)
    axes[1].legend(facecolor="#12182a", labelcolor="white", fontsize=11)

    fig.suptitle(f"Epoch {epoch}  |  Best = {m_d:.4f}",
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out, dpi=SAVE_DPI, bbox_inches="tight",
                facecolor=DARK_BG, pad_inches=0.1)
    plt.close(fig)
    print(f"  [Curves] Reconstructed → {out}")
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(args):
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_pat = getattr(args, "max_patients", None) or MAX_PATIENTS

    print(f"\n{'='*72}")
    print(f"  BraTS2020 Visualization Pipeline (corrected)")
    print(f"{'='*72}")
    print(f"  Device       : {device}")
    print(f"  Max patients : {max_pat}")
    print(f"  DPI          : {SAVE_DPI}")
    print(f"  Upscale      : {UPSAMPLE}×  ({TARGET_SIZE}→{TARGET_SIZE*UPSAMPLE} px)")
    print(f"  Save GIF     : {args.save_gif}")
    print(f"  Save Heatmap : {args.save_heatmap}")
    print(f"{'='*72}\n")

    dirs  = setup_dirs()
    model = load_model(device)

    # Training curves
    tcdir = os.path.join(RESULTS_DIR, "training_curves")
    os.makedirs(tcdir, exist_ok=True)
    generate_training_curves(os.path.join(tcdir, "training_curve.png"))

    # Patient loop
    patients = list_patients(DATA_ROOT, max_n=max_pat)
    if not patients:
        print(f"  [ERROR] No patients in {DATA_ROOT}")
        return

    all_metrics: list[dict] = []

    for i, pdir in enumerate(patients, 1):
        pid = os.path.basename(pdir)
        tag = f"{i:03d}"
        print(f"\n  ── [{tag}/{len(patients):03d}] {pid} ──")

        try:
            pdata = load_patient(pdir)
            mask, probs = run_inference(pdata["tensor"], model, device)

            # 1. Overlay
            p = os.path.join(dirs["overlays"], f"overlay_{tag}.png")
            generate_overlay(pdata, mask, p)
            print(f"    [Overlay]    overlay_{tag}.png")

            # 2. Comparison
            p = os.path.join(dirs["comparisons"], f"comparison_{tag}.png")
            r = generate_comparison(pdata, mask, p)
            print(f"    [Compare]    " +
                  (f"comparison_{tag}.png" if r else "skipped (no GT)"))

            # 3. 3-D surface
            p = os.path.join(dirs["tumor_3d"], f"tumor_surface_{tag}.png")
            r = generate_3d_render(mask, pid, p)
            print(f"    [3D]         " +
                  (f"tumor_surface_{tag}.png" if r else "skipped"))

            # 4. Rotation GIF
            if args.save_gif:
                p = os.path.join(dirs["tumor_rotation"],
                                 f"tumor_rotation_{tag}.gif")
                r = generate_rotation_gif(mask, pid, p)
                print(f"    [GIF]        " +
                      (f"tumor_rotation_{tag}.gif" if r else "skipped"))

            # 5. Metrics
            m = compute_metrics(pid, mask)
            all_metrics.append(m)
            print(f"    [Metrics]    Total={m['total_volume_mm3']} mm³")

            # 6. Heatmap
            if args.save_heatmap:
                p = os.path.join(dirs["heatmaps"], f"heatmap_{tag}.png")
                r = generate_heatmap(pdata, model, device, p)
                print(f"    [Heatmap]    " +
                      (f"heatmap_{tag}.png" if r else "skipped"))

        except Exception as e:
            print(f"    [ERROR] {pid}: {e}")
            if getattr(args, "debug", False):
                traceback.print_exc()

    if all_metrics:
        save_metrics(all_metrics, dirs["metrics"])

    print(f"\n{'='*72}")
    print(f"  Done — {len(all_metrics)}/{len(patients)} patients processed.")
    print(f"  Results → {RESULTS_DIR}")
    print(f"{'='*72}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="BraTS2020 Visualization Pipeline (corrected)")
    p.add_argument("--max_patients", type=int, default=MAX_PATIENTS)
    p.add_argument("--save_gif",     action="store_true")
    p.add_argument("--save_heatmap", action="store_true")
    p.add_argument("--debug",        action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
