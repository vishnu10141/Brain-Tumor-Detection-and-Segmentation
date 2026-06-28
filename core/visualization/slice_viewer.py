"""
slice_viewer.py — Multi-plane Slice Viewer
============================================
Generates axial/coronal/sagittal slice montages for interactive viewing.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import zoom as ndi_zoom

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.visualization.overlays import style_ax, overlay_on_ax, add_legend

UPS = CFG.upsample_factor


def _slice_and_upscale(vol, idx, plane="axial"):
    """Extract a 2D slice along the given plane and upscale."""
    if plane == "axial":
        slc = vol[idx]
    elif plane == "coronal":
        slc = vol[:, idx, :]
    elif plane == "sagittal":
        slc = vol[:, :, idx]
    else:
        raise ValueError(f"Unknown plane: {plane}")
    slc = slc.astype(np.float32)
    slc = ndi_zoom(slc, UPS, order=3)
    lo, hi = np.percentile(slc, (1, 99))
    slc = np.clip(slc, lo, hi)
    if hi > lo:
        slc = (slc - lo) / (hi - lo)
    return slc


def _mask_slice(mask, idx, plane="axial"):
    if plane == "axial":
        slc = mask[idx]
    elif plane == "coronal":
        slc = mask[:, idx, :]
    elif plane == "sagittal":
        slc = mask[:, :, idx]
    else:
        raise ValueError(f"Unknown plane: {plane}")
    return ndi_zoom(slc.astype(np.float32), UPS, order=0).astype(np.int32)


def generate_triplane_view(flair: np.ndarray, mask: np.ndarray,
                           patient_id: str, out_path: str,
                           axial_idx: int | None = None,
                           coronal_idx: int | None = None,
                           sagittal_idx: int | None = None) -> str:
    """
    Generate a 3-panel triplane view (axial, coronal, sagittal).
    If indices are None, use the midpoint of each axis.
    """
    D, H, W = mask.shape
    if axial_idx is None:
        counts = (mask > 0).sum(axis=(1, 2))
        axial_idx = int(counts.argmax()) if counts.max() > 0 else D // 2
    if coronal_idx is None:
        counts = (mask > 0).sum(axis=(0, 2))
        coronal_idx = int(counts.argmax()) if counts.max() > 0 else H // 2
    if sagittal_idx is None:
        counts = (mask > 0).sum(axis=(0, 1))
        sagittal_idx = int(counts.argmax()) if counts.max() > 0 else W // 2

    fig, axes = plt.subplots(1, 3, figsize=(30, 10), facecolor=CFG.dark_bg)
    planes = [
        ("axial", axial_idx),
        ("coronal", coronal_idx),
        ("sagittal", sagittal_idx),
    ]

    for ax, (plane, pidx) in zip(axes, planes):
        style_ax(ax)
        mri_slc = _slice_and_upscale(flair, pidx, plane)
        msk_slc = _mask_slice(mask, pidx, plane)
        overlay_on_ax(ax, mri_slc, msk_slc)
        ax.set_title(f"{plane.title()} — Slice {pidx}",
                     color="white", fontsize=14, fontweight="bold", pad=10)

    add_legend(axes[2])
    fig.suptitle(patient_id, color="white", fontsize=16,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=CFG.save_dpi, bbox_inches="tight",
                facecolor=CFG.dark_bg, pad_inches=0.1)
    plt.close(fig)
    return out_path
