"""
render_3d.py — 3D Tumor Surface Rendering + Rotation GIF
==========================================================
Uses marching cubes for surface extraction.
"""

from __future__ import annotations

import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG

try:
    from skimage.measure import marching_cubes
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

FACE_3D = {
    "brain": (0.82, 0.82, 0.82),
    1:       (0.13, 0.59, 0.95),   # blue
    2:       (0.96, 0.26, 0.21),   # red
    3:       (1.00, 0.84, 0.00),   # yellow
}
LABELS = {1: "Edema", 2: "Tumor Core", 3: "Enhancing Tumor"}


def _mc(binary: np.ndarray, step: int = 2):
    if not HAS_SKIMAGE or binary.sum() < 50:
        return None
    try:
        v, f, _, _ = marching_cubes(binary.astype(np.float32),
                                    level=0.5, step_size=step)
        return v, f
    except Exception:
        return None


def render_tumor_surface(mask: np.ndarray, patient_id: str,
                         out_path: str) -> str | None:
    """Static 3D surface render. Returns path or None."""
    if not HAS_SKIMAGE:
        return None

    fig = plt.figure(figsize=(12, 10), facecolor=CFG.dark_bg)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(CFG.dark_bg)

    drawn, legend_h = False, []

    # Brain silhouette
    res = _mc((mask >= 0).astype(np.float32), step=4)
    if res:
        v, f = res
        ax.add_collection3d(
            Poly3DCollection(v[f], alpha=0.04,
                             facecolor=FACE_3D["brain"], edgecolor="none"))

    for c in (1, 2, 3):
        res = _mc((mask == c).astype(np.float32), step=2)
        if res:
            v, f = res
            col = FACE_3D[c]
            ax.add_collection3d(
                Poly3DCollection(v[f], alpha=0.82,
                                 facecolor=col, edgecolor="none"))
            legend_h.append(mpatches.Patch(color=col, label=LABELS[c]))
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

    ax.set_title(f"3D Tumor  |  {patient_id}", color="white",
                 fontsize=13, fontweight="bold", pad=12)
    ax.view_init(elev=28, azim=50)

    plt.savefig(out_path, dpi=CFG.save_dpi, bbox_inches="tight",
                facecolor=CFG.dark_bg, pad_inches=0.1)
    plt.close(fig)
    return out_path


def render_rotation_gif(mask: np.ndarray, patient_id: str,
                        out_path: str, n_frames: int = 36) -> str | None:
    """360° rotation GIF around the Z axis."""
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
        fig = plt.figure(figsize=(8, 7), facecolor=CFG.dark_bg)
        ax  = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(CFG.dark_bg)

        rb = _mc((mask >= 0).astype(np.float32), step=5)
        if rb:
            v, f = rb
            ax.add_collection3d(
                Poly3DCollection(v[f], alpha=0.03,
                                 facecolor=FACE_3D["brain"], edgecolor="none"))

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
        ax.set_title(patient_id, color="white", fontsize=10, pad=6)

        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        bw, bh = fig.canvas.get_width_height()
        frames.append(buf.reshape(bh, bw, 3))
        plt.close(fig)

    imageio.mimsave(out_path, frames, fps=14, loop=0)
    return out_path
