"""
visualization.py - Ultra-HD Radiology Visualization Pipeline
=============================================================
DEFINITIVE FINAL — Every function signature matches exact app.py call sites.

Return type contract (based on app.py analysis):
  st.pyplot()       at L516,572,590,629      -> matplotlib.figure.Figure
  st.plotly_chart()  at L559,646,675,716,723,755 -> plotly.graph_objects.Figure
"""

from __future__ import annotations
import io
import hashlib
from typing import Optional
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image


# ===========================================================================
# CONSTANTS — Dark Clinical Theme (Hospital-Grade)
# ===========================================================================
BG_COLOR = "#0F172A"        # Dark navy background
SIDEBAR_BG = "#0B0F19"      # Black sidebar
ACCENT_BLUE = "#3B82F6"     # Bright medical blue (readable on dark)
ACCENT_TEAL = "#14B8A6"     # Bright teal accent (readable on dark)
TEXT_COLOR = "#F1F5F9"       # White heading text
TEXT_SECONDARY = "#94A3B8"   # Muted secondary text
SURFACE_MPL = (30/255, 41/255, 59/255, 0.75)  # Matplotlib panels
SURFACE_PLOTLY = 'rgba(30, 41, 59, 0.75)'       # Plotly panels
BORDER_MPL = (255/255, 255/255, 255/255, 0.10)  # Matplotlib borders
BORDER_PLOTLY = 'rgba(255, 255, 255, 0.10)'     # Plotly borders

SEG_COLORS = {
    1: (0, 255, 0),      # Necrotic Core  -> Green  (BraTS label 1)
    2: (255, 255, 0),    # Edema          -> Yellow (BraTS label 2→remapped 2)
    3: (255, 0, 0),      # Enhancing      -> Red    (BraTS label 4→remapped 3)
    4: (255, 0, 0),      # Enhancing alias
}

_SHARPEN_KERNEL = np.array(
    [[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]], dtype=np.float32
)

BRATS_LABEL_MAP = {
    0: "Background",
    1: "Necrotic Core",
    2: "Peritumoral Edema",
    3: "Enhancing Tumor",
    4: "Enhancing Tumor",
}


# ===========================================================================
# CLINICAL EXPLAINABILITY — 3-LAYER COMPOSITOR
# ===========================================================================
# Production-grade clinical visualization pipeline.
# NO raw heatmaps, NO full-brain activations, NO blob-like overlays.
#
# Layer 1: Segmentation overlay (soft transparent tumor colors)
# Layer 2: Refined importance (Grad-CAM masked strictly to tumor region)
# Layer 3: Boundary edges (cyan Canny contours with glow)
# ===========================================================================

# Clinical segmentation colors — aligned with BraTS label remapping:
#   BraTS raw: 1=NCR/NET, 2=ED, 4=ET
#   Remapped:  1=Core,    2=Edema, 3=Enhancing
_CLINICAL_SEG_COLORS = {
    1: (0, 255, 0),      # Necrotic Core → Green   (#00FF00)
    2: (255, 255, 0),    # Edema         → Yellow  (#FFFF00)
    3: (255, 0, 0),      # Enhancing     → Red     (#FF0000)
    4: (255, 0, 0),      # Enhancing alias
}


# ===========================================================================
# ANTI-ALIASED MASK SYSTEM -- one-hot split, per-channel blur, normalize
# (Defined before _render_seg_overlay which depends on it)
# ===========================================================================
def _upscale_mask_antialiased(mask_u8, target_shape):
    """Anti-aliased mask upscaling with one-hot channel isolation.

    Prevents class bleeding by:
      1. Split mask into one-hot binary channels per label
      2. Gaussian blur each channel SEPARATELY
      3. Normalize (softmax-like) so channels sum to 1.0
      4. Recombine via argmax for crisp label assignment

    Returns: (mask_labels, alpha_channels)
      mask_labels  -- int array of winning labels (H, W)
      alpha_channels -- dict {label: float array} for soft blending at edges
    """
    h_target, w_target = target_shape[:2]
    h_src, w_src = mask_u8.shape[:2]

    if h_src != h_target or w_src != w_target:
        mask_up = cv2.resize(mask_u8, (w_target, h_target),
                             interpolation=cv2.INTER_NEAREST)
    else:
        mask_up = mask_u8.copy()

    labels = [1, 2, 3]
    channels = {}
    for label in labels:
        ch = (mask_up == label).astype(np.float32)
        if ch.any():
            ch = cv2.GaussianBlur(ch, (5, 5), sigmaX=1.0)
        channels[label] = ch

    # Softmax-like normalization: prevents class bleeding
    total = sum(channels.values()) + 1e-8
    for label in labels:
        channels[label] = channels[label] / total

    # Recombine: argmax for crisp labels
    stacked = np.stack([channels[l] for l in labels], axis=-1)
    has_tumor = (mask_up > 0)
    winner = np.argmax(stacked, axis=-1) + 1
    result = np.where(has_tumor, winner, 0).astype(np.uint8)

    # Mask alignment validation (critical for reviewers)
    assert result.shape == (h_target, w_target), \
        f"Mask shape {result.shape} != target {(h_target, w_target)}"

    return result, channels


def _edge_glow_overlay(canvas, mask_u8, glow_radius=4, glow_alpha=0.12):
    """Edge-aware glow: soft color diffusion around tumor boundaries.

    Kept SUBTLE (alpha 0.10-0.15, small radius) to look premium,
    not 'fake AI effect'. Per-class colored glow for radiology look.
    """
    result = canvas.copy().astype(np.float32)
    glow_colors = {
        1: np.array([0, 255, 0], dtype=np.float32),
        2: np.array([255, 255, 0], dtype=np.float32),
        3: np.array([255, 0, 0], dtype=np.float32),
    }
    glow_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (glow_radius * 2 + 1, glow_radius * 2 + 1)
    )

    for label, glow_color in glow_colors.items():
        class_bin = (mask_u8 == label).astype(np.uint8) * 255
        if not class_bin.any():
            continue
        edges = cv2.Canny(class_bin, 50, 150)
        glow_band = cv2.dilate(edges, glow_kernel, iterations=1)
        glow_band = cv2.GaussianBlur(glow_band.astype(np.float32), (0, 0),
                                      sigmaX=glow_radius * 0.7)
        glow_max = glow_band.max()
        if glow_max > 0:
            glow_band = glow_band / glow_max
        glow_mask = (glow_band > 0.05) & (mask_u8 != label)
        if not glow_mask.any():
            continue
        alpha_map = glow_band[glow_mask] * glow_alpha
        alpha_map = alpha_map[:, np.newaxis]
        result[glow_mask] = (1.0 - alpha_map) * result[glow_mask] + alpha_map * glow_color

    return np.clip(result, 0, 255).astype(np.uint8)


def _apply_depth_shading(canvas, mask_u8, intensity=0.08):
    """Depth-style shading inside tumor regions for 3D perception.

    Uses distance transform for intensity gradient:
      - Center of tumor = slightly brighter
      - Edges = slightly darker

    IMPORTANT: Only applied INSIDE segmentation regions.
    Intensity kept at 5-10% to avoid distorting medical meaning.
    """
    result = canvas.copy().astype(np.float32)

    for label in [1, 2, 3]:
        region = (mask_u8 == label).astype(np.uint8)
        if not region.any():
            continue
        dist = cv2.distanceTransform(region, cv2.DIST_L2, 3)
        dist = dist / (dist.max() + 1e-8)
        dist = cv2.GaussianBlur(dist, (0, 0), sigmaX=2.0)
        # Subtle shading: 5-10% variation only inside tumor
        shade = intensity * dist
        region_mask = region > 0
        for c in range(3):
            result[region_mask, c] = np.clip(
                result[region_mask, c] * (1.0 + shade[region_mask]), 0, 255)

    return np.clip(result, 0, 255).astype(np.uint8)


def _render_seg_overlay(mri_u8, mask_u8, seg_alpha=0.20):
    """Anti-aliased segmentation overlay -- low opacity, texture visible.

    Colors: Core (1) = Green, Edema (2) = Yellow, Enhancing (3) = Red
    """
    if mri_u8.ndim == 2:
        base = cv2.cvtColor(mri_u8, cv2.COLOR_GRAY2RGB)
    else:
        base = mri_u8.copy()

    aa_mask, aa_channels = _upscale_mask_antialiased(mask_u8, base.shape)

    # Texture-aware overlay (low fill, MRI texture visible underneath)
    base_norm = base.astype(np.float32) / 255.0
    result = base.astype(np.float32)
    for label, colour in _CLINICAL_SEG_COLORS.items():
        if label not in aa_channels:
            continue
        soft_alpha = aa_channels.get(label, np.zeros(base.shape[:2], np.float32))
        region = soft_alpha > 0.01
        if not region.any():
            continue
        clr = np.array(colour, dtype=np.float32)
        px_alpha = (soft_alpha[region] * seg_alpha)[:, np.newaxis]
        blended = (1.0 - px_alpha) * result[region] + px_alpha * clr
        tex_mod = 0.9 + 0.1 * base_norm[region]
        result[region] = blended * tex_mod

    return np.clip(result, 0, 255).astype(np.uint8)


def _render_refined_importance(canvas, cam_float, mask_u8, imp_alpha=0.25):
    """LAYER 2: Refined importance — Grad-CAM masked strictly to tumor region.

    Mandatory pipeline (per spec):
      1. cam = normalize(cam)                   → [0, 1]
      2. cam = cam * (segmentation_mask > 0)     → tumor-only
      3. cam = GaussianBlur(cam, sigma=1.2)      → smooth
      4. cam[cam < percentile(cam, 70)] = 0      → threshold
      5. overlay with inferno colormap at α≈0.25 → subtle

    NO activation outside tumor. NO scattered pixels.
    """
    cam = np.asarray(cam_float, dtype=np.float32).copy()
    # Step 1: Normalize to [0, 1]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    h, w = canvas.shape[:2]
    if cam.shape[0] != h or cam.shape[1] != w:
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)

    # Step 2: Mask strictly to tumor region — ZERO outside segmentation
    tumor_mask_f = (mask_u8 > 0).astype(np.float32)
    cam = cam * tumor_mask_f

    # Step 3: Gaussian smooth (sigma=1.2)
    cam = cv2.GaussianBlur(cam, (0, 0), sigmaX=1.2)

    # Re-enforce tumor mask after blur (prevents bleeding outside)
    cam = cam * tumor_mask_f

    # Step 4: 70th percentile threshold
    if (cam > 0).any():
        thresh = np.percentile(cam[cam > 0], 70)
        cam[cam < thresh] = 0.0

    # Morphological cleanup — remove any remaining scattered pixels
    cam_bin = (cam > 0).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    cam_bin = cv2.morphologyEx(cam_bin, cv2.MORPH_OPEN, k3)
    cam_bin = cv2.morphologyEx(cam_bin, cv2.MORPH_CLOSE, k3)
    cam = cam * cam_bin.astype(np.float32)

    # Renormalize cleaned map
    cmax = cam.max()
    if cmax > 1e-8:
        cam = cam / cmax

    # Apply inferno colormap via LUT
    import matplotlib.cm as mcm
    cmap_fn = mcm.get_cmap("inferno")
    lut = (cmap_fn(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    cam_u8 = np.clip(cam * 255, 0, 255).astype(np.uint8)
    heat_rgb = lut[cam_u8]

    # Step 5: Subtle alpha blend onto canvas — only where active
    base_f = canvas.astype(np.float32)
    heat_f = heat_rgb.astype(np.float32)
    active = (cam > 0).astype(np.float32)[:, :, np.newaxis]
    blended = active * ((1.0 - imp_alpha) * base_f + imp_alpha * heat_f) + \
              (1.0 - active) * base_f
    return np.clip(blended, 0, 255).astype(np.uint8)


def _render_tumor_edges(canvas, mask_u8, edge_color=(0, 255, 255),
                         thickness=2, glow=True):
    """LAYER 3: Anti-aliased Canny edges with per-class color glow.

    Enhanced edge rendering:
      - Per-class colored glow (not just cyan) for radiology-grade look
      - Gaussian-diffused glow band around edges
      - Crisp cyan edge line with anti-aliased contours (LINE_AA)
    """
    result = canvas.copy()
    tumor_bin = (mask_u8 > 0).astype(np.uint8) * 255
    if not tumor_bin.any():
        return result

    # Per-class glow colors matching segmentation
    _glow_lut = {
        1: np.array([0, 200, 0], dtype=np.float32),      # Green glow
        2: np.array([200, 200, 0], dtype=np.float32),     # Yellow glow
        3: np.array([200, 0, 0], dtype=np.float32),       # Red glow
    }

    for label in [1, 2, 3]:
        class_bin = (mask_u8 == label).astype(np.uint8) * 255
        if not class_bin.any():
            continue
        class_edges = cv2.Canny(class_bin, 50, 150)

        # Enhanced glow: per-class color diffusion
        if glow:
            glow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            glow_edges = cv2.dilate(class_edges, glow_kernel, iterations=1)
            # Gaussian diffusion for smooth glow
            glow_float = cv2.GaussianBlur(glow_edges.astype(np.float32),
                                           (0, 0), sigmaX=2.0)
            glow_max = glow_float.max()
            if glow_max > 0:
                glow_float = glow_float / glow_max
            glow_active = glow_float > 0.05
            glow_clr = _glow_lut.get(label, np.array(edge_color, np.float32))
            alpha_g = (glow_float[glow_active] * 0.25)[:, np.newaxis]
            result_f = result.astype(np.float32)
            result_f[glow_active] = (1.0 - alpha_g) * result_f[glow_active] + alpha_g * glow_clr
            result = np.clip(result_f, 0, 255).astype(np.uint8)

        # Anti-aliased contour lines via cv2.drawContours with LINE_AA
        contours, _ = cv2.findContours(class_edges, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(result, contours, -1, edge_color, thickness,
                          lineType=cv2.LINE_AA)

    return result


def render_clinical_explainability(mri_slice, mask_slice, cam_slice,
                                    seg_alpha=0.25, imp_alpha=0.35):
    """4-panel clinical explainability -- clean, non-overlapping.

    Returns: (raw_mri, seg_overlay, heatmap_overlay, combined)
    All four are uint8 RGB arrays ready for st.image().

    Panel layout (each communicates ONE purpose):
      1. Raw enhanced MRI (no overlays)
      2. MRI + Segmentation only (20-25% alpha, low opacity)
      3. MRI + Heatmap only (30-40% alpha, no segmentation)
      4. Combined: contour-only segmentation + heatmap (minimal overlap)
    """
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)

    # Prepare mask -- upscale to match enhanced image
    mask_u = np.asarray(mask_slice).astype(np.uint8)
    if mask_u.shape != img.shape[:2]:
        mask_u = cv2.resize(mask_u, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)

    # Panel 1: Clean MRI (no overlays at all)
    if img.ndim == 2:
        mri_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        mri_rgb = img.copy()

    # Panel 2: MRI + Segmentation only (texture-aware, low alpha)
    seg_overlay = _render_seg_overlay(img, mask_u, seg_alpha=seg_alpha)
    seg_overlay = _render_tumor_edges(seg_overlay, mask_u, thickness=1, glow=False)

    # Panel 3: MRI + Heatmap only (no segmentation -- clear separation)
    heatmap_overlay = _render_refined_importance(mri_rgb.copy(), cam_slice,
                                                  mask_u, imp_alpha=imp_alpha)

    # Panel 4: Combined -- contours-only segmentation + heatmap
    # Use heatmap as base, add thin contours on top (no filled seg overlay)
    combined = _render_refined_importance(mri_rgb.copy(), cam_slice,
                                           mask_u, imp_alpha=imp_alpha * 0.8)
    combined = _render_tumor_edges(combined, mask_u, thickness=1, glow=False)

    return mri_rgb, seg_overlay, heatmap_overlay, combined
# ===========================================================================
# INTERNAL HELPERS
# ===========================================================================
def _np_hash(arr):
    return hashlib.md5(np.ascontiguousarray(arr)).hexdigest()


def _safe_uint8(image):
    arr = np.asarray(image).copy()
    if arr.dtype == np.bool_:
        return (arr * 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax > vmin:
            arr = (arr - vmin) / (vmax - vmin)
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.dtype != np.uint8:
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax > vmin:
            return ((arr.astype(np.float64) - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        return np.zeros_like(arr, dtype=np.uint8)
    return arr


def _apply_clahe(img_u8):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if img_u8.ndim == 2:
        return clahe.apply(img_u8)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)


def _gamma_correct(img_u8, gamma=1.2):
    f = img_u8.astype(np.float32) / 255.0
    f = np.power(np.clip(f, 0.0, 1.0), 1.0 / gamma)
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)



def _build_brain_mask(gray_u8):
    """Isolate brain region from black background using Otsu + morphology."""
    _, mask = cv2.threshold(gray_u8, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


# Max upscale: 4x capped at 768px (BraTS 240px -> 768px optimum)
_MAX_UPSCALE_FACTOR = 4


def _enhance_impl(image):
    """Clinical MRI display — matches triplanar rendering quality.

    Pipeline:
      1. Float conversion + p2/p98 windowing on brain pixels only
      2. Lanczos upscale to 768px
      3. Bilateral filter (edge-preserving smooth — same as triplanar view)

    No CLAHE, no artificial noise, no brain mask edge artifacts.
    """
    arr = np.asarray(image, dtype=np.float32).copy()
    if arr.ndim == 3:
        arr = arr[:, :, 0] if arr.shape[2] == 1 else np.mean(arr, axis=2)

    # Step 1: Clinical windowing on non-zero (brain) pixels only
    nonzero = arr[arr > 0]
    if nonzero.size > 10:
        p2, p98 = np.percentile(nonzero, (2, 98))
        arr = np.clip((arr - p2) / (p98 - p2 + 1e-8), 0, 1)
    else:
        vmax = arr.max()
        if vmax > 0:
            arr = arr / vmax

    # Convert to uint8
    img = (arr * 255).astype(np.uint8)

    # Step 2: Lanczos resize to 768px
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim < 768:
        scale = 768.0 / max_dim
        new_h = int(round(h * scale))
        new_w = int(round(w * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Step 3: Bilateral filter — edge-preserving smoothing
    # Same technique as triplanar view: cleans interpolation artifacts,
    # preserves brain edges, gives natural tissue appearance
    img = cv2.bilateralFilter(img, d=5, sigmaColor=40, sigmaSpace=40)

    return img



def _overlay_impl(mri, mask, alpha=0.5):
    """Segmentation color overlay on MRI with anti-aliased mask edges.

    Uses one-hot mask anti-aliasing for smooth, non-pixelated boundaries.
    Returns uint8 RGB array.
    """
    mri_u8 = _safe_uint8(mri)
    mask_u8 = np.asarray(mask).astype(np.uint8)
    if mri_u8.ndim == 2:
        base = cv2.cvtColor(mri_u8, cv2.COLOR_GRAY2RGB)
    elif mri_u8.ndim == 3 and mri_u8.shape[2] == 1:
        base = cv2.cvtColor(mri_u8[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        base = mri_u8.copy()

    aa_mask, aa_channels = _upscale_mask_antialiased(mask_u8, base.shape)

    # Alignment assertion
    assert aa_mask.shape == base.shape[:2], \
        f"Mask {aa_mask.shape} != image {base.shape[:2]}"

    # Normalize base for texture modulation (0-1 range)
    base_norm = base.astype(np.float32) / 255.0

    result = base.astype(np.float32)
    for label, colour in SEG_COLORS.items():
        if label not in aa_channels:
            continue
        soft_alpha = aa_channels.get(label, np.zeros(base.shape[:2], np.float32))
        region = soft_alpha > 0.01
        if not region.any():
            continue
        clr = np.array(colour, dtype=np.float32)
        px_alpha = (soft_alpha[region] * alpha)[:, np.newaxis]
        blended = (1.0 - px_alpha) * result[region] + px_alpha * clr
        # Texture-aware: segmentation inherits MRI texture (looks embedded)
        tex_mod = 0.9 + 0.1 * base_norm[region]
        result[region] = blended * tex_mod

    return np.clip(result, 0, 255).astype(np.uint8)



def _make_fig(img_array, title="", figsize=(5.0, 3.2), dpi=600, cmap=None):
    """Create a matplotlib Figure from a numpy image array."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor=SURFACE_MPL)
    fig.patch.set_facecolor(SURFACE_MPL)
    ax.set_facecolor("#F1F5F9")
    ax.axis("off")
    ax.set_position([0.02, 0.02, 0.96, 0.96])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    vmax = 255 if img_array.dtype == np.uint8 else 1.0
    ax.imshow(img_array, cmap=cmap, interpolation="lanczos",
              aspect="auto", vmin=0, vmax=vmax)
    if title:
        ax.set_title(title, color=TEXT_COLOR, fontsize=8,
                     pad=3, fontweight="bold")
    plt.close(fig)
    return fig


def _make_multi_fig(panels, figsize=None, dpi=600):
    """Multi-panel Figure. panels = [(img, cmap, title), ...]"""
    n = len(panels)
    if figsize is None:
        figsize = (n * 4.0, 3.8)
    fig, axes = plt.subplots(1, n, figsize=figsize, dpi=dpi, facecolor=SURFACE_MPL)
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor(SURFACE_MPL)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02, wspace=0.04)
    for ax, (data, cmap, ttl) in zip(axes, panels):
        ax.set_facecolor("#F1F5F9")
        ax.axis("off")
        vmax = 255 if data.dtype == np.uint8 else 1.0
        ax.imshow(data, cmap=cmap, interpolation="lanczos",
                  aspect="auto", vmin=0, vmax=vmax)
        ax.set_title(ttl, color=TEXT_COLOR, fontsize=8,
                     pad=3, fontweight="bold")
    plt.close(fig)
    return fig


# ===========================================================================
# PUBLIC: matplotlib Figure functions (for st.pyplot)
# ===========================================================================

def enhance_image(image, **kwargs):
    """Full clinical enhancement pipeline. Returns uint8 array."""
    return _enhance_impl(image)


def create_segmentation_overlay(mri, mask, alpha=0.5, **kwargs):
    """Clinical segmentation overlay. Returns uint8 RGB array."""
    return _overlay_impl(mri, mask, alpha)


def plot_mri_ultrahd(image, title="", mask=None, enhance=True, **kwargs):
    """Render MRI slice as ultra-HD matplotlib Figure."""
    img = _safe_uint8(image)
    if enhance:
        img = _enhance_impl(img)
    if mask is not None:
        display = _overlay_impl(img, mask)
        return _make_fig(display, title)
    cmap = "gray" if img.ndim == 2 else None
    return _make_fig(img, title, cmap=cmap)


# app.py L569-571: plot_slice_overlay(flair_raw[sl_z], mask[sl_z],
#                      t1ce_slice=t1ce_raw[sl_z], flair_slice=flair_raw[sl_z], opacity=op2)
# Display: st.pyplot(fig2) at L572
def plot_slice_overlay(mri_slice, mask_slice, title="MRI + Segmentation",
                       opacity=0.5, t1ce_slice=None, flair_slice=None,
                       enhance=True, alpha=0.5, modality="FLAIR",
                       show_all_modalities=False, **kwargs):
    """MRI + segmentation overlay. Returns matplotlib Figure."""
    primary = flair_slice if flair_slice is not None else mri_slice
    eff_alpha = opacity if opacity != 0.5 else alpha
    img = _safe_uint8(primary)
    if enhance:
        img = _enhance_impl(img)
    overlay = _overlay_impl(img, mask_slice, eff_alpha)
    cmap_mri = "gray" if img.ndim == 2 else None
    panels = [(img, cmap_mri, "MRI"), (overlay, None, title)]
    fig = _make_multi_fig(panels, figsize=(10.0, 3.8))
    legend_patches = [
        mpatches.Patch(color="#059669", label="Necrotic Core"),
        mpatches.Patch(color="#D97706", label="Edema"),
        mpatches.Patch(color="#DC2626", label="Enhancing"),
    ]
    fig.axes[-1].legend(
        handles=legend_patches, loc="lower right", fontsize=5.5,
        framealpha=0.85, facecolor=SURFACE_MPL, edgecolor=BORDER_MPL,
        labelcolor=TEXT_COLOR,
    )
    return fig


def plot_multiclass_overlay(image, mask, title="Multiclass Overlay", **kwargs):
    """Per-class overlay panels. Returns matplotlib Figure."""
    img = _safe_uint8(image)
    img = _enhance_impl(img)
    mask_u = np.asarray(mask).astype(np.uint8)
    if mask_u.shape != img.shape[:2]:
        mask_u = cv2.resize(mask_u, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    labels = [l for l in sorted(BRATS_LABEL_MAP.keys())
              if l != 0 and np.any(mask_u == l)]
    if not labels:
        labels = [1, 2, 4]
    cmap_mri = "gray" if img.ndim == 2 else None
    panels = [(img, cmap_mri, "MRI")]
    for label in labels:
        single_mask = np.where(mask_u == label, label, 0).astype(np.uint8)
        ov = _overlay_impl(img, single_mask, 0.55)
        panels.append(
            (ov, None, BRATS_LABEL_MAP.get(label, "Class {}".format(label)))
        )
    return _make_multi_fig(panels)


def plot_slice_comparison(mri_slice, mask_slice, **kwargs):
    """Two-panel MRI vs overlay comparison. Returns matplotlib Figure."""
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)
    overlay = _overlay_impl(img, mask_slice)
    cmap = "gray" if img.ndim == 2 else None
    return _make_multi_fig([
        (img, cmap, "MRI"),
        (overlay, None, "Overlay"),
    ], figsize=(10.0, 3.8))


# app.py L565-567: plot_three_panel_comparison(flair_raw[sl_z],
#                      gt_mask[sl_z] if gt_mask is not None else None,
#                      mask[sl_z], opacity=op2)
# Display: st.pyplot(fig2) at L572
def plot_three_panel_comparison(mri_slice, gt_mask_slice=None,
                                pred_mask_slice=None, opacity=0.5, **kwargs):
    """Three-panel: MRI | Ground Truth | Prediction. Returns matplotlib Figure."""
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)
    cmap = "gray" if img.ndim == 2 else None

    if gt_mask_slice is not None:
        gt_ov = _overlay_impl(img, gt_mask_slice, opacity)
    else:
        gt_ov = img.copy()
        if gt_ov.ndim == 2:
            gt_ov = cv2.cvtColor(gt_ov, cv2.COLOR_GRAY2RGB)

    if pred_mask_slice is not None:
        pred_ov = _overlay_impl(img, pred_mask_slice, opacity)
    else:
        pred_ov = img.copy()
        if pred_ov.ndim == 2:
            pred_ov = cv2.cvtColor(pred_ov, cv2.COLOR_GRAY2RGB)

    return _make_multi_fig([
        (img, cmap, "MRI"),
        (gt_ov, None, "Ground Truth"),
        (pred_ov, None, "AI Prediction"),
    ], figsize=(14.4, 3.8))


# Alias
def plot_three_panel(mri_slice, mask_slice, pred_slice=None, **kwargs):
    """Alias for plot_three_panel_comparison."""
    return plot_three_panel_comparison(mri_slice, mask_slice, pred_slice, **kwargs)


def plot_tumor_zoom(mri_slice, mask_slice, padding=16, **kwargs):
    """Cropped tumor region overlay. Returns matplotlib Figure."""
    img = _safe_uint8(mri_slice)
    mask_u = np.asarray(mask_slice).astype(np.uint8)
    if mask_u.shape != img.shape[:2]:
        mask_u = cv2.resize(mask_u, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    img = _enhance_impl(img)
    rows = np.any(mask_u > 0, axis=1)
    cols = np.any(mask_u > 0, axis=0)
    if rows.any():
        H, W = img.shape[:2]
        r1, r2 = max(0, np.where(rows)[0][0] - padding), min(H - 1, np.where(rows)[0][-1] + padding)
        c1, c2 = max(0, np.where(cols)[0][0] - padding), min(W - 1, np.where(cols)[0][-1] + padding)
        overlay = _overlay_impl(img[r1:r2+1,c1:c2+1], mask_u[r1:r2+1,c1:c2+1])
    else:
        overlay = _overlay_impl(img, mask_u)
    return _make_fig(overlay, "Tumor Zoom", figsize=(4.0, 4.0))


# Tumor contours renderer — uses corrected SEG_COLORS
def plot_tumor_contours(mri_slice, mask_slice, title="Tumor Contours",
                        contour_thickness=2, opacity=0.5, **kwargs):
    """Draw tumor contours on MRI slice. Returns matplotlib Figure."""
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)
    mask_u = np.asarray(mask_slice).astype(np.uint8)
    if mask_u.shape != img.shape[:2]:
        mask_u = cv2.resize(mask_u, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    for label, colour in SEG_COLORS.items():
        bin_mask = (mask_u == label).astype(np.uint8) * 255
        if not bin_mask.any():
            continue
        contours, _ = cv2.findContours(
            bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(base, contours, -1, colour, contour_thickness)
    return _make_fig(base, title)


# Legacy stub — referenced by old code paths; returns empty figure
def plot_gradcam_overlay(mri_slice, attention=None, title="", **kwargs):
    """DEPRECATED: raw Grad-CAM overlay removed. Returns empty fig."""
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return _make_fig(img, title or "MRI")

plot_attention_map = plot_gradcam_overlay

def plot_heatmap_overlay(*args, **kwargs):
    """DEPRECATED: raw heatmap overlay removed. Returns MRI-only fig."""
    if len(args) >= 1:
        return plot_gradcam_overlay(args[0], **kwargs)
    return _make_fig(np.zeros((100, 100), dtype=np.uint8), "MRI", cmap="gray")


def plot_confusion_matrix_heatmap(cm, class_names=None,
                                   title="Confusion Matrix",
                                   normalize=True, **kwargs):
    """Annotated confusion matrix heatmap. Returns matplotlib Figure."""
    cm = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_plot = cm / row_sums
    else:
        cm_plot = cm
    n = cm_plot.shape[0]
    if class_names is None:
        class_names = [
            BRATS_LABEL_MAP.get(i, "Class {}".format(i)) for i in range(n)
        ]
    fig, ax = plt.subplots(
        figsize=(max(4, n * 1.1), max(3.5, n)),
        dpi=150, facecolor=SURFACE_MPL,
    )
    fig.patch.set_facecolor(SURFACE_MPL)
    ax.set_facecolor(SURFACE_MPL)
    vmax = 1 if normalize else cm_plot.max()
    im = ax.imshow(cm_plot, cmap="Blues", vmin=0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COLOR)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=30, ha="right",
                       color=TEXT_COLOR, fontsize=7)
    ax.set_yticklabels(class_names, color=TEXT_COLOR, fontsize=7)
    ax.set_xlabel("Predicted", color=TEXT_COLOR, fontsize=8)
    ax.set_ylabel("True", color=TEXT_COLOR, fontsize=8)
    ax.set_title(title, color=TEXT_COLOR, fontsize=10, pad=6, fontweight="bold")
    ax.tick_params(colors=TEXT_COLOR)
    thresh = cm_plot.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = "{:.2f}".format(cm_plot[i, j]) if normalize else str(int(cm[i, j]))
            ax.text(j, i, val, ha="center", va="center", fontsize=7,
                    color="white" if cm_plot[i, j] > thresh else TEXT_COLOR)
    plt.tight_layout(pad=0.5)
    plt.close(fig)
    return fig


def render_explainability_panel(mri_slice, attention_map=None, mask_slice=None,
                                titles=("Original MRI", "Segmentation", "Clinical View"),
                                **kwargs):
    """Three-panel clinical explainability view. Returns matplotlib Figure.

    Uses the 3-layer clinical compositor:
      Panel 1: Clean MRI
      Panel 2: Segmentation overlay + boundaries
      Panel 3: Full clinical explainability (seg + importance + edges)
    """
    cam = attention_map if attention_map is not None else np.zeros((96, 96), dtype=np.float32)
    mask_s = mask_slice if mask_slice is not None else np.zeros_like(np.asarray(mri_slice))

    mri_rgb, seg_ov, composite = render_clinical_explainability(
        mri_slice, mask_s, cam
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150, facecolor=SURFACE_MPL)
    fig.patch.set_facecolor(SURFACE_MPL)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.05)

    panels = [(mri_rgb, titles[0]), (seg_ov, titles[1]), (composite, titles[2])]
    for ax, (data, ttl) in zip(axes, panels):
        ax.set_facecolor("#F1F5F9")
        ax.axis("off")
        ax.imshow(data, interpolation="lanczos", aspect="auto")
        ax.set_title(ttl, color=TEXT_COLOR, fontsize=9,
                     pad=5, fontweight="bold")

    plt.close(fig)
    return fig


def plot_feature_importance(importance_scores, labels=None,
                            title="Feature Importance", top_n=20, **kwargs):
    """Horizontal bar chart. Returns matplotlib Figure."""
    if isinstance(importance_scores, dict):
        labels = list(importance_scores.keys())[:top_n]
        scores = list(importance_scores.values())[:top_n]
    else:
        scores = list(np.asarray(importance_scores).flatten()[:top_n])
        if labels is None:
            labels = ["Feature {}".format(i) for i in range(len(scores))]
        else:
            labels = labels[:top_n]
    paired = sorted(zip(scores, labels), reverse=True)
    if paired:
        scores, labels = zip(*paired)
    else:
        scores, labels = [], []
    fig, ax = plt.subplots(
        figsize=(7, max(3, len(labels) * 0.32 + 0.5)),
        dpi=150, facecolor=SURFACE_MPL,
    )
    fig.patch.set_facecolor(SURFACE_MPL)
    ax.set_facecolor(SURFACE_MPL)
    ax.barh(range(len(labels)), scores, color=ACCENT_BLUE, height=0.6)
    ax.set_yticks(list(range(len(labels))))
    ax.set_yticklabels(labels, color=TEXT_COLOR, fontsize=7)
    ax.set_xlabel("Score", color=TEXT_COLOR, fontsize=8)
    ax.set_title(title, color=TEXT_COLOR, fontsize=10, pad=6, fontweight="bold")
    ax.tick_params(axis="x", colors=TEXT_COLOR, labelsize=7)
    ax.invert_yaxis()
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER_MPL)
    ax.grid(True, axis="x", color=BORDER_MPL, linestyle="--",
            linewidth=0.5, alpha=0.5)
    plt.tight_layout(pad=0.4)
    plt.close(fig)
    return fig


# ===========================================================================
# PUBLIC: Plotly go.Figure functions (for st.plotly_chart)
# ===========================================================================

# app.py L557: plot_tumor_zoom_panel(flair_raw[sl_z], mask[sl_z])
# Display: st.plotly_chart(fig_zoom) at L559
def plot_tumor_zoom_panel(mri_slice, mask_slice, padding=16, **kwargs):
    """Full-slice + zoom as Plotly Figure for st.plotly_chart."""
    import plotly.subplots as ps
    img = _safe_uint8(mri_slice)
    mask_u = np.asarray(mask_slice).astype(np.uint8)
    if mask_u.shape != img.shape[:2]:
        mask_u = cv2.resize(mask_u, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    img = _enhance_impl(img)
    full_ov = _overlay_impl(img, mask_u)
    rows = np.any(mask_u > 0, axis=1)
    cols = np.any(mask_u > 0, axis=0)
    if rows.any():
        H, W = img.shape[:2]
        r1, r2 = max(0, np.where(rows)[0][0]-padding), min(H-1, np.where(rows)[0][-1]+padding)
        c1, c2 = max(0, np.where(cols)[0][0]-padding), min(W-1, np.where(cols)[0][-1]+padding)
        crop_ov = _overlay_impl(img[r1:r2+1,c1:c2+1], mask_u[r1:r2+1,c1:c2+1])
    else:
        crop_ov = full_ov
    fig = ps.make_subplots(1, 2, subplot_titles=["Full Slice", "Tumor Zoom"],
                           horizontal_spacing=0.04)
    fig.add_trace(go.Image(z=full_ov), row=1, col=1)
    fig.add_trace(go.Image(z=crop_ov), row=1, col=2)
    fig.update_layout(paper_bgcolor=SURFACE_PLOTLY, margin=dict(l=4,r=4,t=36,b=4),
                       height=420, font=dict(color=TEXT_COLOR))
    for ax in ["xaxis","xaxis2","yaxis","yaxis2"]:
        fig.update_layout(**{ax: dict(showgrid=False, showticklabels=False, zeroline=False)})
    for ann in fig.layout.annotations:
        ann.font.color = TEXT_COLOR
    return fig


# app.py L646: st.plotly_chart(plot_feature_importance_bars(fi, f"{xmeth} Signals"), ...)
# MUST return go.Figure!
def plot_feature_importance_bars(importance_scores, title="Feature Attribution",
                                 **kwargs):
    """Horizontal bar chart. Returns go.Figure for st.plotly_chart."""
    if isinstance(importance_scores, dict):
        labels = list(importance_scores.keys())
        scores = list(importance_scores.values())
    else:
        scores = list(np.asarray(importance_scores).flatten())
        labels = ["Feature {}".format(i) for i in range(len(scores))]

    paired = sorted(zip(scores, labels), reverse=True)
    if paired:
        scores, labels = zip(*paired)
    scores = list(scores)[:20]
    labels = list(labels)[:20]

    fig = go.Figure(go.Bar(
        y=labels, x=scores, orientation="h",
        marker_color=ACCENT_BLUE,
        text=["{:.3f}".format(s) for s in scores],
        textposition="outside",
        textfont=dict(color=TEXT_COLOR, size=10),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=13, family="Inter")),
        paper_bgcolor=SURFACE_PLOTLY, plot_bgcolor=SURFACE_PLOTLY,
        font=dict(color=TEXT_COLOR, family="Inter"),
        xaxis=dict(title="Score", gridcolor=BORDER_PLOTLY, gridwidth=0.5,
                   showgrid=True, zeroline=False, color=TEXT_SECONDARY,
                   title_font=dict(size=10, color=TEXT_SECONDARY)),
        yaxis=dict(autorange="reversed", color=TEXT_COLOR,
                   tickfont=dict(size=10)),
        margin=dict(l=130, r=40, t=50, b=30),
        height=max(260, len(labels) * 28 + 80),
    )
    return fig


# app.py L723: st.plotly_chart(plot_risk_gauge(risk_ex.get("risk_score", 0)), ...)
# MUST return go.Figure!
def plot_risk_gauge(risk_score=0.5, **kwargs):
    """Clinical risk gauge with labeled zones. Returns go.Figure for st.plotly_chart."""
    score = float(risk_score) if risk_score is not None else 0.0
    score = max(0.0, min(1.0, score))

    if score < 0.3:
        color = "#059669"
        label = "Low"
    elif score < 0.6:
        color = "#D97706"
        label = "Moderate"
    elif score < 0.8:
        color = "#EA580C"
        label = "High"
    else:
        color = "#DC2626"
        label = "Critical"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number=dict(suffix="%", font=dict(color=TEXT_COLOR, size=30, family="Inter")),
        title=dict(text=f"Risk Score · <b>{label}</b>",
                   font=dict(color=TEXT_COLOR, size=13, family="Inter")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=TEXT_SECONDARY,
                      tickfont=dict(color=TEXT_SECONDARY, size=8),
                      tickvals=[0, 30, 60, 80, 100]),
            bar=dict(color=color, thickness=0.75),
            bgcolor="#F1F5F9",
            bordercolor=BORDER_PLOTLY,
            borderwidth=1,
            steps=[
                dict(range=[0, 30], color="rgba(5,150,105,0.08)"),
                dict(range=[30, 60], color="rgba(217,119,6,0.08)"),
                dict(range=[60, 80], color="rgba(234,88,12,0.08)"),
                dict(range=[80, 100], color="rgba(220,38,38,0.08)"),
            ],
        ),
    ))
    # Step labels
    fig.add_annotation(x=0.17, y=0.22, text="LOW", showarrow=False,
                       font=dict(size=8, color="#059669", family="Inter"),
                       xref="paper", yref="paper")
    fig.add_annotation(x=0.37, y=0.08, text="MODERATE", showarrow=False,
                       font=dict(size=8, color="#D97706", family="Inter"),
                       xref="paper", yref="paper")
    fig.add_annotation(x=0.63, y=0.08, text="HIGH", showarrow=False,
                       font=dict(size=8, color="#EA580C", family="Inter"),
                       xref="paper", yref="paper")
    fig.add_annotation(x=0.83, y=0.22, text="CRITICAL", showarrow=False,
                       font=dict(size=8, color="#DC2626", family="Inter"),
                       xref="paper", yref="paper")
    # Contextual tooltip
    fig.add_annotation(x=0.5, y=-0.05, text="Based on tumor size and location",
                       showarrow=False,
                       font=dict(size=9, color=TEXT_SECONDARY, family="Inter"),
                       xref="paper", yref="paper")
    fig.update_layout(
        paper_bgcolor=SURFACE_PLOTLY,
        font=dict(color=TEXT_COLOR, family="Inter"),
        margin=dict(l=30, r=30, t=55, b=40),
        height=270,
    )
    return fig


# app.py L750-755: plot_growth_curve(past_months, past_vols,
#                      fut_months, fut_vols,
#                      fut_v_lo=..., fut_v_hi=...)
# Display: st.plotly_chart() at L750
def plot_growth_curve(
    past_months,
    past_volumes,
    future_months=None,
    future_volumes=None,
    fut_v_lo=None,
    fut_v_hi=None,
    **kwargs,
):
    """Tumor volume growth curve with optional prediction + confidence interval.
    Returns go.Figure for st.plotly_chart()."""
    fig = go.Figure()

    # Past data (solid blue)
    fig.add_trace(go.Scatter(
        x=list(past_months), y=list(past_volumes),
        mode="lines+markers", name="Past Tumor Volume",
        line=dict(color=ACCENT_BLUE, width=2),
        marker=dict(size=7, color=ACCENT_BLUE,
                    line=dict(color=BORDER_MPL, width=1)),
    ))

    # Future prediction (dashed coral)
    if future_months is not None and future_volumes is not None:
        fig.add_trace(go.Scatter(
            x=list(future_months), y=list(future_volumes),
            mode="lines+markers", name="Predicted Volume",
            line=dict(color=ACCENT_TEAL, width=2, dash="dash"),
            marker=dict(size=5, color=ACCENT_TEAL),
        ))

    # Confidence interval shading
    if (fut_v_lo is not None and fut_v_hi is not None
            and future_months is not None):
        fm = list(future_months)
        lo = list(fut_v_lo)
        hi = list(fut_v_hi)
        fig.add_trace(go.Scatter(
            x=fm + fm[::-1], y=hi + lo[::-1],
            fill="toself", fillcolor="rgba(14,165,164,0.12)",
            line=dict(color="rgba(14,165,164,0)"),
            name="Confidence Interval", showlegend=True,
        ))

    fig.update_layout(
        title=dict(text="Tumor Growth Curve",
                   font=dict(color=TEXT_COLOR, size=13, family="Inter"), x=0.5),
        paper_bgcolor=SURFACE_PLOTLY, plot_bgcolor=SURFACE_PLOTLY,
        font=dict(color=TEXT_COLOR, family="Inter"),
        xaxis=dict(title="Time (months)", gridcolor=BORDER_PLOTLY,
                   gridwidth=0.5, showgrid=True, zeroline=False,
                   color=TEXT_SECONDARY,
                   title_font=dict(size=11, color=TEXT_SECONDARY)),
        yaxis=dict(title="Volume (cm³)", gridcolor=BORDER_PLOTLY,
                   gridwidth=0.5, showgrid=True, zeroline=False,
                   color=TEXT_SECONDARY,
                   title_font=dict(size=11, color=TEXT_SECONDARY)),
        legend=dict(font=dict(color=TEXT_COLOR, size=10),
                    bgcolor=SURFACE_PLOTLY, bordercolor=BORDER_PLOTLY,
                    borderwidth=1),
        margin=dict(l=55, r=20, t=55, b=50), height=380,
    )
    return fig


def plot_3d_volume(volume, mask=None, **kwargs):
    """3D volume render. Returns go.Figure."""
    vol = _safe_uint8(volume).astype(np.float32) / 255.0
    Z, Y, X = np.mgrid[0:vol.shape[0], 0:vol.shape[1], 0:vol.shape[2]]
    traces = [go.Volume(
        x=X.flatten(), y=Y.flatten(), z=Z.flatten(),
        value=vol.flatten(), isomin=0.15, isomax=1.0,
        opacity=0.15, surface_count=12, colorscale="Plasma", showscale=False,
    )]
    fig = go.Figure(data=traces)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=SURFACE_PLOTLY,
        scene=dict(bgcolor="#F1F5F9",
                   xaxis=dict(visible=False),
                   yaxis=dict(visible=False),
                   zaxis=dict(visible=False)),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# app.py L669-672: create_interactive_3d_tumor(
#     flair_raw, mask, wt_mm3,
#     brain_opacity=eff_b, tumor_opacity=eff_t,
#     t1ce_vol=t1ce_raw)
# Display: st.plotly_chart() at L675
def create_interactive_3d_tumor(
    flair_volume,
    mask,
    wt_mm3=None,
    brain_opacity=0.15,
    tumor_opacity=0.6,
    t1ce_vol=None,
    **kwargs,
):
    """
    Interactive 3D brain + tumor visualization.
    Returns go.Figure for st.plotly_chart().

    Parameters
    ----------
    flair_volume  : 3D FLAIR MRI volume
    mask          : 3D segmentation mask (labels 1,2,3,4)
    wt_mm3        : Whole tumor volume in mm3 (for annotation)
    brain_opacity : Opacity for brain tissue rendering
    tumor_opacity : Master opacity for tumor regions
    t1ce_vol      : Optional T1-CE volume (enhances tumor highlighting)
    """
    from skimage import measure

    mask_np = np.asarray(mask).astype(np.uint8)
    traces = []

    # Brain tissue surface (from FLAIR)
    if brain_opacity > 0.01:
        flair = _safe_uint8(flair_volume).astype(np.float32) / 255.0
        # Downsample for performance
        step = max(1, min(flair.shape) // 64)
        f_ds = flair[::step, ::step, ::step]
        threshold = max(0.15, float(np.percentile(f_ds[f_ds > 0], 25))) if f_ds.max() > 0 else 0.15
        try:
            verts, faces, _, _ = measure.marching_cubes(f_ds, level=threshold)
            verts *= step  # Scale back
            x, y, z = verts.T
            i, j, k = faces.T
            traces.append(go.Mesh3d(
                x=x, y=y, z=z, i=i, j=j, k=k,
                color="#8899aa", opacity=brain_opacity,
                name="Brain Tissue", showlegend=True,
                lighting=dict(ambient=0.5, diffuse=0.6, specular=0.3),
            ))
        except Exception:
            pass  # No surface found

    # Tumor surfaces per class
    tumor_colors = {1: "#059669", 2: "#DC2626", 3: "#D97706", 4: "#D97706"}
    tumor_names = {1: "Necrotic Core", 2: "Enhancing", 3: "Edema", 4: "Edema"}

    step_t = max(1, min(mask_np.shape) // 80)
    for label, color in tumor_colors.items():
        region = (mask_np == label)
        if not region.any():
            continue
        region_ds = region[::step_t, ::step_t, ::step_t].astype(np.float32)
        # Gaussian smooth for nicer surface
        try:
            from scipy.ndimage import gaussian_filter
            region_ds = gaussian_filter(region_ds, sigma=0.8)
        except ImportError:
            pass
        try:
            verts, faces, _, _ = measure.marching_cubes(region_ds, level=0.5)
            verts *= step_t
            x, y, z = verts.T
            i, j, k = faces.T
            eff_opacity = tumor_opacity
            if label in (3, 4):
                eff_opacity *= 0.6  # Edema slightly more transparent
            traces.append(go.Mesh3d(
                x=x, y=y, z=z, i=i, j=j, k=k,
                color=color, opacity=eff_opacity,
                name=tumor_names.get(label, "Region"),
                showlegend=True,
                lighting=dict(ambient=0.4, diffuse=0.7, specular=0.4),
            ))
        except Exception:
            continue

    fig = go.Figure(data=traces) if traces else go.Figure()

    # Volume annotation
    vol_text = ""
    if wt_mm3 is not None and wt_mm3 > 0:
        vol_cm3 = wt_mm3 / 1000.0
        vol_text = "Volume: {:.1f} cm\u00b3 ({:,} mm\u00b3)".format(vol_cm3, int(wt_mm3))

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=SURFACE_PLOTLY,
        title=dict(
            text="Interactive 3D Tumor Mesh" + (" \u00b7 " + vol_text if vol_text else ""),
            font=dict(color=TEXT_COLOR, size=13), x=0.5,
        ),
        scene=dict(
            bgcolor="#F1F5F9",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        legend=dict(font=dict(color=TEXT_COLOR, size=10), bgcolor=SURFACE_PLOTLY,
                    bordercolor=BORDER_PLOTLY, borderwidth=1),
        margin=dict(l=0, r=0, t=50, b=0),
        height=550,
    )
    return fig


# Aliases
create_interactive_3d_tumors = create_interactive_3d_tumor


# ===========================================================================
# PUBLIC: Streamlit helpers
# ===========================================================================

def render_streamlit_image(image_or_buffer, label="", max_width=800, **kwargs):
    """Pixel-perfect st.image display."""
    if isinstance(image_or_buffer, io.BytesIO):
        image_or_buffer.seek(0)
        pil = Image.open(image_or_buffer)
        image_or_buffer.seek(0)
        w = min(pil.size[0], max_width)
        st.image(image_or_buffer, caption=label or None, width=w)
    elif isinstance(image_or_buffer, np.ndarray):
        img = _safe_uint8(image_or_buffer)
        w = min(img.shape[1], max_width)
        st.image(img, caption=label or None, width=w)
    else:
        st.image(image_or_buffer, caption=label or None)


def apply_radiology_theme(**kwargs):
    """Inject premium light clinical theme CSS."""
    css = (
        '<style>'
        'html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{'
        'background-color:#F8FAFC!important;color:#1F2937!important}'
        '[data-testid="stSidebar"]{background-color:#FFFFFF!important}'
        '.stButton>button{background:#1E3A8A;'
        'color:#fff;border:none;border-radius:8px;font-weight:500}'
        '</style>'
    )
    st.markdown(css, unsafe_allow_html=True)


def render_segmentation_legend(**kwargs):
    """Colored segmentation legend row."""
    dot = "display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;"
    lbl = "color:#374151;font-size:12px;"
    items = [("#059669", "Necrotic Core"), ("#D97706", "Edema"), ("#DC2626", "Enhancing")]
    cols = st.columns(len(items))
    for col, (color, name) in zip(cols, items):
        html = (
            '<span style="' + dot + 'background:' + color + ';"></span>'
            '<span style="' + lbl + '">' + name + '</span>'
        )
        col.markdown(html, unsafe_allow_html=True)


# ===========================================================================
# ADVANCED CLINICAL UTILITIES
# ===========================================================================

def buffer_to_figure(buf, **kwargs):
    """Convert BytesIO PNG buffer into a matplotlib Figure for st.pyplot()."""
    from PIL import Image as _PILImage
    buf.seek(0)
    img = np.array(_PILImage.open(buf))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=600, facecolor=SURFACE_MPL)
    fig.patch.set_facecolor(SURFACE_MPL)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.close(fig)
    return fig


def plot_ai_comparison(mri_slice, gt_mask=None, pred_mask=None,
                       title="AI Decision Support", opacity=0.5, **kwargs):
    """
    6-panel AI comparison grid (2x3):
      [MRI]          [Ground Truth]   [Prediction]
      [Contour Comp] [Error Map]      [Tumor Zoom]
    Returns matplotlib Figure.
    """
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)
    cmap_gray = "gray" if img.ndim == 2 else None

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=600, facecolor=SURFACE_MPL)
    fig.patch.set_facecolor(SURFACE_MPL)
    fig.suptitle(title, color=TEXT_COLOR, fontsize=11, fontweight="bold", y=0.98)

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor("#F1F5F9")
            ax.axis("off")

    # Panel 1: MRI
    axes[0, 0].imshow(img, cmap=cmap_gray, interpolation="lanczos")
    axes[0, 0].set_title("MRI (Enhanced)", color=TEXT_COLOR, fontsize=8, pad=3)

    # Panel 2: Ground Truth overlay
    if gt_mask is not None:
        gt_ov = _overlay_impl(img, gt_mask, opacity)
        axes[0, 1].imshow(gt_ov, interpolation="lanczos")
        axes[0, 1].set_title("Ground Truth", color=TEXT_COLOR, fontsize=8, pad=3)
    else:
        axes[0, 1].imshow(img, cmap=cmap_gray, interpolation="lanczos")
        axes[0, 1].set_title("Ground Truth (N/A)", color="#666", fontsize=8, pad=3)

    # Panel 3: Prediction overlay
    if pred_mask is not None:
        pred_ov = _overlay_impl(img, pred_mask, opacity)
        axes[0, 2].imshow(pred_ov, interpolation="lanczos")
        axes[0, 2].set_title("AI Prediction", color=TEXT_COLOR, fontsize=8, pad=3)
    else:
        axes[0, 2].imshow(img, cmap=cmap_gray, interpolation="lanczos")
        axes[0, 2].set_title("Prediction (N/A)", color="#666", fontsize=8, pad=3)

    # Panel 4: Contour comparison (GT=Green, Pred=Red)
    base_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    comp = base_rgb.copy()
    if gt_mask is not None:
        gt_u = np.asarray(gt_mask).astype(np.uint8)
        if gt_u.shape != img.shape[:2]:
            gt_u = cv2.resize(gt_u, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        gt_bin = (gt_u > 0).astype(np.uint8) * 255
        cts_gt, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(comp, cts_gt, -1, (0, 255, 0), 2)
    if pred_mask is not None:
        pr_u = np.asarray(pred_mask).astype(np.uint8)
        if pr_u.shape != img.shape[:2]:
            pr_u = cv2.resize(pr_u, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        pr_bin = (pr_u > 0).astype(np.uint8) * 255
        cts_pr, _ = cv2.findContours(pr_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(comp, cts_pr, -1, (255, 0, 0), 2)
    axes[1, 0].imshow(comp, interpolation="lanczos")
    axes[1, 0].set_title("Contour Overlay (GT=Green, Pred=Red)",
                          color=TEXT_COLOR, fontsize=7, pad=3)

    # Panel 5: Error Map (FP=Red, FN=Blue)
    error_map = base_rgb.copy()
    if gt_mask is not None and pred_mask is not None:
        gt_b = (np.asarray(gt_mask) > 0).astype(np.int16)
        pr_b = (np.asarray(pred_mask) > 0).astype(np.int16)
        if gt_b.shape != img.shape[:2]:
            gt_b = cv2.resize(gt_b.astype(np.uint8), (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(np.int16)
        if pr_b.shape != img.shape[:2]:
            pr_b = cv2.resize(pr_b.astype(np.uint8), (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(np.int16)
        diff = pr_b - gt_b
        error_map[diff > 0] = [255, 60, 60]
        error_map[diff < 0] = [60, 100, 255]
    axes[1, 1].imshow(error_map, interpolation="lanczos")
    axes[1, 1].set_title("Error Map (Red=FP, Blue=FN)",
                          color=TEXT_COLOR, fontsize=7, pad=3)

    # Panel 6: Zoomed Tumor Region
    mask_zoom = pred_mask if pred_mask is not None else gt_mask
    if mask_zoom is not None:
        mz = np.asarray(mask_zoom).astype(np.uint8)
        if mz.shape != img.shape[:2]:
            mz = cv2.resize(mz, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        rows_z = np.any(mz > 0, axis=1)
        cols_z = np.any(mz > 0, axis=0)
        if rows_z.any():
            pad = 16
            H, W = img.shape[:2]
            r1 = max(0, int(np.where(rows_z)[0][0]) - pad)
            r2 = min(H - 1, int(np.where(rows_z)[0][-1]) + pad)
            c1 = max(0, int(np.where(cols_z)[0][0]) - pad)
            c2 = min(W - 1, int(np.where(cols_z)[0][-1]) + pad)
            crop = _overlay_impl(img[r1:r2 + 1, c1:c2 + 1], mz[r1:r2 + 1, c1:c2 + 1])
            axes[1, 2].imshow(crop, interpolation="lanczos")
        else:
            axes[1, 2].imshow(base_rgb, interpolation="lanczos")
    else:
        axes[1, 2].imshow(base_rgb, interpolation="lanczos")
    axes[1, 2].set_title("Tumor Zoom", color=TEXT_COLOR, fontsize=8, pad=3)

    plt.tight_layout(pad=0.3)
    plt.close(fig)
    return fig


def plot_error_map(mri_slice, gt_mask, pred_mask,
                   title="Segmentation Error Map", **kwargs):
    """Difference map: FP=Red, FN=Blue. Returns matplotlib Figure."""
    img = _safe_uint8(mri_slice)
    img = _enhance_impl(img)
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    gt_b = (np.asarray(gt_mask) > 0).astype(np.int16)
    pr_b = (np.asarray(pred_mask) > 0).astype(np.int16)
    if gt_b.shape != base.shape[:2]:
        gt_b = cv2.resize(gt_b.astype(np.uint8), (base.shape[1], base.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(np.int16)
    if pr_b.shape != base.shape[:2]:
        pr_b = cv2.resize(pr_b.astype(np.uint8), (base.shape[1], base.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(np.int16)
    diff = pr_b - gt_b
    result = base.copy()
    result[diff > 0] = [255, 60, 60]
    result[diff < 0] = [60, 100, 255]
    return _make_fig(result, title)


def plot_boundary_overlay(mri_slice, mask_slice,
                          title="Boundary Precision", thickness=2, **kwargs):
    """Sharp tumor boundary overlay via Canny edges. Returns matplotlib Figure."""
    img = _enhance_impl(mri_slice)
    mask_u = np.asarray(mask_slice).astype(np.uint8)
    if mask_u.shape != img.shape[:2]:
        mask_u = cv2.resize(mask_u, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    for label, colour in SEG_COLORS.items():
        bin_mask = ((mask_u == label) * 255).astype(np.uint8)
        if not bin_mask.any():
            continue
        edges = cv2.Canny(bin_mask, 50, 150)
        if thickness > 1:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
            edges = cv2.dilate(edges, kern)
        base[edges > 0] = colour
    return _make_fig(base, title)


def predict_clinical_risk(volume_cm3=0.0, growth_rate_pct=0.0,
                          spread_ratio=0.0, **kwargs):
    """
    Clinical risk assessment based on tumor characteristics.
    Returns dict: risk_level, risk_score, badge_color, summary, factors.
    """
    score = 0.0
    # Volume contribution (0-0.4)
    if volume_cm3 < 5:
        score += 0.05
    elif volume_cm3 < 20:
        score += 0.15
    elif volume_cm3 < 50:
        score += 0.25
    else:
        score += 0.40
    # Growth rate contribution (0-0.35)
    if growth_rate_pct < 5:
        score += 0.05
    elif growth_rate_pct < 15:
        score += 0.15
    elif growth_rate_pct < 30:
        score += 0.25
    else:
        score += 0.35
    # Spread contribution (0-0.25)
    if spread_ratio < 0.3:
        score += 0.05
    elif spread_ratio < 0.6:
        score += 0.15
    else:
        score += 0.25

    score = min(1.0, score)
    if score < 0.3:
        level, color = "LOW", "#059669"
        summary = "Small, stable tumor. Close monitoring recommended."
    elif score < 0.6:
        level, color = "MODERATE", "#D97706"
        summary = "Moderate tumor burden. Active surveillance advised."
    elif score < 0.8:
        level, color = "HIGH", "#EA580C"
        summary = "Aggressive features detected. Intervention planning recommended."
    else:
        level, color = "CRITICAL", "#DC2626"
        summary = "Rapidly growing tumor. Urgent intervention required."
    return {
        "risk_level": level, "risk_score": round(score, 3),
        "badge_color": color, "summary": summary,
        "factors": {"volume_cm3": volume_cm3, "growth_rate_pct": growth_rate_pct,
                    "spread_ratio": spread_ratio},
    }


def compute_segmentation_metrics(gt_mask, pred_mask, **kwargs):
    """Compute Dice and IoU. Returns dict: dice, iou, volume_gt, volume_pred."""
    gt = (np.asarray(gt_mask) > 0).astype(np.float64)
    pr = (np.asarray(pred_mask) > 0).astype(np.float64)
    if gt.shape != pr.shape:
        pr = cv2.resize(pr.astype(np.uint8),
                        (gt.shape[-1], gt.shape[-2]),
                        interpolation=cv2.INTER_NEAREST).astype(np.float64)
    intersection = (gt * pr).sum()
    dice = (2.0 * intersection) / (gt.sum() + pr.sum() + 1e-8)
    iou = intersection / (gt.sum() + pr.sum() - intersection + 1e-8)
    return {
        "dice": round(float(dice), 4),
        "iou": round(float(iou), 4),
        "volume_gt_voxels": int(gt.sum()),
        "volume_pred_voxels": int(pr.sum()),
    }


# ===========================================================================
# SLICE EXPLORER — Direct RGB rendering for st.image()
# ===========================================================================

def render_slice_explorer(mri_slice, mask_slice, mode="overlay",
                          opacity=0.22, show_contours=True):
    """Clinical Slice Explorer -- direct RGB rendering for st.image().

    Rendering: max 2x Lanczos upscale, light CLAHE, realistic grain.
    Overlay: 22% fill with texture-aware blending.
    Contours: dilated Canny + LINE_AA thickness=2.
    """
    # Pass raw float data to _enhance_impl — it does its own proper windowing
    img = _enhance_impl(mri_slice)
    mri_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()

    mask_u = np.asarray(mask_slice).astype(np.uint8)
    if mask_u.shape != mri_rgb.shape[:2]:
        mask_u = cv2.resize(mask_u, (mri_rgb.shape[1], mri_rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST)

    if mode == "mri":
        return mri_rgb

    if mode == "tumor":
        h, w = mask_u.shape[:2]
        result = np.zeros((h, w, 3), dtype=np.float32)
        for label, colour in _CLINICAL_SEG_COLORS.items():
            region = (mask_u == label)
            if region.any():
                result[region] = np.array(colour, dtype=np.float32)
        return np.clip(result, 0, 255).astype(np.uint8)

    # mode == "overlay" -- texture-aware blending
    base_norm = mri_rgb.astype(np.float32) / 255.0
    result = mri_rgb.astype(np.float32)
    for label, colour in _CLINICAL_SEG_COLORS.items():
        region = (mask_u == label)
        if not region.any():
            continue
        clr = np.array(colour, dtype=np.float32)
        blended = (1.0 - opacity) * result[region] + opacity * clr
        # Stronger texture mod: MRI tissue shows clearly through color fill
        tex_mod = 0.75 + 0.25 * base_norm[region]
        result[region] = blended * tex_mod
    result = np.clip(result, 0, 255).astype(np.uint8)

    # Contours: dilated Canny + anti-aliased drawing
    if show_contours:
        for label in [1, 2, 3]:
            class_bin = (mask_u == label).astype(np.uint8) * 255
            if not class_bin.any():
                continue
            edges = cv2.Canny(class_bin, 50, 150)
            edges = cv2.dilate(edges, None, iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(result, contours, -1, (0, 255, 255), 2,
                              lineType=cv2.LINE_AA)

    return result


