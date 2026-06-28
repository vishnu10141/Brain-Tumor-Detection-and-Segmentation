"""
explainability.py — Grad-CAM for Clinical Explainability
==========================================================
Retained: GradCAM3D, GradCAMPP3D for backend results generation.

REMOVED (noisy / non-clinical):
  - integrated_gradients()
  - occlusion_sensitivity()
  - render_heatmap() (raw jet-colormap heatmaps)
  - generate_all_heatmaps()
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import zoom as ndi_zoom

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.visualization.overlays import prep_mri, style_ax

UPS = CFG.upsample_factor


# ─────────────────────────────────────────────────────────────────────────────
# 1. Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM3D:
    """Grad-CAM targeting model.bottleneck."""
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        self._hooks = []
        self._register()

    def _register(self):
        def fwd(m, i, o):
            self.activations = o.detach()
        def bwd(m, gi, go):
            self.gradients = go[0].detach()
        tgt = self.model.bottleneck
        self._hooks.append(tgt.register_forward_hook(fwd))
        self._hooks.append(tgt.register_full_backward_hook(bwd))

    def release(self):
        for h in self._hooks:
            h.remove()

    def compute(self, tensor: torch.Tensor, device: torch.device,
                target_class: int = 3) -> np.ndarray | None:
        self.model.train()
        out = self.model(tensor.to(device))
        if isinstance(out, tuple):
            out = out[0]
        score = out[0, target_class].mean()
        self.model.zero_grad()
        score.backward()

        if self.gradients is None or self.activations is None:
            self.model.eval()
            return None

        w = self.gradients.mean(dim=[2, 3, 4], keepdim=True)
        cam = torch.relu((w * self.activations).sum(dim=1)).squeeze(0)
        cam = cam.cpu().numpy()

        in_s = tuple(tensor.shape[2:])
        cam = ndi_zoom(cam, (in_s[0]/cam.shape[0],
                             in_s[1]/cam.shape[1],
                             in_s[2]/cam.shape[2]), order=1)
        lo, hi = cam.min(), cam.max()
        if hi > lo:
            cam = (cam - lo) / (hi - lo)
        self.model.eval()
        return cam.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 1b. Grad-CAM++ (improved weighting)
# ─────────────────────────────────────────────────────────────────────────────

class GradCAMPP3D:
    """
    Grad-CAM++ for 3D CNNs.

    Uses element-wise second-order gradient weighting for better localisation
    compared to standard Grad-CAM.

    Reference: Chattopadhyay et al., "Grad-CAM++", WACV 2018.
    """
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        self._hooks = []
        self._register()

    def _register(self):
        def fwd(m, i, o):
            self.activations = o.detach()
        def bwd(m, gi, go):
            self.gradients = go[0].detach()
        tgt = self.model.bottleneck
        self._hooks.append(tgt.register_forward_hook(fwd))
        self._hooks.append(tgt.register_full_backward_hook(bwd))

    def release(self):
        for h in self._hooks:
            h.remove()

    def compute(self, tensor: torch.Tensor, device: torch.device,
                target_class: int = 3) -> np.ndarray | None:
        self.model.train()
        out = self.model(tensor.to(device))
        if isinstance(out, tuple):
            out = out[0]
        score = out[0, target_class].mean()
        self.model.zero_grad()
        score.backward()

        if self.gradients is None or self.activations is None:
            self.model.eval()
            return None

        grads = self.gradients
        acts = self.activations

        # Grad-CAM++ weighting: α_k = grad² / (2·grad² + Σ(A·grad³) + ε)
        grad_sq = grads.pow(2)
        grad_cube = grads.pow(3)
        spatial_sum = (acts * grad_cube).sum(dim=[2, 3, 4], keepdim=True)
        alpha = grad_sq / (2 * grad_sq + spatial_sum + 1e-10)

        # Weight = α * ReLU(grad)
        weights = (alpha * torch.relu(grads)).sum(dim=[2, 3, 4], keepdim=True)

        cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0)
        cam = cam.cpu().numpy()

        in_s = tuple(tensor.shape[2:])
        cam = ndi_zoom(cam, (in_s[0]/cam.shape[0],
                             in_s[1]/cam.shape[1],
                             in_s[2]/cam.shape[2]), order=1)
        lo, hi = cam.min(), cam.max()
        if hi > lo:
            cam = (cam - lo) / (hi - lo)
        self.model.eval()
        return cam.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Clinical-grade rendering (replaces raw heatmap rendering)
# ─────────────────────────────────────────────────────────────────────────────

def render_clinical_overlay(flair: np.ndarray, mask: np.ndarray,
                            cam: np.ndarray | None,
                            patient_id: str, out_path: str) -> str:
    """
    Render a 3-panel clinical explainability figure to file.

    Panels: Original MRI | Segmentation Overlay | Clinical Explainability

    Uses the same 3-layer approach:
      Layer 1: Segmentation overlay (Core=Green, Edema=Yellow, Enhancing=Red)
      Layer 2: Refined Grad-CAM (masked to tumor, thresholded)
      Layer 3: Boundary edges (cyan Canny contours)
    """
    import cv2

    # Select best axial slice
    from brain_tumor_ai.visualization.overlays import best_axial_slice
    idx = best_axial_slice(mask)

    # Prepare MRI slice
    mri_slc = prep_mri(flair, idx)
    mri_u8 = np.clip(mri_slc * 255, 0, 255).astype(np.uint8)
    mri_rgb = np.stack([mri_u8] * 3, axis=-1)

    # Prepare mask slice (upscaled)
    mask_slc = ndi_zoom(mask[idx].astype(np.float32), UPS, order=0).astype(np.uint8)

    # Clinical colors: 1=Core→Green, 2=Edema→Yellow, 3=Enhancing→Red
    seg_colors = {
        1: np.array([0, 255, 0], dtype=np.float32),
        2: np.array([255, 255, 0], dtype=np.float32),
        3: np.array([255, 0, 0], dtype=np.float32),
    }

    # Layer 1: Segmentation overlay
    seg_ov = mri_rgb.astype(np.float32).copy()
    for label, clr in seg_colors.items():
        region = (mask_slc == label)
        if region.any():
            seg_ov[region] = 0.70 * seg_ov[region] + 0.30 * clr
    seg_ov = np.clip(seg_ov, 0, 255).astype(np.uint8)

    # Layer 2: Refined importance (if CAM available)
    composite = seg_ov.copy()
    if cam is not None:
        cam_slc = ndi_zoom(cam[idx], UPS, order=1)
        cam_slc = np.clip(cam_slc, 0, 1).astype(np.float32)
        # Normalize
        cmin, cmax = cam_slc.min(), cam_slc.max()
        if cmax > cmin:
            cam_slc = (cam_slc - cmin) / (cmax - cmin)
        # Mask to tumor
        tumor_f = (mask_slc > 0).astype(np.float32)
        cam_slc = cam_slc * tumor_f
        # Gaussian smooth
        cam_slc = cv2.GaussianBlur(cam_slc, (0, 0), sigmaX=1.2)
        cam_slc = cam_slc * tumor_f  # re-enforce
        # 70th percentile threshold
        if (cam_slc > 0).any():
            thresh = np.percentile(cam_slc[cam_slc > 0], 70)
            cam_slc[cam_slc < thresh] = 0
        # Renormalize
        cmax2 = cam_slc.max()
        if cmax2 > 1e-8:
            cam_slc = cam_slc / cmax2
        # Apply inferno colormap
        import matplotlib.cm as mcm
        cmap_fn = mcm.get_cmap("inferno")
        lut = (cmap_fn(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        cam_u8 = np.clip(cam_slc * 255, 0, 255).astype(np.uint8)
        heat_rgb = lut[cam_u8]
        # Subtle blend
        active = (cam_slc > 0).astype(np.float32)[:, :, np.newaxis]
        comp_f = composite.astype(np.float32)
        heat_f = heat_rgb.astype(np.float32)
        composite = np.clip(
            active * (0.75 * comp_f + 0.25 * heat_f) + (1 - active) * comp_f,
            0, 255
        ).astype(np.uint8)

    # Layer 3: Boundary edges
    tumor_bin = (mask_slc > 0).astype(np.uint8) * 255
    if tumor_bin.any():
        edges = cv2.Canny(tumor_bin, 50, 150)
        # Glow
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
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), facecolor=CFG.dark_bg)
    for ax in axes:
        style_ax(ax)

    axes[0].imshow(mri_rgb, interpolation="bicubic", origin="lower")
    axes[0].set_title("Original MRI", color="white", fontsize=14, fontweight="bold", pad=10)

    axes[1].imshow(seg_ov, interpolation="bicubic", origin="lower")
    axes[1].set_title("Segmentation Overlay", color="white", fontsize=14, fontweight="bold", pad=10)

    axes[2].imshow(composite, interpolation="bicubic", origin="lower")
    axes[2].set_title("Clinical Explainability", color="white", fontsize=14, fontweight="bold", pad=10)

    fig.suptitle(f"{patient_id}  |  Axial Slice {idx}", color="white",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=CFG.save_dpi, bbox_inches="tight",
                facecolor=CFG.dark_bg, pad_inches=0.1)
    plt.close(fig)
    return out_path
