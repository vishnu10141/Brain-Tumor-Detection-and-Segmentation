"""
explainability.py — Clinical Explainability Module
=====================================================
Provides ONLY the computation methods needed for the clinical
explainability pipeline:

  1. Grad-CAM   — gradient-weighted class activation maps (used as
                   refined importance signal, masked to tumor region)

Public API
----------
compute_gradcam(model, tensor, device, ...)     → np.ndarray (D,H,W)
slice_heatmap(vol, idx, axis)                   → np.ndarray (H,W)
describe_gradcam_regions(cam, mask, n)          → list[dict]
feature_importance_scores(cam, mask)            → dict

REMOVED (noisy / non-clinical):
  - Integrated Gradients
  - Occlusion Sensitivity
  - SmoothGrad
  - Raw Attention Maps
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


# ──────────────────────────────────────────────────────────────────────────────
# Internal hook for Grad-CAM
# ──────────────────────────────────────────────────────────────────────────────

class _GradCAMHook:
    def __init__(self, module: nn.Module):
        self.activation = None
        self.gradient   = None
        self._fwd = module.register_forward_hook(self._save_act)
        self._bwd = module.register_full_backward_hook(self._save_grad)

    def _save_act(self, _, __, out):
        self.activation = out.detach()

    def _save_grad(self, _, __, grad_out):
        self.gradient = grad_out[0].detach()

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()


_CANDIDATE_LAYERS = ["enc4.res", "bottleneck", "enc3.res", "enc2.res", "enc1.res"]


def _find_best_layer(model: nn.Module, preferred: str | None = None):
    named = dict(model.named_modules())
    if preferred:
        for n, m in named.items():
            if preferred in n:
                return m
    for cand in _CANDIDATE_LAYERS:
        for n, m in named.items():
            if cand in n:
                return m
    last = None
    for _, m in named.items():
        if isinstance(m, nn.Conv3d):
            last = m
    return last


def _normalize(arr: np.ndarray, clip_low_pct: float = 20.0) -> np.ndarray:
    """Clip noise floor moderately, then normalize to [0, 1]."""
    arr = arr.astype(np.float32)
    low = np.percentile(arr, clip_low_pct)
    arr = np.clip(arr - low, 0, None)
    vmax = arr.max()
    return arr / vmax if vmax > 1e-8 else arr


# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM (the ONLY XAI signal retained)
# ──────────────────────────────────────────────────────────────────────────────

def compute_gradcam(
    model: nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    target_layer_name: str = "enc4.res",
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """
    3-D Grad-CAM++ : backprop → gradient-weighted activations → upsample
    → Gaussian smooth → normalize.
    Returns (D, H, W) float32 in [0, 1].
    """
    D, H, W = tensor.shape[2:]
    layer   = _find_best_layer(model, target_layer_name)
    if layer is None:
        return np.zeros((D, H, W), dtype=np.float32)

    hook = _GradCAMHook(layer)
    inp  = tensor.to(device).float().detach().requires_grad_(True)

    was_training = model.training
    model.eval()
    model.zero_grad()

    try:
        out   = model(inp)
        # Sum of tumor classes (1,2,3) as target score
        score = out[:, 1:, :, :, :].sum()
        score.backward()
    except Exception:
        hook.remove()
        model.zero_grad()
        if was_training: model.train()
        return np.zeros((D, H, W), dtype=np.float32)
    finally:
        model.zero_grad()
        if was_training: model.train()

    if hook.activation is None or hook.gradient is None:
        hook.remove()
        return np.zeros((D, H, W), dtype=np.float32)

    # Grad-CAM++ weighting
    grads = hook.gradient
    acts = hook.activation
    weights = (grads ** 2) / (2 * grads ** 2 + acts * grads ** 3 + 1e-8)
    weights = weights.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True)).squeeze()

    hook.remove()

    if cam.ndim < 3:
        return np.zeros((D, H, W), dtype=np.float32)

    if cam.shape != (D, H, W):
        cam = F.interpolate(cam.float().unsqueeze(0).unsqueeze(0),
                            size=(D, H, W), mode="trilinear",
                            align_corners=False).squeeze()

    cam_np = cam.detach().cpu().numpy()
    if smooth_sigma > 0:
        cam_np = gaussian_filter(cam_np, sigma=smooth_sigma)
    # Threshold: zero out activation below 30th percentile
    p30 = np.percentile(cam_np[cam_np > 0], 30) if (cam_np > 0).any() else 0
    cam_np[cam_np < p30] = 0.0
    result = _normalize(cam_np)
    if result.max() < 0.01:
        cam_np2 = cam.detach().cpu().numpy()
        if smooth_sigma > 0:
            cam_np2 = gaussian_filter(cam_np2, sigma=smooth_sigma)
        return _normalize(cam_np2)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Slice helper
# ──────────────────────────────────────────────────────────────────────────────

def slice_heatmap(vol: np.ndarray, idx: int, axis: int = 0) -> np.ndarray:
    """Safe 2-D extraction from (D,H,W) volume along axis."""
    v = vol.squeeze() if vol.ndim > 3 else vol
    if v.ndim != 3:
        return np.zeros((96, 96), dtype=np.float32)
    idx = int(np.clip(idx, 0, v.shape[axis] - 1))
    return np.take(v, idx, axis=axis).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Region descriptions
# ──────────────────────────────────────────────────────────────────────────────

def describe_gradcam_regions(cam: np.ndarray, mask: np.ndarray, n_top: int = 3) -> list:
    """8-quadrant spatial analysis of CAM activations."""
    D, H, W = cam.shape
    mid = (D // 2, H // 2, W // 2)
    labels = {
        (0,0,0): "Left Frontal",   (0,0,1): "Right Frontal",
        (0,1,0): "Left Occipital", (0,1,1): "Right Occipital",
        (1,0,0): "Left Superior",  (1,0,1): "Right Superior",
        (1,1,0): "Left Inferior",  (1,1,1): "Right Inferior",
    }
    results = []
    for (dhi, hhi, whi), label in labels.items():
        ds = slice(0 if dhi==0 else mid[0], mid[0] if dhi==0 else D)
        hs = slice(0 if hhi==0 else mid[1], mid[1] if hhi==0 else H)
        ws = slice(0 if whi==0 else mid[2], mid[2] if whi==0 else W)
        rc = cam[ds, hs, ws]; rm = mask[ds, hs, ws] if mask is not None else None
        mean_act = float(rc.mean())
        overlap  = float((rc>0.5).sum()) / float(rm.sum()+1e-8) if rm is not None else 0.0
        results.append({"region": label, "mean_activation": round(mean_act, 4),
                        "overlap_with_tumor": round(min(overlap, 1.0), 4)})
    results.sort(key=lambda x: x["mean_activation"], reverse=True)
    return results[:n_top]


# ──────────────────────────────────────────────────────────────────────────────
# Feature importance summary (for bar chart)
# ──────────────────────────────────────────────────────────────────────────────

def feature_importance_scores(cam: np.ndarray, mask: np.ndarray) -> dict:
    """
    Decompose CAM scores into named anatomical / functional features.

    Returns dict suitable for a horizontal bar chart:
        {"Feature Name": importance_score (0–100)}
    """
    if cam is None or mask is None:
        return {}

    cam = cam.astype(np.float32)
    mask_bool = mask > 0

    D, H, W = cam.shape
    tumor_act = float(cam[mask_bool].mean()) if mask_bool.sum() > 0 else 0.0

    # Spatial bias
    zz, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    center = np.array([D/2, H/2, W/2])
    dist   = np.sqrt((zz-center[0])**2 + (yy-center[1])**2 + (xx-center[2])**2)
    max_dist = dist.max() + 1e-8
    periph  = float(cam[dist > 0.5*max_dist].mean()) / (cam.mean() + 1e-8)
    central = float(cam[dist <= 0.5*max_dist].mean()) / (cam.mean() + 1e-8)

    # Intensity layers (depth: axial)
    top_act = float(cam[:D//3].mean())
    mid_act = float(cam[D//3:2*D//3].mean())
    bot_act = float(cam[2*D//3:].mean())

    raw = {
        "Tumor Region Focus":   tumor_act * 100,
        "Peripheral Attention": periph    * 50,
        "Central Attention":    central   * 50,
        "Superior Slices":      top_act   * 100,
        "Mid-Brain Slices":     mid_act   * 100,
        "Inferior Slices":      bot_act   * 100,
    }
    # Normalize to 0–100
    max_v = max(raw.values()) + 1e-8
    return {k: round(v / max_v * 100, 1) for k, v in raw.items()}
