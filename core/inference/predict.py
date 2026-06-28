"""
predict.py — Inference Pipeline
==================================
Model loading, patient preprocessing, and forward pass with optional TTA.

Usage (CLI):
  python brain_tumor_ai/inference/predict.py --patient_dir /path/to/BraTS20_Training_001

Library:
  from brain_tumor_ai.inference.predict import load_model, load_patient, run_inference
"""

from __future__ import annotations

import os
import sys
import glob
import argparse
import logging
import numpy as np
import nibabel as nib
import torch
from scipy.ndimage import zoom as ndi_zoom, gaussian_filter

logging.basicConfig(
    filename="pipeline.log",
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.models.residual_attention_unet_v3_2 import build_model
from brain_tumor_ai.inference.postprocess import postprocess


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_file(pdir: str, suffix: str) -> str | None:
    for ext in [".nii", ".nii.gz"]:
        hits = glob.glob(os.path.join(pdir, f"*_{suffix}{ext}"))
        if hits:
            return hits[0]
    return None


def preprocess_volume(vol: np.ndarray) -> np.ndarray:
    brain = vol > 0
    if brain.sum() > 100:
        lo, hi = np.percentile(vol[brain], (0.5, 99.5))
        vol = np.clip(vol, lo, hi)
    if brain.sum() > 0:
        m, s = vol[brain].mean(), vol[brain].std()
        vol = (vol - m) / max(s, 1e-8)
        vol[~brain] = 0.0
    return vol.astype(np.float32)


def remap_labels(seg: np.ndarray) -> np.ndarray:
    out = np.zeros_like(seg, dtype=np.int32)
    for src, dst in CFG.label_map.items():
        out[seg == src] = dst
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Patient loading
# ─────────────────────────────────────────────────────────────────────────────

def load_patient(patient_dir: str, target_size: int = CFG.target_size) -> dict:
    """
    Load and preprocess all 4 modalities (+ optional GT seg).

    Returns dict:
      tensor      (1, 4, D, H, W) FloatTensor
      flair_raw   (D, H, W) float32 — un-normalised FLAIR for display
      seg_gt      (D, H, W) int32 or None
      patient_id  str
    """
    pid  = os.path.basename(patient_dir)
    vols, raw_flair = [], None

    for i, mod in enumerate(CFG.modalities):
        f = find_file(patient_dir, mod)
        if f is None:
            raise FileNotFoundError(f"Missing '{mod}' in {patient_dir}")
        vol = np.asarray(nib.load(f).dataobj, dtype=np.float32)
        if i == 0:
            raw_flair = vol.copy()
        vol = preprocess_volume(vol)
        d, h, w = vol.shape
        vol = ndi_zoom(vol, (target_size/d, target_size/h, target_size/w),
                       order=1).astype(np.float32)
        vols.append(vol)

    d, h, w = raw_flair.shape
    raw_flair = ndi_zoom(raw_flair,
                         (target_size/d, target_size/h, target_size/w),
                         order=1).astype(np.float32)

    tensor = torch.from_numpy(np.stack(vols, axis=0)).unsqueeze(0)

    seg_gt = None
    sp = find_file(patient_dir, "seg")
    if sp:
        gt = np.asarray(nib.load(sp).dataobj, dtype=np.float32)
        d, h, w = gt.shape
        gt = ndi_zoom(gt, (target_size/d, target_size/h, target_size/w),
                      order=0).astype(np.int32)
        seg_gt = remap_labels(gt)

    return {"tensor": tensor, "flair_raw": raw_flair,
            "seg_gt": seg_gt, "patient_id": pid}


def load_patient_all_modalities(patient_dir: str,
                                target_size: int = CFG.target_size) -> dict:
    """
    Load all 4 modalities as raw volumes + preprocessed tensor + GT.

    All volumes are converted to **canonical RAS orientation** using
    nib.as_closest_canonical() before any processing. Voxel spacing
    is extracted from the NIfTI header for physically-accurate rendering.

    Returns dict:
      tensor        (1, 4, D, H, W) FloatTensor
      flair_raw     (D, H, W) float32 — RAS-oriented, resized, unnormalized
      t1_raw        (D, H, W) float32
      t1ce_raw      (D, H, W) float32
      t2_raw        (D, H, W) float32
      seg_gt        (D, H, W) int32 or None
      patient_id    str
      affine        (4,4) NIfTI affine matrix (RAS canonical)
      voxel_spacing (sz, sy, sx) in mm
      original_shape (D, H, W) before resizing
    """
    pid = os.path.basename(patient_dir)
    vols, raw_vols = [], {}
    affine = None
    voxel_spacing = (1.0, 1.0, 1.0)
    original_shape = None

    for i, mod in enumerate(CFG.modalities):
        f = find_file(patient_dir, mod)
        if f is None:
            raise FileNotFoundError(f"Missing '{mod}' in {patient_dir}")

        # Load and convert to canonical RAS orientation
        nii = nib.load(f)
        nii_canonical = nib.as_closest_canonical(nii)
        vol = np.asarray(nii_canonical.dataobj, dtype=np.float32)

        if i == 0:
            affine = nii_canonical.affine
            original_shape = vol.shape
            pixdim = nii_canonical.header.get_zooms()
            if pixdim and len(pixdim) >= 3:
                voxel_spacing = tuple(float(p) for p in pixdim[:3])

        # Resize raw volume (no normalization — for display)
        d, h, w = vol.shape
        zoom_factors = (target_size / d, target_size / h, target_size / w)
        raw_resized = ndi_zoom(vol, zoom_factors, order=1).astype(np.float32)
        raw_vols[mod] = raw_resized

        # Preprocess for model input (normalize + resize)
        vol_pp = preprocess_volume(vol)
        vol_pp = ndi_zoom(vol_pp, zoom_factors, order=1).astype(np.float32)
        vols.append(vol_pp)

    tensor = torch.from_numpy(np.stack(vols, axis=0)).unsqueeze(0)

    # Load ground truth segmentation (also RAS canonical)
    seg_gt = None
    sp = find_file(patient_dir, "seg")
    if sp:
        gt_nii = nib.load(sp)
        gt_nii_canonical = nib.as_closest_canonical(gt_nii)
        gt = np.asarray(gt_nii_canonical.dataobj, dtype=np.float32)
        d, h, w = gt.shape
        gt = ndi_zoom(gt, (target_size / d, target_size / h, target_size / w),
                      order=0).astype(np.int32)
        seg_gt = remap_labels(gt)

    return {
        "tensor": tensor,
        "flair_raw": raw_vols.get("flair"),
        "t1_raw": raw_vols.get("t1"),
        "t1ce_raw": raw_vols.get("t1ce"),
        "t2_raw": raw_vols.get("t2"),
        "seg_gt": seg_gt,
        "patient_id": pid,
        "affine": affine,
        "voxel_spacing": voxel_spacing,
        "original_shape": original_shape,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(device: torch.device | str = "cpu",
               checkpoint: str | None = None) -> torch.nn.Module:

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str if device == "cpu" else device)

    ckpt_path = checkpoint or CFG.checkpoint_path

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    logging.info(f"Loading model checkpoint: {ckpt_path} on {device}")

    ckpt = torch.load(ckpt_path, map_location=device)

    # -------- Robust checkpoint parsing --------
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "model_state" in ckpt:
            state_dict = ckpt["model_state"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt
    # -------------------------------------------

    # Remove possible "module." prefix from multi-GPU training
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        # Backward compatibility for out -> output_conv
        if k == "out.weight":
            k = "output_conv.weight"
        elif k == "out.bias":
            k = "output_conv.bias"
        new_state[k] = v

    # -------- Automated Architecture Detection --------
    if "enc1.res.conv1.weight" in new_state:
        arch = "residual_attention_unet_v3_2"
        f = new_state["enc1.res.conv1.weight"].shape[0]
        from brain_tumor_ai.models.residual_attention_unet_v3_2 import build_model as build_res
        model = build_res(in_channels=4, num_classes=4, base_filters=f)
    elif "enc1.conv.block.0.weight" in new_state:
        arch = "attention_unet_3d"
        f = new_state["enc1.conv.block.0.weight"].shape[0]
        # In case the user runs a different 3D checkpoint
        try:
            from segmentation_3d.attention_unet_3d import AttentionUNet3D
            model = AttentionUNet3D(in_channels=4, num_classes=4, base_filters=f)
        except ImportError:
            print("  [WARN] attention_unet_3d missing, using fallback build.")
            from brain_tumor_ai.models.residual_attention_unet_v3_2 import build_model as build_res
            model = build_res(in_channels=4, num_classes=4, base_filters=f)
    else:
        arch = "unknown"
        print("  [WARN] Unknown architecture format, defaulting to V3.2")
        from brain_tumor_ai.models.residual_attention_unet_v3_2 import build_model as build_res
        model = build_res(in_channels=4, num_classes=4, base_filters=32)

    print(f"Detected architecture: {arch}")

    missing, unexpected = model.load_state_dict(new_state, strict=False)

    loaded = len(model.state_dict()) - len(missing)
    total = len(model.state_dict())

    print(f"Loaded {loaded}/{total} weights successfully")

    if loaded / total < 0.90:
        if missing:
            print(f"[WARN] Missing keys (first 5): {missing[:5]}")
        if unexpected:
            print(f"[WARN] Unexpected keys (first 5): {unexpected[:5]}")
        raise RuntimeError(f"Failed to load checkpoint: only {loaded}/{total} components successfully extracted (< 90%).")

    model = model.to(device)
    model.eval()
    
    logging.info("Model loaded successfully")

    return model

# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(tensor: torch.Tensor, model: torch.nn.Module,
                  device: torch.device, use_tta: bool = False,
                  apply_postprocess: bool = True,
                  mri_volume: np.ndarray | None = None,
                  ) -> tuple[np.ndarray, np.ndarray]:
    """
    Forward pass with optional TTA + probability smoothing + post-processing.

    TTA strategy (when enabled):
        1. Run the model on the original volume + 3 axis-flipped copies
        2. Apply softmax to EACH prediction independently (proper probability space)
        3. Average the 4 probability maps
        4. Gaussian-smooth each class channel (sigma=0.8) for cleaner edges
        5. Argmax → segmentation mask

    Parameters:
        tensor             (1, 4, D, H, W) input tensor
        model              Trained model
        device             Compute device
        use_tta            Enable test-time augmentation
        apply_postprocess  Apply post-processing pipeline
        mri_volume         (D, H, W) MRI volume for brain masking

    Returns:
      mask  : (D,H,W) int32, classes {0,1,2,3}
      probs : (4,D,H,W) float32 softmax
    """
    model.eval()
    logging.info("Inference started")

    def _fwd_probs(t: torch.Tensor) -> torch.Tensor:
        """Single forward pass → probabilities on CPU.
        NOTE: model.forward() already applies F.softmax(dim=1) — do NOT re-apply.
        """
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                probs = model(t.to(device))
        return probs.cpu()

    if use_tta:
        # ── TTA: average softmax probabilities across 4 augmentations ──
        preds = []

        # Original
        preds.append(_fwd_probs(tensor))

        # Flip along depth (dim=2), height (dim=3), width (dim=4)
        for flip_dim in [2, 3, 4]:
            x_flip = torch.flip(tensor, dims=[flip_dim])
            p      = _fwd_probs(x_flip)
            # Un-flip the prediction back to original orientation
            preds.append(torch.flip(p, dims=[flip_dim]))

        # Average in probability space (not logit space)
        probs = torch.mean(torch.stack(preds, dim=0), dim=0)[0]  # (4, D, H, W)
        probs = probs.numpy().astype(np.float32)
        logging.info("TTA: averaged 4 augmentation predictions")
    else:
        probs = _fwd_probs(tensor)[0].numpy().astype(np.float32)  # (4, D, H, W)

    # ── Probability smoothing — cleaner tumor boundaries ──────────────────
    for c in range(probs.shape[0]):
        probs[c] = gaussian_filter(probs[c], sigma=0.5)

    # ── Confidence filtering — suppress noisy weak predictions ────────────
    confidence = probs.max(axis=0)
    mask = probs.argmax(axis=0).astype(np.int32)
    mask[confidence < 0.30] = 0

    # Debug: print voxel counts per class
    for cls_id in range(4):
        name = CFG.class_names.get(cls_id, f"Class {cls_id}")
        count = int((mask == cls_id).sum())
        print(f"  [PRE-POST] {name}: {count:,} voxels")

    if np.sum(mask > 0) < 20:
        msg = "Warning: extremely small tumor prediction"
        print(msg)
        logging.warning(msg)

    # Save raw mask before postprocess for safety fallback
    raw_mask = mask.copy()

    if apply_postprocess:
        mask = postprocess(mask, probs=probs, mri_volume=mri_volume)

    # Safety fallback: if postprocess killed everything but raw had tumor
    if np.sum(mask > 0) == 0 and np.sum(raw_mask > 0) > 0:
        print("  [SAFETY] Postprocess removed all voxels — restoring raw prediction")
        logging.warning("Postprocess fallback activated")
        mask = raw_mask

    # Debug: final voxel counts
    for cls_id in range(4):
        name = CFG.class_names.get(cls_id, f"Class {cls_id}")
        count = int((mask == cls_id).sum())
        print(f"  [FINAL]    {name}: {count:,} voxels")

    logging.info("Prediction completed")
    return mask, probs


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(device, args.checkpoint)
    pdata  = load_patient(args.patient_dir)
    mask, probs = run_inference(pdata["tensor"], model, device,
                                use_tta=not args.no_tta)

    labels, counts = np.unique(mask, return_counts=True)
    print("Prediction:")
    for l, c in zip(labels, counts):
        name = CFG.class_names.get(int(l), f"Class {int(l)}")
        print(f"  {name:12s}: {c:,} voxels")

    if args.output:
        np.save(args.output, mask)
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
