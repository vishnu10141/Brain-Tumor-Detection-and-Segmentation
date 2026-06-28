"""
preprocessing.py — Robust NIfTI Loading + Normalization
=========================================================
Loads from BytesIO with fallback for .nii.gz files.
Matches the exact preprocessing used during training.

Returns: (tensor, raw_resized_dict, meta_dict, elapsed_s)
"""

from __future__ import annotations

import io
import gzip
import time
import tempfile
import os

import numpy as np
import nibabel as nib
import torch
from scipy.ndimage import zoom

# MUST match training config exactly
TARGET_SIZE = 128
MODALITIES = ["flair", "t1", "t1ce", "t2"]


def _load_nifti_from_bytes(raw_bytes: bytes) -> nib.Nifti1Image:
    """Load a NIfTI image entirely from in-memory bytes, preventing Windows file-lock issues."""
    try:
        # Check if gzip-compressed and decompress into memory
        if raw_bytes[:2] == b'\x1f\x8b':
            raw_bytes = gzip.decompress(raw_bytes)

        # Load pure bytes via FileHolder
        buf = io.BytesIO(raw_bytes)
        fh = nib.FileHolder(fileobj=buf)
        img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        
        # Validate data shapes to ensure clean load
        shape = img.header.get_data_shape()
        if len(shape) < 3 or not all(s > 0 for s in shape[:3]):
            raise ValueError(f"Invalid geometry shape detected: {shape}")
            
        # Copy data and affine purely into memory to detached from buffer
        data = np.array(img.dataobj)
        affine = img.affine.copy()
        header = img.header.copy()
        
        # Create a fresh detached object
        detached_img = nib.Nifti1Image(data, affine, header)
        return nib.as_closest_canonical(detached_img)
        
    except Exception as e:
        print(f"  [PREPROCESS] In-memory load failed: {e}")
        raise RuntimeError(f"Failed to cleanly load NIfTI from memory: {e}")


def _normalize_volume(vol: np.ndarray) -> np.ndarray:
    """Z-score normalization with percentile clipping (matches training)."""
    brain = vol > 0
    if brain.sum() > 100:
        lo, hi = np.percentile(vol[brain], (0.5, 99.5))
        vol = np.clip(vol, lo, hi)
    if brain.sum() > 0:
        mu = vol[brain].mean()
        sd = max(vol[brain].std(), 1e-8)
        vol = (vol - mu) / sd
        vol[~brain] = 0.0
    return vol.astype(np.float32)


def _resize_volume(vol: np.ndarray, target: int, order: int = 1) -> np.ndarray:
    """Resize to (target, target, target)."""
    d, h, w = vol.shape
    return zoom(vol, (target / d, target / h, target / w), order=order).astype(np.float32)


def preprocess_mri(bytes_dict: dict):
    """
    Parameters
    ----------
    bytes_dict : dict  {modality_name: bytes}

    Returns
    -------
    tensor, raw_resized, meta_dict, elapsed_s
    """
    t0 = time.time()

    if not bytes_dict:
        return None, {}, {}, 0.0

    print(f"\n  [PREPROCESS] ===================================================")
    print(f"  [PREPROCESS] Received {len(bytes_dict)} modalities: {list(bytes_dict.keys())}")
    print(f"  [PREPROCESS] TARGET_SIZE = {TARGET_SIZE}")
    print(f"  [PREPROCESS] MODALITIES order = {MODALITIES}")

    # ── 1. Load all NIfTI volumes from memory ──────────────────────────────
    raw_volumes: dict[str, np.ndarray] = {}
    meta_dict = {}

    for mod, raw_bytes in bytes_dict.items():
        print(f"  [PREPROCESS] Loading '{mod}': {len(raw_bytes):,} bytes", end="")
        img = _load_nifti_from_bytes(raw_bytes)
        data = img.get_fdata(dtype=np.float32)
        print(f"  -> shape={data.shape}  range=[{data.min():.1f}, {data.max():.1f}]")

        if data.ndim != 3:
            raise ValueError(f"MRI '{mod}' must be 3D, got {data.shape}")
        if np.isnan(data).any():
            data = np.nan_to_num(data)

        if not meta_dict:
            meta_dict = {
                "original_shape": data.shape,
                "affine": img.affine.copy(),
                "spacing": tuple(img.header.get_zooms()[:3]),
            }
            print(f"  [PREPROCESS] Spacing: {meta_dict['spacing']}")
            print(f"  [PREPROCESS] Orientation: {nib.aff2axcodes(img.affine)}")

        del img
        raw_volumes[mod] = data

    # ── 2. Build tensor: normalize + resize each modality ──────────────────
    norm_vols = []
    raw_resized = {}
    fallback = next(iter(raw_volumes.values()))

    for i, mod in enumerate(MODALITIES):
        data = raw_volumes.get(mod, fallback).copy()

        # Keep original raw resolution for visualization (e.g. 240x240x155)
        raw_resized[mod] = data

        # Normalize then resize for inference
        normed = _normalize_volume(data)
        resized = _resize_volume(normed, TARGET_SIZE, order=1)
        norm_vols.append(resized)

        print(f"  [PREPROCESS] Ch{i} ({mod:6s}): "
              f"norm_range=[{resized.min():.2f}, {resized.max():.2f}]  "
              f"brain_voxels={int((resized != 0).sum()):,}")

    # Stack: (4, D, H, W) → (1, 4, D, H, W)
    tensor = torch.from_numpy(np.stack(norm_vols, axis=0)).unsqueeze(0)

    elapsed_s = time.time() - t0
    print(f"  [PREPROCESS] Final tensor: {tuple(tensor.shape)}")
    print(f"  [PREPROCESS] Range: [{tensor.min():.2f}, {tensor.max():.2f}]")
    print(f"  [PREPROCESS] Time: {elapsed_s:.2f}s")
    print(f"  [PREPROCESS] ===================================================\n")

    return tensor, raw_resized, meta_dict, elapsed_s
