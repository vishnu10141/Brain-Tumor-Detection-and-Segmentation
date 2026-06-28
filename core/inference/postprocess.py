"""
postprocess.py — Robust Segmentation Post-Processing
=======================================================
Addresses the common failure mode where a partially-trained model
over-segments by predicting tumor for nearly all voxels.

Pipeline:
  1. Brain masking — restrict predictions to brain tissue only
  2. Probability confidence thresholding — require minimum softmax
     confidence before assigning a tumor class
  3. Connected component filtering — remove small isolated regions
  4. Anatomical volume constraints — reject predictions where tumor
     volume exceeds a plausible fraction of brain volume
  5. Morphological closing — smooth boundaries
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (label as nd_label, binary_closing,
                           binary_dilation, binary_erosion,
                           generate_binary_structure, gaussian_filter)

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG


# ─────────────────────────────────────────────────────────────────────────────
# 1. Brain Masking
# ─────────────────────────────────────────────────────────────────────────────

def compute_brain_mask(mri_volume: np.ndarray, threshold_pct: float = 5.0) -> np.ndarray:
    """
    Create a brain mask from MRI volume.

    Uses intensity thresholding at the given percentile of non-zero voxels
    followed by morphological cleanup. This removes predictions in
    air/background regions outside the brain.
    """
    # Basic thresholding on non-zero voxels
    nonzero = mri_volume[mri_volume > 0]
    if len(nonzero) < 100:
        return (mri_volume > 0).astype(np.uint8)

    threshold = np.percentile(nonzero, threshold_pct)
    brain = (mri_volume > threshold).astype(np.uint8)

    # Fill holes with dilation + erosion
    struct = generate_binary_structure(3, 2)
    brain = binary_dilation(brain, structure=struct, iterations=2).astype(np.uint8)
    brain = binary_erosion(brain, structure=struct, iterations=2).astype(np.uint8)

    return brain


def apply_brain_mask(mask: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Zero out predictions outside the brain mask."""
    return (mask * brain).astype(np.int32)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Probability Confidence Thresholding
# ─────────────────────────────────────────────────────────────────────────────

def threshold_probabilities(probs: np.ndarray,
                            min_confidence: float = 0.60) -> np.ndarray:
    """
    Apply confidence thresholding to softmax probabilities.

    Only assigns a tumor class when the model is at least `min_confidence`
    certain. Background (class 0) is used for uncertain voxels.

    Parameters:
        probs           (C, D, H, W) softmax probabilities
        min_confidence  Minimum probability for a tumor class assignment

    Returns:
        (D, H, W) int32 mask with thresholded assignments
    """
    mask = probs.argmax(axis=0).astype(np.int32)

    # For each tumor class (1, 2, 3), check confidence
    max_probs = probs.max(axis=0)
    for cls in (1, 2, 3):
        low_conf = (mask == cls) & (max_probs < min_confidence)
        mask[low_conf] = 0

    return mask


# ─────────────────────────────────────────────────────────────────────────────
# 3. Connected Component Filtering
# ─────────────────────────────────────────────────────────────────────────────

def remove_small_components(mask: np.ndarray,
                            min_size: int = CFG.min_component_size) -> np.ndarray:
    """Remove connected components smaller than min_size voxels per class."""
    cleaned = np.zeros_like(mask)
    for c in range(1, 4):
        binary = (mask == c).astype(np.uint8)
        if binary.sum() == 0:
            continue
        labelled, n = nd_label(binary)
        for comp_id in range(1, n + 1):
            component = labelled == comp_id
            if component.sum() >= min_size:
                cleaned[component] = c
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# 4. Anatomical Volume Constraints
# ─────────────────────────────────────────────────────────────────────────────

def enforce_volume_constraints(mask: np.ndarray, brain_mask: np.ndarray,
                               max_tumor_fraction: float = 0.30) -> np.ndarray:
    """
    Reject implausible segmentations.

    If total tumor volume exceeds max_tumor_fraction of brain volume,
    keep only the largest connected component per class and warn.
    This catches catastrophic over-segmentation.
    """
    brain_voxels = brain_mask.sum()
    if brain_voxels == 0:
        return mask

    tumor_voxels = (mask > 0).sum()
    fraction = tumor_voxels / brain_voxels

    if fraction <= max_tumor_fraction:
        return mask

    print(f"    [POSTPROCESS] Tumor={fraction*100:.1f}% of brain — clipping to largest components")

    cleaned = np.zeros_like(mask)
    for c in range(1, 4):
        binary = (mask == c).astype(np.uint8)
        if binary.sum() == 0:
            continue
        labelled, n = nd_label(binary)
        if n == 0:
            continue

        # Keep only the largest component
        sizes = [(labelled == i).sum() for i in range(1, n + 1)]
        largest_id = np.argmax(sizes) + 1
        cleaned[labelled == largest_id] = c

    # If still too large after keeping only largest, further shrink
    remaining = (cleaned > 0).sum()
    if brain_voxels > 0 and remaining / brain_voxels > max_tumor_fraction:
        print(f"    [POSTPROCESS] Still {remaining/brain_voxels*100:.1f}% — reducing aggressively")
        # Erode to reduce size
        struct = generate_binary_structure(3, 1)
        iters = 0
        while (cleaned > 0).sum() / brain_voxels > max_tumor_fraction and iters < 10:
            for c in range(1, 4):
                binary = (cleaned == c).astype(bool)
                if binary.sum() > 0:
                    eroded = binary_erosion(binary, structure=struct, iterations=1)
                    cleaned[(cleaned == c) & ~eroded] = 0
            iters += 1

    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# 5. Morphological Smoothing
# ─────────────────────────────────────────────────────────────────────────────

def smooth_boundaries(mask: np.ndarray,
                      iterations: int = CFG.morpho_closing_iters) -> np.ndarray:
    """Morphological closing to smooth tumor boundaries."""
    struct = generate_binary_structure(3, 2)
    smoothed = np.zeros_like(mask)
    for c in range(1, 4):
        binary = (mask == c).astype(np.uint8)
        if binary.sum() > 0:
            closed = binary_closing(binary, structure=struct,
                                    iterations=iterations)
            smoothed[closed & (smoothed == 0)] = c
    return smoothed


def smooth_probabilities(probs: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    """Gaussian smoothing on softmax probability maps."""
    smoothed = np.zeros_like(probs)
    for c in range(probs.shape[0]):
        smoothed[c] = gaussian_filter(probs[c], sigma=sigma)
    return smoothed


# ─────────────────────────────────────────────────────────────────────────────
# Full Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def postprocess(mask: np.ndarray, probs: np.ndarray | None = None,
                mri_volume: np.ndarray | None = None,
                smooth_probs: bool = False,
                min_confidence: float = 0.30) -> np.ndarray:
    """
    Full post-processing pipeline.

    1. Probability confidence thresholding (if probs available)
    2. Brain masking (if mri_volume available)
    3. Connected component filtering
    4. Anatomical volume constraints
    5. Morphological smoothing

    Parameters:
        mask           (D,H,W) int32 argmax predictions
        probs          (C,D,H,W) softmax probabilities (optional)
        mri_volume     (D,H,W) float32 any MRI modality for brain mask
        smooth_probs   Whether to Gaussian-smooth probabilities first
        min_confidence Minimum softmax confidence for tumor classes
    """
    # 1. Probability thresholding
    if probs is not None:
        if smooth_probs:
            probs = smooth_probabilities(probs, sigma=0.5)

        mask = threshold_probabilities(probs, min_confidence=min_confidence)

    # 2. Brain masking
    brain_mask = None
    if mri_volume is not None:
        brain_mask = compute_brain_mask(mri_volume)
        mask = apply_brain_mask(mask, brain_mask)

    # 3. Connected component filtering
    mask = remove_small_components(mask, min_size=max(CFG.min_component_size, 10))

    # 4. Volume constraints
    if brain_mask is not None:
        mask = enforce_volume_constraints(mask, brain_mask, max_tumor_fraction=0.30)

    # 5. Morphological smoothing
    mask = smooth_boundaries(mask)

    return mask.astype(np.int32)
