"""
tumor_metrics.py — Volume Analysis, Spatial Dimensions & Segmentation Scores
==============================================================================
Computes per-class volumes (mm³), bounding box, centroid, maximum diameter,
and (when GT is available) Dice, IoU, Precision, Recall.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG


def compute_volumes(mask: np.ndarray) -> dict:
    """Per-class voxel counts → mm³ volumes."""
    edema = int((mask == 1).sum()) * CFG.voxel_mm3
    core  = int((mask == 2).sum()) * CFG.voxel_mm3
    enh   = int((mask == 3).sum()) * CFG.voxel_mm3
    return {
        "edema_vol_mm3":     round(edema, 2),
        "core_vol_mm3":      round(core,  2),
        "enhancing_vol_mm3": round(enh,   2),
        "total_vol_mm3":     round(edema + core + enh, 2),
    }


def compute_bbox(mask: np.ndarray) -> dict:
    """Bounding box and centroid of the tumor region."""
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return {"xmin": 0, "xmax": 0, "ymin": 0, "ymax": 0,
                "zmin": 0, "zmax": 0,
                "centroid_x": 0.0, "centroid_y": 0.0, "centroid_z": 0.0}
    zn, yn, xn = coords.min(axis=0)
    zx, yx, xx = coords.max(axis=0)
    cz, cy, cx = coords.mean(axis=0).tolist()
    return {
        "xmin": int(xn), "xmax": int(xx),
        "ymin": int(yn), "ymax": int(yx),
        "zmin": int(zn), "zmax": int(zx),
        "centroid_x": round(cx, 2),
        "centroid_y": round(cy, 2),
        "centroid_z": round(cz, 2),
    }


def max_tumor_diameter(mask: np.ndarray) -> float:
    """Maximum Euclidean distance between any two tumor voxels."""
    coords = np.argwhere(mask > 0)
    if len(coords) < 2:
        return 0.0
    if len(coords) > 2000:
        idx = np.random.choice(len(coords), 2000, replace=False)
        coords = coords[idx]
    dists = cdist(coords, coords, metric="euclidean")
    return round(float(dists.max()), 2)


def segmentation_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Dice, IoU, Precision, Recall, Hausdorff95 — per region (WT/TC/ET)."""
    results = {}
    regions = {
        "WT": lambda m: m > 0,
        "TC": lambda m: (m == 2) | (m == 3),
        "ET": lambda m: m == 3,
    }
    for name, fn in regions.items():
        p = fn(pred).astype(np.float32).ravel()
        t = fn(gt).astype(np.float32).ravel()
        tp = (p * t).sum()
        fp = (p * (1 - t)).sum()
        fn_val = ((1 - p) * t).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn_val) if (tp + fn_val) > 0 else 0.0
        dice = 2 * tp / (2 * tp + fp + fn_val) if (2 * tp + fp + fn_val) > 0 else 0.0
        iou = tp / (tp + fp + fn_val) if (tp + fp + fn_val) > 0 else 0.0
        results[f"{name}_dice"] = round(dice, 4)
        results[f"{name}_iou"] = round(iou, 4)
        results[f"{name}_precision"] = round(precision, 4)
        results[f"{name}_recall"] = round(recall, 4)

        # Hausdorff distance (95th percentile)
        hd95 = hausdorff_95(fn(pred), fn(gt))
        results[f"{name}_hausdorff95"] = round(hd95, 2)

    return results


def hausdorff_95(pred_mask: np.ndarray, gt_mask: np.ndarray,
                 max_samples: int = 2000) -> float:
    """
    95th percentile Hausdorff distance between two binary masks.
    Uses surface voxels only for efficiency.
    """
    from scipy.ndimage import binary_erosion, generate_binary_structure

    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)

    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return float("inf") if pred_b.sum() != gt_b.sum() else 0.0

    struct = generate_binary_structure(3, 1)

    # Extract surface voxels
    pred_surface = pred_b & ~binary_erosion(pred_b, structure=struct)
    gt_surface = gt_b & ~binary_erosion(gt_b, structure=struct)

    pred_pts = np.argwhere(pred_surface).astype(np.float64)
    gt_pts = np.argwhere(gt_surface).astype(np.float64)

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return 0.0

    # Subsample for efficiency
    if len(pred_pts) > max_samples:
        idx = np.random.choice(len(pred_pts), max_samples, replace=False)
        pred_pts = pred_pts[idx]
    if len(gt_pts) > max_samples:
        idx = np.random.choice(len(gt_pts), max_samples, replace=False)
        gt_pts = gt_pts[idx]

    # Forward distances: pred → gt
    dists_fwd = cdist(pred_pts, gt_pts).min(axis=1)
    # Backward distances: gt → pred
    dists_bwd = cdist(gt_pts, pred_pts).min(axis=1)

    all_dists = np.concatenate([dists_fwd, dists_bwd])
    return float(np.percentile(all_dists, 95))


def detect_hemisphere(mask: np.ndarray) -> str:
    """Detect whether tumor is primarily in left or right hemisphere."""
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return "unknown"
    # In RAS orientation, the last axis (x) represents left-right
    mid = mask.shape[2] / 2.0
    centroid_x = coords[:, 2].mean()
    return "right" if centroid_x > mid else "left"


def compute_all_metrics(patient_id: str, mask: np.ndarray,
                        seg_gt: np.ndarray | None = None,
                        voxel_spacing: tuple = (1.0, 1.0, 1.0)) -> dict:
    """Compute all available metrics for a single patient."""
    row = {"patient_id": patient_id}
    row.update(compute_volumes(mask))
    row.update(compute_bbox(mask))
    row["max_diameter_mm"] = max_tumor_diameter(mask)
    row["hemisphere"] = detect_hemisphere(mask)
    row["voxel_spacing"] = list(voxel_spacing)
    if seg_gt is not None:
        row.update(segmentation_scores(mask, seg_gt))
    return row


def save_metrics(rows: list[dict], metrics_dir: str):
    """Save volumes and dimensions CSVs."""
    os.makedirs(metrics_dir, exist_ok=True)
    df = pd.DataFrame(rows)

    vol_cols = [c for c in ["patient_id", "edema_vol_mm3", "core_vol_mm3",
                            "enhancing_vol_mm3", "total_vol_mm3",
                            "max_diameter_mm"] if c in df.columns]
    vp = os.path.join(metrics_dir, "tumor_metrics.csv")
    df[vol_cols].to_csv(vp, index=False)

    dim_cols = [c for c in ["patient_id", "xmin", "xmax", "ymin", "ymax",
                            "zmin", "zmax", "centroid_x", "centroid_y",
                            "centroid_z"] if c in df.columns]
    dp = os.path.join(metrics_dir, "tumor_dimensions.csv")
    df[dim_cols].to_csv(dp, index=False)

    score_cols = [c for c in df.columns if "dice" in c or "iou" in c
                  or "precision" in c or "recall" in c]
    if score_cols:
        sp = os.path.join(metrics_dir, "segmentation_scores.csv")
        df[["patient_id"] + score_cols].to_csv(sp, index=False)
        print(f"  [Metrics] {sp}")

    print(f"  [Metrics] {vp}")
    print(f"  [Metrics] {dp}")
