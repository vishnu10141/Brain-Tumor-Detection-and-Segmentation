"""
growth_simulation.py — Tumor Growth Direction Estimation & Simulation
=====================================================================
Estimates potential tumor growth direction from a single scan using
PCA analysis on tumor voxel coordinates.

Growth Estimation Method:
  1. Extract all non-zero tumor voxel coordinates
  2. Perform PCA → 3 principal components
  3. PC1 = dominant elongation axis = estimated primary growth direction
  4. Tumor asymmetry along PC1 → growth is more likely toward the
     less-dense end (the "advancing front")
"""

from __future__ import annotations

import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG


def estimate_growth_direction(mask: np.ndarray,
                              voxel_spacing: tuple = (1., 1., 1.)
                              ) -> dict:
    """
    Estimate tumor growth direction from mask shape via PCA.

    Returns dict:
        centroid         (z, y, x) in mm
        principal_axes   list of 3 axes [(z,y,x), ...]
        growth_vector    (z, y, x) — estimated primary growth direction
        growth_vector_mm physical growth vector
        elongation_ratio PC1_var / PC2_var — how elongated the tumor is
        tumor_voxels     number of tumor voxels
    """
    coords = np.argwhere(mask > 0).astype(np.float64)
    if len(coords) < 10:
        return {
            "centroid": (0., 0., 0.),
            "principal_axes": [],
            "growth_vector": (0., 0., 0.),
            "growth_vector_mm": (0., 0., 0.),
            "elongation_ratio": 1.0,
            "tumor_voxels": 0,
        }

    # Scale by voxel spacing
    spacing = np.array(voxel_spacing, dtype=np.float64)
    coords_mm = coords * spacing

    centroid = coords_mm.mean(axis=0)
    centered = coords_mm - centroid

    # PCA via SVD
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Sort by descending eigenvalue
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # PC1 = primary growth direction
    pc1 = eigenvectors[:, 0]

    # Determine growth direction: project all points onto PC1,
    # the growth front is estimated as the direction with fewer
    # voxels (less dense = more room to grow)
    projections = centered @ pc1
    median_proj = np.median(projections)
    positive_density = (projections > median_proj).sum()
    negative_density = (projections < median_proj).sum()

    # Growth toward the less-dense side
    if positive_density < negative_density:
        growth_dir = pc1.copy()
    else:
        growth_dir = -pc1.copy()

    # Normalize
    norm = np.linalg.norm(growth_dir)
    if norm > 0:
        growth_dir = growth_dir / norm

    elongation = eigenvalues[0] / max(eigenvalues[1], 1e-8)

    principal_axes = [eigenvectors[:, i].tolist() for i in range(min(3, len(eigenvalues)))]

    return {
        "centroid": tuple(round(c, 2) for c in centroid),
        "principal_axes": principal_axes,
        "growth_vector": tuple(round(g, 4) for g in growth_dir),
        "growth_vector_mm": tuple(round(g * 5.0, 2) for g in growth_dir),
        "elongation_ratio": round(float(elongation), 3),
        "tumor_voxels": int(len(coords)),
    }


def growth_direction_description(growth_data: dict) -> str:
    """Generate a human-readable description of growth direction."""
    gv = growth_data.get("growth_vector", (0, 0, 0))
    centroid = growth_data.get("centroid", (0, 0, 0))
    elongation = growth_data.get("elongation_ratio", 1.0)

    # Determine primary direction
    abs_gv = [abs(g) for g in gv]
    max_axis = abs_gv.index(max(abs_gv))

    axis_names = ["superior-inferior", "anterior-posterior", "left-right"]
    direction_labels = [
        ("superiorly", "inferiorly"),
        ("anteriorly", "posteriorly"),
        ("leftward", "rightward"),
    ]

    axis_name = axis_names[max_axis]
    direction = direction_labels[max_axis][0 if gv[max_axis] > 0 else 1]

    # Determine hemisphere
    brain_mid = 64  # approximate center for 128³
    hemisphere = "left" if centroid[2] > brain_mid else "right"

    # Determine region
    if centroid[0] > brain_mid * 1.2:
        region = "frontal"
    elif centroid[0] < brain_mid * 0.8:
        region = "occipital"
    else:
        region = "parietal"

    desc = (
        f"The tumor is located in the {hemisphere} {region} region. "
        f"Growth analysis suggests the primary expansion direction is "
        f"{direction} along the {axis_name} axis "
        f"(elongation ratio: {elongation:.1f}x)."
    )
    return desc
