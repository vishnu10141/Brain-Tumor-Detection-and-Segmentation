"""
clinical_summary.py — Rule-Based Clinical Summary Generator
=============================================================
Generates a structured, human-readable clinical summary from segmentation
output. NO machine learning is used — all analysis is purely rule-based,
derived from the predicted mask geometry and volumetrics.

Public API
----------
generate_clinical_summary(mask, flair_raw, volumes_cm3, features) → dict
"""

import numpy as np


def generate_clinical_summary(
    mask: np.ndarray,
    flair_raw: np.ndarray,
    volumes_cm3: dict,
    features: dict,
) -> dict:
    """
    Generate a complete clinical summary from segmentation outputs.

    Parameters
    ----------
    mask        : (D, H, W) int32 segmentation mask (0=bg, 1=core, 2=edema, 3=enhancing)
    flair_raw   : (D, H, W) float32 FLAIR volume (used for brain volume estimation)
    volumes_cm3 : dict from compute_volume() {"Whole Tumor (WT)": float, ...}
    features    : dict from compute_tumor_features() {volume_cm3, sphericity, ...}

    Returns
    -------
    dict with keys:
        tumor_present, volume_cm3, size_category, tumor_pct,
        hemisphere, ap, si, lobe, location_label,
        shape_description, risk_level, risk_color,
        formatted_summary, section_tumor_analysis
    """
    result = {}

    # ── Tumor presence ─────────────────────────────────────────────────
    tumor_voxels = int((mask > 0).sum()) if mask is not None else 0
    result["tumor_present"] = tumor_voxels > 0

    if not result["tumor_present"]:
        result.update({
            "volume_cm3": 0.0,
            "size_category": "None",
            "tumor_pct": 0.0,
            "hemisphere": "N/A",
            "ap": "N/A",
            "si": "N/A",
            "lobe": "N/A",
            "location_label": "No tumor detected",
            "shape_description": "N/A",
            "risk_level": "Minimal",
            "risk_color": "#2ecc71",
            "formatted_summary": (
                "No significant tumor region was identified in the segmented volume. "
                "Routine monitoring is recommended."
            ),
            "section_tumor_analysis": {},
        })
        return result

    # ── Volumetrics ────────────────────────────────────────────────────
    wt_vol = volumes_cm3.get("Whole Tumor (WT)", 0.0)
    tc_vol = volumes_cm3.get("Tumor Core (TC)", 0.0)
    et_vol = volumes_cm3.get("Enhancing Tumor (ET)", 0.0)
    result["volume_cm3"] = round(wt_vol, 2)

    # Size category (strict thresholds, no ML)
    if wt_vol < 15.0:
        result["size_category"] = "Small"
    elif wt_vol <= 50.0:
        result["size_category"] = "Moderate"
    else:
        result["size_category"] = "Large"

    # Brain-relative percentage
    brain_voxels = int((flair_raw > 0).sum()) if flair_raw is not None else 1
    tumor_pct = (tumor_voxels / max(brain_voxels, 1)) * 100
    result["tumor_pct"] = round(tumor_pct, 3)

    # ── Location (centroid-based) ──────────────────────────────────────
    D, H, W = mask.shape
    coords = np.argwhere(mask > 0)  # (N, 3) — z, y, x
    centroid = coords.mean(axis=0)
    cz, cy, cx = centroid

    result["hemisphere"] = "Right" if cx > W / 2 else "Left"
    result["ap"] = "Anterior" if cy > H / 2 else "Posterior"
    result["si"] = "Superior" if cz > D / 2 else "Inferior"

    # Lobe estimation
    z_frac = cz / D
    y_frac = cy / H
    if z_frac > 0.6:
        result["lobe"] = "Frontal"
    elif z_frac < 0.3:
        result["lobe"] = "Occipital"
    elif y_frac > 0.55:
        result["lobe"] = "Parietal"
    else:
        result["lobe"] = "Temporal"

    result["location_label"] = (
        f"{result['hemisphere']} {result['lobe']} "
        f"({result['ap']}-{result['si']})"
    )

    # ── Shape description ──────────────────────────────────────────────
    sphericity = features.get("sphericity", 0.5)
    if sphericity > 0.6:
        result["shape_description"] = "Compact"
    else:
        result["shape_description"] = "Irregular"

    # ── Risk level (ONLY from size, no ML) ─────────────────────────────
    if wt_vol < 15.0:
        result["risk_level"] = "Low"
        result["risk_color"] = "#2ecc71"
    elif wt_vol <= 50.0:
        result["risk_level"] = "Moderate"
        result["risk_color"] = "#e67e22"
    else:
        result["risk_level"] = "High"
        result["risk_color"] = "#e74c3c"

    # ── Formatted summary (professional, no jargon) ────────────────────
    size_adj = result["size_category"].lower()
    shape_adj = result["shape_description"].lower()
    loc = result["location_label"]
    hemi = result["hemisphere"].lower()

    lines = []
    lines.append(
        f"A tumor of {size_adj} size ({wt_vol:.1f} cm³) was identified "
        f"in the {hemi} {result['lobe'].lower()} region, "
        f"occupying approximately {tumor_pct:.2f}% of the brain volume."
    )

    if shape_adj == "irregular":
        lines.append(
            "The tumor boundary is irregular, suggesting infiltrative characteristics. "
        )
    else:
        lines.append(
            "The tumor presents compact morphology with well-defined boundaries. "
        )

    if et_vol > 0.5:
        enh_pct = (et_vol / max(wt_vol, 0.01)) * 100
        lines.append(
            f"Enhancing tumor component constitutes {enh_pct:.0f}% of total volume, "
            f"indicating active tissue."
        )

    if result["risk_level"] == "High":
        lines.append("Clinical correlation and prompt specialist review are strongly recommended.")
    elif result["risk_level"] == "Moderate":
        lines.append("Clinical correlation recommended. Follow-up imaging advised.")
    else:
        lines.append("Routine monitoring is suggested. No immediate intervention indicated.")

    result["formatted_summary"] = " ".join(lines)

    # ── Structured analysis section for PDF ────────────────────────────
    result["section_tumor_analysis"] = {
        "Size": f"{wt_vol:.2f} cm³ ({size_adj})",
        "Brain Occupancy": f"{tumor_pct:.2f}%",
        "Location": result["location_label"],
        "Shape": result["shape_description"],
        "Risk Level": result["risk_level"],
        "Core Volume": f"{tc_vol:.2f} cm³",
        "Enhancing Volume": f"{et_vol:.2f} cm³",
    }

    return result
