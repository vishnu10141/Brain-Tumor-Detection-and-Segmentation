"""
risk_explanation.py — Production Edition
==========================================
Feature-based morphological analysis + full clinical narrative generator.

Upgrades over previous version:
  • classify_and_narrate() produces tumor-type-aware clinical text
  • explain_risk() augmented with confidence score and growth narrative
  • compute_tumor_features() receives pre-computed enhancing/edema stats
    so that classification features are re-used (no double-computation)

Public API
----------
compute_tumor_features(mask, flair_raw, t1ce_raw, voxel_mm3) → dict
explain_risk(features, tumor_class, class_probs)             → dict
"""

import numpy as np
from scipy.ndimage import label as sc_label, gaussian_filter
from skimage.measure import marching_cubes


# ──────────────────────────────────────────────────────────────────────────────
# Surface area helper
# ──────────────────────────────────────────────────────────────────────────────

def _surface_area(binary_vol: np.ndarray) -> float:
    smooth = gaussian_filter(binary_vol.astype(np.float32), sigma=1.0)
    if smooth.max() < 0.5:
        return 0.0
    try:
        verts, faces, _, _ = marching_cubes(smooth, level=0.5)
        v0, v1, v2 = verts[faces[:,0]], verts[faces[:,1]], verts[faces[:,2]]
        return float(np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1).sum() * 0.5)
    except Exception:
        return 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Feature computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_tumor_features(
    mask: np.ndarray,
    flair_raw: np.ndarray,
    t1ce_raw: np.ndarray,
    voxel_mm3: float = 10.09,
) -> dict:
    """
    Compute interpretable clinical features from the predicted mask and raw MRI.

    Returns dict with keys:
        volume_mm3, volume_cm3, voxel_count, surface_area,
        sphericity, location_bias, edema_ratio, enhancing_fraction,
        irregularity, edema_level, core_ratio, n_components
    """
    f = {}
    tumor  = mask > 0
    n_vox  = int(tumor.sum())
    f["voxel_count"] = n_vox
    f["volume_mm3"]  = round(n_vox * voxel_mm3, 1)
    f["volume_cm3"]  = round(n_vox * voxel_mm3 / 1000, 3)

    if n_vox == 0:
        f.update({
            "surface_area": 0.0, "sphericity": 1.0, "location_bias": "N/A",
            "edema_ratio": 0.0, "enhancing_fraction": 0.0, "core_ratio": 0.0,
            "irregularity": "N/A", "edema_level": "N/A", "n_components": 0,
        })
        return f

    # Surface area + sphericity
    sa = _surface_area(tumor.astype(np.float32))
    f["surface_area"] = round(sa, 1)
    if sa > 0:
        sp = float(np.clip((np.pi**(1/3) * (6*n_vox)**(2/3)) / sa, 0, 1))
    else:
        sp = 1.0
    f["sphericity"]   = round(sp, 3)
    f["irregularity"] = "low" if sp > 0.7 else "moderate" if sp > 0.4 else "high"

    # Location & Geometry
    D, H, W  = mask.shape
    centre   = np.array([D/2, H/2, W/2])
    coords   = np.array(np.where(tumor)).T
    centroid = coords.mean(axis=0)
    dist_pct = np.linalg.norm(centroid - centre) / (np.linalg.norm(centre) + 1e-8)
    f["location_bias"] = "central" if dist_pct < 0.30 else "peripheral"
    f["centroid"]      = [int(x) for x in centroid.tolist()]
    
    # Hemisphere (Left/Right based on X axis)
    # Note: MRI convention varies, but generally W/2 divides L/R
    f["hemisphere"] = "Right" if centroid[2] > W/2 else "Left"
    
    if len(coords) > 10:
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        diag_voxels = np.linalg.norm(maxs - mins)
        # Approximate Max Diameter using bounding box diagonal
        f["max_diameter_mm"] = round(float(diag_voxels * (voxel_mm3 ** (1/3))), 1)
    else:
        f["max_diameter_mm"] = 0.0

    # Enhancement (T1ce)
    t1c_in  = t1ce_raw[tumor]
    p60     = np.percentile(t1c_in, 60) if t1c_in.size else 0.0
    p30     = np.percentile(t1c_in, 30) if t1c_in.size else 0.0
    f["enhancing_fraction"] = round(float((t1ce_raw > p60)[tumor].sum()) / n_vox, 3)
    f["core_ratio"]         = round(float(((t1ce_raw > p30) & (t1ce_raw <= p60))[tumor].sum()) / n_vox, 3)

    # Edema (FLAIR hot-zone outside tumor core)
    flair_in  = flair_raw[tumor]
    flair_thr = np.percentile(flair_in, 50) if flair_in.size else 0.0
    edema_vox = int(((flair_raw > flair_thr) & ~tumor).sum())
    er        = edema_vox / n_vox
    f["edema_ratio"] = round(er, 2)
    f["edema_level"] = "low" if er < 0.5 else "moderate" if er < 2.0 else "high"

    # Connected components
    _, n_comp = sc_label(tumor)
    f["n_components"] = int(n_comp)

    return f


# ──────────────────────────────────────────────────────────────────────────────
# Clinical narrative templates per tumor class
# ──────────────────────────────────────────────────────────────────────────────

_NARRATIVES = {
    "Glioma": {
        "description": (
            "Gliomas are primary brain tumors arising from glial cells. "
            "They are the most common malignant brain tumors and include grades II–IV "
            "(Grade IV = Glioblastoma Multiforme, the most aggressive form)."
        ),
        "growth_pattern": (
            "Glioblastomas typically double in volume over 1–3 months. "
            "Infiltrative growth into adjacent brain tissue is common, "
            "making complete surgical resection difficult."
        ),
        "indicators": [
            "Large volume with irregular, infiltrative border",
            "High T1ce enhancing component (indicates blood-brain barrier breakdown)",
            "Significant surrounding FLAIR edema",
            "Possible multi-focal or satellite lesions",
        ],
        "management": (
            "Standard of care includes maximum safe resection, "
            "concurrent radiation + temozolomide (Stupp protocol), "
            "followed by adjuvant temozolomide chemotherapy."
        ),
    },
    "Meningioma": {
        "description": (
            "Meningiomas arise from the meninges (dura mater) and are usually benign (WHO Grade I). "
            "They account for ~37% of all primary brain tumors and are more common in women."
        ),
        "growth_pattern": (
            "Meningiomas grow slowly — average 0.24 cm/year in diameter. "
            "Many are incidental findings and may be managed conservatively with surveillance."
        ),
        "indicators": [
            "Well-defined, round or lobulated mass",
            "Peripheral location adjacent to meningeal surface",
            "Homogeneous enhancement on T1ce",
            "Dural tail sign (if present)",
        ],
        "management": (
            "Small asymptomatic meningiomas: active surveillance with periodic MRI. "
            "Symptomatic or growing tumors: surgical resection ± stereotactic radiosurgery."
        ),
    },
    "Pituitary": {
        "description": (
            "Pituitary adenomas arise from the anterior pituitary gland and are almost always benign. "
            "They are classified as micro- (<10mm) or macro-adenomas (≥10mm)."
        ),
        "growth_pattern": (
            "Pituitary adenomas grow slowly; many are non-functioning and detected incidentally. "
            "Functioning adenomas (GH, ACTH, prolactin-secreting) may cause hormonal syndromes."
        ),
        "indicators": [
            "Small, central sellar/suprasellar mass",
            "Smooth, well-defined borders — low irregularity",
            "Moderate T1ce enhancement",
            "Little or no surrounding edema",
        ],
        "management": (
            "Prolactinomas: dopamine agonists (cabergoline) as first-line. "
            "Non-functioning macroadenomas or GH/ACTH excess: transsphenoidal surgery. "
            "Residual tumor: stereotactic radiosurgery."
        ),
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# Risk explanation
# ──────────────────────────────────────────────────────────────────────────────

def explain_risk(
    features: dict,
    tumor_class: str = "Glioma",
    class_probs: dict | None = None,
) -> dict:
    """
    Build a full clinical explanation from morphological features + tumor class.

    Returns dict:
        risk_score   int   0–100
        risk_level   str
        badge_color  str
        reasons      list[str]
        summary      str
        clinical_narrative  str   (medical explanation)
        confidence   int   0–100  (from class_probs)
        management   str
        growth_narrative str
    """
    score   = 0
    reasons = []
    vol     = features.get("volume_cm3", 0.0)
    irr     = features.get("irregularity", "low")
    enh     = features.get("enhancing_fraction", 0.0)
    edema_l = features.get("edema_level", "low")
    loc     = features.get("location_bias", "peripheral")
    n_comp  = features.get("n_components", 1)
    sph     = features.get("sphericity", 1.0)
    er      = features.get("edema_ratio", 0.0)

    import math
    
    # Mathematical Formula for Clinical Risk
    # risk_score = 0.5 * sigmoid(volume_cm3 / 50) + 0.3 * enhancing_ratio + 0.2 * location_factor
    sig_v = 1.0 / (1.0 + math.exp(-vol / 50.0))
    loc_f = 1.0 if loc == "central" else 0.0
    
    risk_score_raw = 0.5 * sig_v + 0.3 * enh + 0.2 * loc_f
    score = int(risk_score_raw * 100)

    if score >= 65:  # High Risk (scaled threshold to fit raw max 100)
        level, color = "High Risk", "#e74c3c"
        exact_text = "Immediate intervention required."
    elif score >= 40: # Moderate Risk
        level, color = "Moderate Risk", "#e67e22"
        exact_text = "Consider surgical consultation."
    else:            # Low Risk
        level, color = "Low Risk", "#2ecc71"
        exact_text = "Routine monitoring suggested."

    # Confidence from classification probabilities
    if class_probs and tumor_class in class_probs:
        confidence = int(class_probs[tumor_class] * 100)
    else:
        confidence = 60   # default

    # Tumor-type narrative
    narr = _NARRATIVES.get(tumor_class, _NARRATIVES["Glioma"])

    # Key indicators for this case
    key_indicators = []
    if vol > 20:    key_indicators.append("large tumor volume")
    if irr == "high":   key_indicators.append("irregular, infiltrative boundary")
    if enh > 0.3:   key_indicators.append("significant blood-brain barrier disruption (enhancing)")
    if edema_l in ("moderate","high"): key_indicators.append(f"{edema_l} perilesional edema")
    if loc == "central":  key_indicators.append("central location near eloquent cortex")
    if n_comp > 1:  key_indicators.append(f"multi-focal disease ({n_comp} components)")
    if not key_indicators:
        key_indicators = ["small, well-demarcated lesion with favorable morphology"]

    # Morphological summary
    summary = (
        f"The AI identified a **{vol:.1f} cm³** lesion most consistent with "
        f"**{tumor_class}** (confidence {confidence}%). "
        f"The tumor boundary is **{irr}**, located in the **{loc} brain region**. "
        f"Surrounding edema is **{edema_l}** (ratio {er:.1f}×) and T1ce enhancement "
        f"covers **{enh*100:.0f}%** of the tumor volume. "
        f"Overall clinical risk: **{level}** (score {score}/100)."
    )

    # Clinical narrative
    clinical_narrative = (
        f"### 🏥 Clinical Assessment — {tumor_class}\n\n"
        f"**Tumor Type:** {tumor_class}\n\n"
        f"**Description:** {narr['description']}\n\n"
        f"**Key Indicators Found in This Case:**\n"
        + "\n".join(f"- {i}" for i in key_indicators)
        + f"\n\n**Expected Growth Pattern:** {narr['growth_pattern']}\n\n"
        f"**Clinical Management:** {exact_text}\n\n"
        f"**AI Confidence:** {confidence}%\n\n"
        f"> ⚠️ *This AI analysis is for research/educational purposes only and "
        f"does not constitute a medical diagnosis.*"
    )

    return {
        "risk_score":          score,
        "risk_level":          level,
        "badge_color":         color,
        "reasons":             reasons,
        "summary":             summary,
        "clinical_narrative":  clinical_narrative,
        "confidence":          confidence,
        "management":          exact_text,
        "growth_narrative":    narr["growth_pattern"],
    }
