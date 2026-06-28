"""
progression.py — Production Edition
=====================================
Gompertz tumor growth model with Monte Carlo uncertainty estimation.

Key improvements:
  • Gompertz model: V(t) = K·(V0/K)^exp(-β·t)
  • Monte Carlo uncertainty: samples β from Normal(β, σ_β) for 200 trials
  • Returns mean ± 1-σ confidence band for plotting
  • Interactive growth-rate parameter support (for Streamlit sliders)

Public API
----------
predict_with_explanation(volume_cm3, growth_rate_override, carrying_cap_factor)
    → dict with keys: past_months, past_vols, fut_months, fut_vols,
                      fut_vols_lo, fut_vols_hi,
                      vol_3m, vol_6m, vol_3m_lo, vol_3m_hi,
                      vol_6m_lo, vol_6m_hi,
                      growth_rate_pct_month, rate_label, confidence, narrative

predict_growth(volume_cm3, months)   [legacy tuple API]
    → (past_time, past_vols, future_time, future_vols)
"""

import numpy as np
import math


# ──────────────────────────────────────────────────────────────────────────────
# Gompertz core
# ──────────────────────────────────────────────────────────────────────────────

def _gompertz(t: np.ndarray, V0: float, K: float, beta: float) -> np.ndarray:
    """V(t) = K · (V0/K)^exp(-β·t)"""
    if V0 <= 0 or K <= 0 or beta <= 0:
        return np.full_like(t, V0, dtype=np.float64)
    ratio = V0 / K
    if ratio <= 0:
        ratio = 1e-8
    return K * (ratio ** np.exp(-beta * t))


def _infer_beta(V0: float, K: float, growth_rate_override: float | None) -> float:
    """
    Estimate the Gompertz growth-rate constant β from the doubling-time assumption.
    If growth_rate_override (monthly %) is supplied, use it directly.
    """
    if growth_rate_override is not None and growth_rate_override > 0:
        # Monthly % growth → β per month
        return float(growth_rate_override) / 100.0

    # Default: assume ~15–25 % monthly growth based on volume
    if V0 < 2.0:
        return 0.25   # small tumor — faster relative growth
    elif V0 < 10.0:
        return 0.18
    else:
        return 0.12   # large tumor — slower relative growth (Gomp. saturation)


# ──────────────────────────────────────────────────────────────────────────────
# Monte Carlo uncertainty
# ──────────────────────────────────────────────────────────────────────────────

def _mc_uncertainty(
    V0: float, K: float, beta: float,
    t_future: np.ndarray, n_trials: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample β ~ N(β, 0.15·β) for n_trials → mean ± std at each t.
    Returns (mean, low_1σ, high_1σ).
    """
    sigma_beta = 0.15 * beta
    trials = []
    rng = np.random.default_rng(seed=42)
    for _ in range(n_trials):
        b_s = max(rng.normal(beta, sigma_beta), 1e-4)
        trials.append(_gompertz(t_future, V0, K, b_s))
    trials = np.array(trials)          # (n_trials, T)
    mean   = trials.mean(axis=0)
    std    = trials.std(axis=0)
    return mean, mean - std, mean + std


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def predict_with_explanation(
    volume_cm3: float,
    growth_rate_override: float | None = None,   # monthly % (from slider)
    carrying_cap_factor: float = 4.0,            # K = factor × V0
) -> dict:
    """
    Gompertz growth projection with Monte Carlo uncertainty bounds.

    Parameters
    ----------
    volume_cm3           : current tumor volume in cm³
    growth_rate_override : if set, overrides the auto-estimated β (monthly %)
    carrying_cap_factor  : carrying capacity K = factor × V0

    Returns
    -------
    dict containing:
        past_months, past_vols         — synthetic history (3 mo)
        fut_months,  fut_vols          — projected mean (6 mo)
        fut_vols_lo, fut_vols_hi        — ±1σ confidence band
        vol_3m, vol_3m_lo, vol_3m_hi  — 3-month values
        vol_6m, vol_6m_lo, vol_6m_hi  — 6-month values
        growth_rate_pct_month          — implied monthly growth %
        rate_label                     — 'slow' | 'moderate' | 'fast'
        confidence                     — 'high' | 'moderate' | 'low'
        narrative                      — plain-English explanation
    """
    V0 = max(volume_cm3, 0.01)
    K  = V0 * carrying_cap_factor
    beta = _infer_beta(V0, K, growth_rate_override)

    # Past (synthetic history: assume 50% of current volume 3 months ago)
    t_past  = np.array([-3.0, -2.0, -1.0, 0.0])
    v_past_end = V0
    v_past_0   = max(V0 * 0.5, 0.01)
    past_vols  = np.linspace(v_past_0, v_past_end, len(t_past)).tolist()

    # Future projection
    t_future  = np.linspace(0, 6, 37)   # 0 → 6 months (every ~0.16 mo)
    mean, lo, hi = _mc_uncertainty(V0, K, beta, t_future)
    mean = np.clip(mean, 0, None)
    lo   = np.clip(lo,   0, None)
    hi   = np.clip(hi,   0, None)

    # Values at 3 and 6 months
    idx_3m = 18   # ≈ 3.0 months
    idx_6m = 36   # ≈ 6.0 months
    vol_3m,   vol_3m_lo,   vol_3m_hi   = mean[idx_3m], lo[idx_3m], hi[idx_3m]
    vol_6m,   vol_6m_lo,   vol_6m_hi   = mean[idx_6m], lo[idx_6m], hi[idx_6m]

    # Monthly growth rate (from 0→1 month)
    rate_pct = max((float(mean[6]) - V0) / (V0 + 1e-8) * 100, 0.0)

    # Labels
    if rate_pct < 5:
        rate_label = "slow"
        confidence = "high"
    elif rate_pct < 15:
        rate_label = "moderate"
        confidence = "moderate"
    else:
        rate_label = "fast"
        confidence = "low"

    # Narrative
    narrative = (
        f"T Current tumor volume is **{V0:.2f} cm³**. "
        f"Under the Gompertz growth model with β={beta:.3f}/month, "
        f"the projected volume at **3 months** is **{vol_3m:.2f} cm³** "
        f"(range: {vol_3m_lo:.2f}–{vol_3m_hi:.2f} cm³) and at "
        f"**6 months** is **{vol_6m:.2f} cm³** "
        f"(range: {vol_6m_lo:.2f}–{vol_6m_hi:.2f} cm³). "
        f"Monthly growth rate is {rate_pct:.1f}% — classified as **{rate_label}**. "
        f"Confidence: **{confidence}** (Monte Carlo σ-band shown as shaded region)."
    )

    return {
        "past_months":            t_past.tolist(),
        "past_vols":              past_vols,
        "fut_months":             t_future.tolist(),
        "fut_vols":               mean.tolist(),
        "fut_vols_lo":            lo.tolist(),
        "fut_vols_hi":            hi.tolist(),
        "vol_3m":                 float(vol_3m),
        "vol_3m_lo":              float(vol_3m_lo),
        "vol_3m_hi":              float(vol_3m_hi),
        "vol_6m":                 float(vol_6m),
        "vol_6m_lo":              float(vol_6m_lo),
        "vol_6m_hi":              float(vol_6m_hi),
        "growth_rate_pct_month":  round(rate_pct, 2),
        "rate_label":             rate_label,
        "confidence":             confidence,
        "narrative":              narrative,
        "beta":                   beta,
    }


def predict_growth(volume_cm3: float, months: int = 6):
    """Legacy tuple API — preserved for backwards compatibility."""
    gi = predict_with_explanation(volume_cm3)
    past_t  = gi["past_months"]
    past_v  = gi["past_vols"]
    fut_t   = gi["fut_months"]
    fut_v   = gi["fut_vols"]
    return past_t, past_v, fut_t, fut_v
