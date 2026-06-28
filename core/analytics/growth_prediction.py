"""
growth_prediction.py — Gompertz Tumor Growth Prediction
=========================================================
Estimates 3-month and 6-month tumor volumes using the Gompertz model.

  V(t) = V_max · exp(-b · exp(-c · t))

Where:
  V_max  — asymptotic maximum volume (estimated from current volume)
  b, c   — growth parameters
  t      — time in months
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG


def gompertz_volume(V0: float, t: float | np.ndarray,
                    V_max: float | None = None,
                    growth_rate: float = 0.15) -> np.ndarray:
    """
    Gompertz growth from current volume V0 at time t (months).

    Parameters:
        V0          Current tumor volume (mm³)
        t           Time in months
        V_max       Maximum volume (defaults to 4×V0)
        growth_rate Intrinsic growth rate (c parameter, per month)
    """
    t = np.asarray(t, dtype=np.float64)
    if V_max is None:
        V_max = max(V0 * 4.0, V0 + 5000)
    if V0 <= 0:
        return np.zeros_like(t)
    b = np.log(V_max / max(V0, 1.0))
    c = growth_rate
    V = V_max * np.exp(-b * np.exp(-c * t))
    return V


def predict_growth(current_volume: float,
                   months: list[float] | None = None) -> dict:
    """
    Predict tumor volumes at specified time points.

    Returns dict:
      current_mm3   —  current volume
      3_month_mm3   —  predicted at 3 months
      6_month_mm3   —  predicted at 6 months
      growth_pct_3m —  percent increase at 3 months
      growth_pct_6m —  percent increase at 6 months
    """
    if months is None:
        months = [3.0, 6.0]

    V0 = max(current_volume, 0.0)
    predictions = {}
    predictions["current_mm3"] = round(V0, 2)

    for m in months:
        V_pred = float(gompertz_volume(V0, m))
        key_vol = f"{int(m)}_month_mm3"
        key_pct = f"growth_pct_{int(m)}m"
        predictions[key_vol] = round(V_pred, 2)
        if V0 > 0:
            predictions[key_pct] = round(100 * (V_pred - V0) / V0, 1)
        else:
            predictions[key_pct] = 0.0

    return predictions


def plot_growth_curve(current_volume: float, patient_id: str,
                     out_path: str) -> str:
    """Generate a growth curve plot from 0 to 12 months."""
    t = np.linspace(0, 12, 200)
    V = gompertz_volume(current_volume, t)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=CFG.dark_bg)
    ax.set_facecolor("#0d1117")

    ax.plot(t, V, color="#00c9ff", lw=2.5, label="Predicted Volume")
    ax.fill_between(t, V, alpha=0.1, color="#00c9ff")

    # Mark current, 3-month, 6-month
    V3 = float(gompertz_volume(current_volume, 3.0))
    V6 = float(gompertz_volume(current_volume, 6.0))

    for tm, vm, color, label in [
        (0, current_volume, "#4CAF50", "Current"),
        (3, V3, "#FFC107", "3 months"),
        (6, V6, "#F44336", "6 months"),
    ]:
        ax.scatter([tm], [vm], color=color, s=80, zorder=5, edgecolors="white", lw=1.5)
        ax.annotate(f"{label}\n{vm:,.0f} mm³",
                    (tm, vm), textcoords="offset points", xytext=(10, 10),
                    color=color, fontsize=9, fontweight="bold",
                    bbox=dict(facecolor="#12182a", alpha=0.7, edgecolor="none",
                              boxstyle="round,pad=0.3"))

    ax.set_xlabel("Time (months)", color="white", fontsize=12)
    ax.set_ylabel("Tumor Volume (mm³)", color="white", fontsize=12)
    ax.set_title(f"Tumor Growth Prediction  |  {patient_id}",
                 color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#12182a", labelcolor="white", fontsize=10)
    for s in ax.spines.values():
        s.set_edgecolor("#334455")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=CFG.dark_bg,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return out_path
