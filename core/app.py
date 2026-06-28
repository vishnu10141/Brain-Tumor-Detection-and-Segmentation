"""
app.py — Brain.AI Clinical Dashboard
=======================================
Professional Streamlit dashboard for brain tumor analysis.

Reads pre-generated results from final_results/ directory.
No live inference — all outputs are pre-computed for instant loading.

Run:
  streamlit run brain_tumor_ai/app.py
"""

from __future__ import annotations

import os
import sys
import json
import glob
import numpy as np
import streamlit as st

# ── Path setup ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "brain_tumor_ai" else SCRIPT_DIR
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, SCRIPT_DIR)

from brain_tumor_ai.configs.config import CFG


# ─────────────────────────────────────────────────────────────────────────────
# Page Config & Theme
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Brain.AI — Tumor Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background-color: #0a0e18;
        color: #e0e0e0;
        font-family: 'Inter', sans-serif;
    }

    /* Glassmorphism card */
    .glass-card {
        background: rgba(18, 24, 42, 0.80);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.08);
        padding: 1.2rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(0, 201, 255, 0.25);
        box-shadow: 0 4px 24px rgba(0, 201, 255, 0.08);
    }

    /* Metric cards */
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00c9ff;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.82rem;
        color: #8899aa;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #556677;
        margin-top: 0.2rem;
    }

    /* Section headers */
    .section-header {
        color: #e8ecf1;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid rgba(0, 201, 255, 0.2);
    }

    /* Score badge */
    .dice-good { color: #4CAF50; font-weight: 700; }
    .dice-ok { color: #FFC107; font-weight: 700; }
    .dice-bad { color: #F44336; font-weight: 700; }

    /* Sidebar tweaks */
    .stSelectbox > div > div { background-color: #12182a; }
    section[data-testid="stSidebar"] { background-color: #0d1220; }
    .stSlider > div { color: white; }

    /* Description box */
    .desc-box {
        background: linear-gradient(135deg, rgba(0,201,255,0.08), rgba(18,24,42,0.9));
        border-left: 3px solid #00c9ff;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        color: #c8d0e0;
        font-size: 0.95rem;
        line-height: 1.6;
        margin: 0.8rem 0;
    }

    /* Progress bar colors */
    .stProgress > div > div > div > div {
        background-color: #00c9ff;
    }

    h1, h2, h3, h4 { color: #e8ecf1 !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(18, 24, 42, 0.6);
        border-radius: 8px;
        color: #8899aa;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 201, 255, 0.15) !important;
        color: #00c9ff !important;
    }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_results_dir() -> str:
    """Find the final_results directory."""
    candidates = [
        os.path.join(PROJECT_ROOT, "final_results"),
        os.path.join(os.path.dirname(PROJECT_ROOT), "final_results"),
        os.path.join(SCRIPT_DIR, "final_results"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


@st.cache_data
def discover_patients(results_dir: str) -> list[str]:
    """List available patient folders."""
    if not os.path.isdir(results_dir):
        return []
    dirs = sorted([
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
        and d.startswith("patient_")
    ])
    return dirs


@st.cache_data
def load_metrics(patient_dir: str) -> dict:
    """Load tumor_metrics.json for a patient."""
    path = os.path.join(patient_dir, "tumor_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_summary(results_dir: str) -> dict:
    """Load summary.json."""
    path = os.path.join(results_dir, "summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def dice_class(val: float) -> str:
    """CSS class for Dice score coloring."""
    if val >= 0.75:
        return "dice-good"
    elif val >= 0.5:
        return "dice-ok"
    return "dice-bad"


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

results_dir = find_results_dir()
patients = discover_patients(results_dir)

st.sidebar.markdown(
    "<div style='text-align:center; padding: 1rem 0'>"
    "<span style='font-size:2.5rem'>🧠</span><br>"
    "<span style='font-size:1.4rem; font-weight:700; color:#00c9ff'>Brain.AI</span><br>"
    "<span style='font-size:0.8rem; color:#556677'>Clinical Tumor Analysis</span>"
    "</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

if not patients:
    st.sidebar.warning("No results found. Run `generate_results.py` first.")
    selected_patient = None
else:
    selected_patient = st.sidebar.selectbox(
        "🔬 Select Patient",
        patients,
        format_func=lambda x: f"Patient {x.split('_')[1]}"
    )

st.sidebar.markdown("---")

# Dashboard options
show_3d = st.sidebar.checkbox("Show 3D Viewer", value=True)
show_explain = st.sidebar.checkbox("Show Explainability", value=True)
show_growth = st.sidebar.checkbox("Show Growth Prediction", value=True)

st.sidebar.markdown("---")

# Summary stats
summary = load_summary(results_dir)
if summary:
    st.sidebar.markdown(
        f"<div class='glass-card'>"
        f"<div class='metric-label'>DATASET SUMMARY</div>"
        f"<div style='margin-top:0.5rem; font-size:0.85rem'>"
        f"Patients: <b>{summary.get('total_patients_processed', 0)}</b><br>"
        f"Avg Volume: <b>{summary.get('avg_tumor_vol_mm3', 0):,.0f}</b> mm³<br>"
        f"Avg WT Dice: <b>{summary.get('avg_WT_dice', 0):.4f}</b>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

st.sidebar.markdown(
    "<div style='text-align:center; color:#334455; font-size:0.75rem; padding:1rem 0'>"
    "Residual Attention U-Net v3.2<br>"
    "BraTS 2020 · 4 Classes · 128³"
    "</div>",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────────────

if selected_patient is None:
    # Landing page
    st.markdown(
        "<div style='text-align:center; padding:6rem 0 2rem 0'>"
        "<h1 style='color:#00c9ff; font-size:3rem; font-weight:700'>🧠 Brain.AI</h1>"
        "<p style='color:#8899aa; font-size:1.2rem; max-width:600px; margin:0 auto'>"
        "Clinical-Grade Brain Tumor Segmentation & Analysis<br>"
        "Powered by Residual Attention U-Net v3.2"
        "</p>"
        "<div style='margin-top:2rem; padding:1rem; background:rgba(18,24,42,0.6); "
        "border-radius:12px; max-width:500px; margin-left:auto; margin-right:auto'>"
        "<p style='color:#556677; font-size:0.9rem'>"
        "Run the pipeline first:<br>"
        "<code style='color:#00c9ff'>python brain_tumor_ai/generate_results.py</code><br><br>"
        "Then launch the dashboard:<br>"
        "<code style='color:#00c9ff'>streamlit run brain_tumor_ai/app.py</code>"
        "</p></div></div>",
        unsafe_allow_html=True,
    )
    st.stop()


# ── Load patient data ──
patient_dir = os.path.join(results_dir, selected_patient)
metrics = load_metrics(patient_dir)
patient_id = metrics.get("patient_id", selected_patient)
patient_num = selected_patient.split("_")[1]

# ── Header ──
st.markdown(
    f"<div style='display:flex; align-items:center; gap:1rem; margin-bottom:1rem'>"
    f"<span style='font-size:2rem'>🧠</span>"
    f"<div>"
    f"<span style='font-size:1.5rem; font-weight:700; color:#e8ecf1'>"
    f"Patient {patient_num}</span>"
    f"<span style='color:#556677; margin-left:1rem; font-size:0.9rem'>"
    f"{patient_id}</span>"
    f"</div></div>",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TUMOR METRICS PANEL
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div class='section-header'>📏 Tumor Metrics</div>",
            unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

total_mm3 = metrics.get("total_vol_mm3", 0)
total_cm3 = metrics.get("total_vol_cm3", total_mm3 / 1000)

items = [
    (col1, "Total Volume", f"{total_cm3:.2f} cm³",
     f"{total_mm3:,.0f} mm³", "#00c9ff"),
    (col2, "Edema", f"{metrics.get('edema_vol_cm3', 0):.2f} cm³",
     f"{metrics.get('edema_pct', 0):.0f}% of total", "#2196F3"),
    (col3, "Tumor Core", f"{metrics.get('core_vol_cm3', 0):.2f} cm³",
     f"{metrics.get('core_pct', 0):.0f}% of total", "#F44336"),
    (col4, "Enhancing", f"{metrics.get('enhancing_vol_cm3', 0):.2f} cm³",
     f"{metrics.get('enhancing_pct', 0):.0f}% of total", "#FFC107"),
]

for col, label, value, sub, color in items:
    col.markdown(
        f"<div class='glass-card' style='text-align:center'>"
        f"<div class='metric-label'>{label}</div>"
        f"<div class='metric-value' style='color:{color}'>{value}</div>"
        f"<div class='metric-sub'>{sub}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

# Spatial info
col_a, col_b, col_c = st.columns(3)
col_a.markdown(
    f"<div class='glass-card'>"
    f"<div class='metric-label'>Max Diameter</div>"
    f"<div style='font-size:1.2rem; font-weight:600; color:#e8ecf1'>"
    f"{metrics.get('max_diameter_mm', 0):.1f} mm</div>"
    f"</div>", unsafe_allow_html=True,
)
cx = metrics.get("centroid_x", 0)
cy = metrics.get("centroid_y", 0)
cz = metrics.get("centroid_z", 0)
col_b.markdown(
    f"<div class='glass-card'>"
    f"<div class='metric-label'>Centroid (X, Y, Z)</div>"
    f"<div style='font-size:1.2rem; font-weight:600; color:#e8ecf1'>"
    f"({cx:.1f}, {cy:.1f}, {cz:.1f})</div>"
    f"</div>", unsafe_allow_html=True,
)
bbox_w = metrics.get("xmax", 0) - metrics.get("xmin", 0)
bbox_h = metrics.get("ymax", 0) - metrics.get("ymin", 0)
bbox_d = metrics.get("zmax", 0) - metrics.get("zmin", 0)
col_c.markdown(
    f"<div class='glass-card'>"
    f"<div class='metric-label'>Bounding Box (W×H×D)</div>"
    f"<div style='font-size:1.2rem; font-weight:600; color:#e8ecf1'>"
    f"{bbox_w}×{bbox_h}×{bbox_d} voxels</div>"
    f"</div>", unsafe_allow_html=True,
)

# Dice scores
dice_keys = [k for k in metrics if "dice" in k.lower()]
if dice_keys:
    st.markdown("<div class='section-header'>📊 Segmentation Scores</div>",
                unsafe_allow_html=True)
    score_cols = st.columns(3)
    for i, region in enumerate(["WT", "TC", "ET"]):
        d = metrics.get(f"{region}_dice", 0)
        iou = metrics.get(f"{region}_iou", 0)
        p = metrics.get(f"{region}_precision", 0)
        r = metrics.get(f"{region}_recall", 0)
        hd95 = metrics.get(f"{region}_hausdorff95", None)
        cls = dice_class(d)
        region_names = {"WT": "Whole Tumor", "TC": "Tumor Core", "ET": "Enhancing"}
        hd_str = f" · HD95: {hd95:.1f}mm" if hd95 is not None else ""
        score_cols[i].markdown(
            f"<div class='glass-card'>"
            f"<div class='metric-label'>{region_names.get(region, region)}</div>"
            f"<div class='{cls}' style='font-size:1.5rem'>Dice: {d:.4f}</div>"
            f"<div style='font-size:0.85rem; color:#8899aa; margin-top:0.3rem'>"
            f"IoU: {iou:.4f} · Prec: {p:.4f} · Rec: {r:.4f}{hd_str}"
            f"</div></div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 2. TUMOR DESCRIPTION
# ─────────────────────────────────────────────────────────────────────────────

desc = metrics.get("tumor_description", "")
if desc:
    st.markdown("<div class='section-header'>📝 Clinical Description</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div class='desc-box'>{desc}</div>",
                unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUALIZATION TABS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div class='section-header'>🖼️ Visualizations</div>",
            unsafe_allow_html=True)

tab_names = ["Segmentation Overlay", "MRI Comparison", "3D Brain + Tumor", "Tumor Report"]
if show_explain:
    tab_names.append("Explainability")
if show_growth:
    tab_names.append("Growth Prediction")

tabs = st.tabs(tab_names)

# ── Tab 1: Segmentation Overlay ──
with tabs[0]:
    overlay_path = os.path.join(patient_dir, "overlay_slices.png")
    if os.path.exists(overlay_path):
        st.image(overlay_path, use_container_width=True,
                 caption="AI Segmentation Overlay on FLAIR MRI")
    else:
        st.info("overlay_slices.png not found.")

# ── Tab 2: MRI Comparison Panel ──
with tabs[1]:
    comp_path = os.path.join(patient_dir, "comparison_panel.png")
    if os.path.exists(comp_path):
        st.image(comp_path, use_container_width=True,
                 caption="Multi-Modality MRI + GT vs AI Prediction")
    else:
        st.info("comparison_panel.png not found.")

# ── Tab 3: 3D Tumor Viewer ──
with tabs[2]:
    if show_3d:
        html_path = os.path.join(patient_dir, "3d_brain_tumor.html")
        if not os.path.exists(html_path):
            html_path = os.path.join(patient_dir, "3d_tumor.html")
        if os.path.exists(html_path):
            with open(html_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            st.components.v1.html(html_content, height=750, scrolling=False)
        else:
            st.info("3D visualization not found.")
    else:
        st.info("3D viewer disabled. Enable in sidebar.")

# ── Tab 4: Tumor Report ──
with tabs[3]:
    report_path = os.path.join(patient_dir, "tumor_report.txt")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            report_text = f.read()
        st.code(report_text, language=None)
    else:
        st.info("tumor_report.txt not found.")

# ── Tab 4: Explainability ──
if show_explain:
    tab_idx = 4
    with tabs[tab_idx]:
        gcam_path = os.path.join(patient_dir, "gradcam_heatmap.png")
        if os.path.exists(gcam_path):
            st.image(gcam_path, use_container_width=True,
                     caption="Grad-CAM++ Attention Heatmap — Enhancing Tumor")
        else:
            st.info("gradcam_heatmap.png not found.")

# ── Tab 5: Growth Prediction ──
if show_growth:
    tab_idx = 5 if show_explain else 4
    with tabs[tab_idx]:
        growth_path = os.path.join(patient_dir, "growth_prediction.png")
        growth_pred = metrics.get("growth_prediction", {})

        if growth_pred:
            gcols = st.columns(3)
            gcols[0].markdown(
                f"<div class='glass-card' style='text-align:center'>"
                f"<div class='metric-label'>Current</div>"
                f"<div class='metric-value' style='color:#4CAF50'>"
                f"{growth_pred.get('current_mm3', 0):,.0f}</div>"
                f"<div class='metric-sub'>mm³</div></div>",
                unsafe_allow_html=True,
            )
            v3 = growth_pred.get("3_month_mm3", 0)
            pct3 = growth_pred.get("growth_pct_3m", 0)
            gcols[1].markdown(
                f"<div class='glass-card' style='text-align:center'>"
                f"<div class='metric-label'>3 Months</div>"
                f"<div class='metric-value' style='color:#FFC107'>"
                f"{v3:,.0f}</div>"
                f"<div class='metric-sub'>mm³ (+{pct3:.1f}%)</div></div>",
                unsafe_allow_html=True,
            )
            v6 = growth_pred.get("6_month_mm3", 0)
            pct6 = growth_pred.get("growth_pct_6m", 0)
            gcols[2].markdown(
                f"<div class='glass-card' style='text-align:center'>"
                f"<div class='metric-label'>6 Months</div>"
                f"<div class='metric-value' style='color:#F44336'>"
                f"{v6:,.0f}</div>"
                f"<div class='metric-sub'>mm³ (+{pct6:.1f}%)</div></div>",
                unsafe_allow_html=True,
            )

        if os.path.exists(growth_path):
            st.image(growth_path, use_container_width=True,
                     caption="Gompertz Tumor Growth Model Projection")
        else:
            st.info("growth_prediction.png not found.")

        # Growth direction info
        gdir = metrics.get("growth_direction", {})
        if gdir and gdir.get("tumor_voxels", 0) > 0:
            st.markdown(
                f"<div class='glass-card'>"
                f"<div class='metric-label'>Growth Direction Analysis</div>"
                f"<div style='margin-top:0.5rem; font-size:0.9rem; color:#c8d0e0'>"
                f"<b>Growth Vector:</b> ({gdir['growth_vector'][0]:.3f}, "
                f"{gdir['growth_vector'][1]:.3f}, {gdir['growth_vector'][2]:.3f})<br>"
                f"<b>Elongation Ratio:</b> {gdir['elongation_ratio']:.2f}x<br>"
                f"<b>Centroid (mm):</b> ({gdir['centroid'][0]:.1f}, "
                f"{gdir['centroid'][1]:.1f}, {gdir['centroid'][2]:.1f})"
                f"</div></div>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#334455; font-size:0.8rem; padding:1rem 0'>"
    "🧠 <b>Brain.AI</b> v3.2 · Residual Attention U-Net · BraTS 2020<br>"
    "Clinical Visualization & Analysis Dashboard"
    "</div>",
    unsafe_allow_html=True,
)
