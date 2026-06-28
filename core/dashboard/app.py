"""
app.py — Clinical-Style Streamlit Dashboard
=============================================
Professional dark-themed brain tumor analysis interface.

Run:
  streamlit run brain_tumor_ai/dashboard/app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch

from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.inference.predict import load_model, load_patient, run_inference
from brain_tumor_ai.analytics.tumor_metrics import compute_all_metrics
from brain_tumor_ai.analytics.growth_prediction import predict_growth, plot_growth_curve
from brain_tumor_ai.visualization.overlays import (
    generate_overlay, generate_comparison, best_axial_slice,
    prep_mri, prep_mask, overlay_on_ax, style_ax, add_legend
)
from brain_tumor_ai.visualization.render_3d import render_tumor_surface
from brain_tumor_ai.visualization.slice_viewer import generate_triplane_view


# ─────────────────────────────────────────────────────────────────────────────
# Page config & CSS
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Brain Tumor AI v3.2", page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")

DARK_CSS = """
<style>
    .stApp { background-color: #0a0e18; color: #e0e0e0; }
    .glass-card {
        background: rgba(18, 24, 42, 0.80);
        backdrop-filter: blur(8px);
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.08);
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #00c9ff; }
    .metric-label { font-size: 0.85rem; color: #8899aa; }
    h1, h2, h3 { color: #e8ecf1 !important; }
    .stSelectbox > div > div { background-color: #12182a; }
    .stSlider > div { color: white; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model caching
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def cached_load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    return model, device


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("# 🧠 Brain Tumor AI v3.2")
st.sidebar.markdown("---")

patient_path = st.sidebar.text_input(
    "Patient folder path",
    placeholder="e.g. .../MICCAI_BraTS2020_TrainingData/BraTS20_Training_001"
)

use_tta = st.sidebar.checkbox("Test-Time Augmentation", value=False)

st.sidebar.markdown("---")
analyze_btn = st.sidebar.button("🔬 Analyze Scan", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<div style='text-align:center; color:#556677; font-size:0.8rem'>"
    "Residual Attention U-Net v3.2<br>"
    "BraTS 2020 · 4 Classes · 128³ patches"
    "</div>",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────────────────────────────────────

def render_metrics_card(metrics: dict):
    cols = st.columns(4)
    items = [
        ("Total Volume", f"{metrics.get('total_vol_mm3', 0):,.0f} mm³", "#e8ecf1"),
        ("Edema Boundary", f"{metrics.get('edema_vol_mm3', 0):,.0f} mm³", "#2196F3"),
        ("Core Boundary", f"{metrics.get('core_vol_mm3', 0):,.0f} mm³", "#F44336"),
        ("Enhancing Boundary", f"{metrics.get('enhancing_vol_mm3', 0):,.0f} mm³", "#FFC107"),
    ]
    for col, (label, value, color) in zip(cols, items):
        col.markdown(
            f"<div class='glass-card' style='text-align:center'>"
            f"<div class='metric-label'>{label}</div>"
            f"<div class='metric-value' style='color:{color}; font-size:1.4rem;'>{value}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

def render_scores_card(metrics: dict):
    score_keys = [k for k in metrics if "dice" in k or "iou" in k]
    if not score_keys:
        return
    st.markdown("### 📊 Clinical Accuracy vs Ground Truth")
    cols = st.columns(3)
    for i, region in enumerate(["WT", "TC", "ET"]):
        d = metrics.get(f"{region}_dice", 0)
        h = metrics.get(f"{region}_hausdorff95", 0)
        cols[i].markdown(
            f"<div class='glass-card'>"
            f"<b style='color:#00c9ff'>{region} (Whole/Core/Enhancing)</b><br>"
            f"Dice: <b style='color:white'>{d:.4f}</b><br>"
            f"Hausdorff95: <b style='color:white'>{h:.2f} mm</b><br>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline execution
# ─────────────────────────────────────────────────────────────────────────────

if analyze_btn and patient_path:
    if not os.path.isdir(patient_path):
        st.error(f"Directory not found: {patient_path}")
    else:
        model, device = cached_load_model()
        pid = os.path.basename(patient_path)

        with st.spinner("Loading Multi-Modal MRI..."):
            pdata = load_patient(patient_path)

        with st.spinner("Executing 3D Neural Segmentation..."):
            mask, probs = run_inference(pdata["tensor"], model, device,
                                        use_tta=use_tta)
            metrics = compute_all_metrics(pid, mask, pdata.get("seg_gt"))

        st.markdown(f"## 🩺 Clinical Report: {pid}")

        # Tabbed interface for clinical analysis workflow
        tab1, tab2, tab3, tab4 = st.tabs(["Multi-Planar MRI Viewer", "3D Interactive Mesh", "Tumor Spatial Metrics", "Explainability (XAI)"])

        # ── TAB 1: 2D Multi-Planar Viewer ──
        with tab1:
            st.markdown("### 🩻 High-Resolution AI Overlays")
            
            c1, c2 = st.columns([1, 3])
            modality_select = c1.selectbox("Select Display Modality", ["FLAIR", "T1", "T1CE", "T2"])
            
            if modality_select == "FLAIR":
                active_mod = pdata["flair_raw"]
            elif modality_select == "T1":
                active_mod = pdata["t1_raw"]
            elif modality_select == "T1CE":
                active_mod = pdata["t1ce_raw"]
            elif modality_select == "T2":
                active_mod = pdata["t2_raw"]
            else:
                active_mod = pdata["flair_raw"]

            # Dynamic tri-plane viewer
            with tempfile.TemporaryDirectory() as td:
                tp_path = generate_triplane_view(active_mod, mask, pid, os.path.join(td, "triplane.png"))
                st.image(tp_path, use_container_width=True)

            if pdata.get("seg_gt") is not None:
                st.markdown("### ⚖️ AI vs Clinical Ground Truth (Axial Cross-Section)")
                with tempfile.TemporaryDirectory() as td:
                    # Renders using the new STRICT EDGE clinical colors
                    cmp_path = generate_comparison(pdata, mask, os.path.join(td, "comparison.png"))
                    if cmp_path:
                        st.image(cmp_path, use_container_width=True)

        # ── TAB 2: 3D Render ──
        with tab2:
            st.markdown("### 🧊 Interactive 3D Topological Reconstruction")
            with st.spinner("Reconstructing Marching Cubes and Lighting..."):
                from brain_tumor_ai.visualization.render_3d_interactive import render_interactive_3d
                
                # Use raw FLAIR volume for the transparent outer brain surface context
                fig3d = render_interactive_3d(mask, pid, out_path="", 
                                            voxel_spacing=getattr(CFG, "voxel_spacing", (1.0, 1.0, 1.0)),
                                            brain_vol=pdata["flair_raw"], 
                                            show_bbox=True, return_figure=True)
                if fig3d is not None:
                    # Pass the plotly fig directly
                    st.plotly_chart(fig3d, use_container_width=True)
                else:
                    st.info("3D rendering dependencies missing or tumor region insufficient.")

        # ── TAB 3: Metrics ──
        with tab3:
            st.markdown("### 📏 Volumetric Profiling")
            render_metrics_card(metrics)

            c_dim1, c_dim2 = st.columns(2)
            c_dim1.markdown(
                f"<div class='glass-card'>"
                f"<b>Max Spatial Diameter:</b> <span style='color:#00c9ff'>{metrics.get('max_diameter_mm', 0):.1f} mm</span><br><br>"
                f"<b>Centroid Coordinate (X, Y, Z):</b> <span style='color:#00c9ff'>({metrics.get('centroid_x',0):.1f}, "
                f"{metrics.get('centroid_y',0):.1f}, {metrics.get('centroid_z',0):.1f}) mm</span><br><br>"
                f"<b>Detection Hemisphere:</b> <span style='color:#00c9ff'>{str(metrics.get('hemisphere', 'Unknown')).title()}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            c_dim2.markdown(
                 f"<div class='glass-card'>"
                 f"<b>Bounding Box Bounds (X, Y, Z)</b><br>"
                 f"X-Axis Bounds: <span style='color:#F44336'>[{metrics.get('xmin', 0)} : {metrics.get('xmax', 0)}]</span><br>"
                 f"Y-Axis Bounds: <span style='color:#F44336'>[{metrics.get('ymin', 0)} : {metrics.get('ymax', 0)}]</span><br>"
                 f"Z-Axis Bounds: <span style='color:#F44336'>[{metrics.get('zmin', 0)} : {metrics.get('zmax', 0)}]</span>"
                 f"</div>",
                 unsafe_allow_html=True
            )

            render_scores_card(metrics)

            st.markdown("### 📈 Gompertz Growth Projection")
            total_vol = metrics.get("total_vol_mm3", 0)
            if total_vol > 0:
                growth = predict_growth(total_vol)
                grcols = st.columns(3)
                grcols[0].metric("Current Volume", f"{growth['current_mm3']:,.0f} mm³")
                grcols[1].metric("+3 Months Projection",
                                 f"{growth['3_month_mm3']:,.0f} mm³",
                                 f"+{growth['growth_pct_3m']:.1f}%")
                grcols[2].metric("+6 Months Projection",
                                 f"{growth['6_month_mm3']:,.0f} mm³",
                                 f"+{growth['growth_pct_6m']:.1f}%")

                with tempfile.TemporaryDirectory() as td:
                    gc_path = plot_growth_curve(total_vol, pid,
                                               os.path.join(td, "growth.png"))
                    st.image(gc_path, use_container_width=True)

        # ── TAB 4: Explainability ──
        with tab4:
            st.markdown("### 🔬 Clinical Explainability")
            from brain_tumor_ai.visualization.explainability import (
                GradCAM3D, render_clinical_overlay
            )
            
            st.markdown("""
            <div style="font-size:12px; color:#8da2c0;">
            <b>3-Layer Clinical Compositor</b><br>
            🟢 Necrotic Core<br>
            🟡 Peritumoral Edema<br>
            🔴 Enhancing Tumor<br>
            🔵 Boundary Edges (Cyan)<br>
            <i>Grad-CAM activations masked strictly to tumor region</i>
            </div>
            """, unsafe_allow_html=True)
            
            with st.spinner("Computing clinical explainability overlay..."):
                try:
                    gcam = GradCAM3D(model)
                    hmap = gcam.compute(pdata["tensor"], device, target_class=3)
                    gcam.release()
                    with tempfile.TemporaryDirectory() as td:
                        out_p = render_clinical_overlay(
                            pdata["flair_raw"], mask, hmap,
                            pid, os.path.join(td, "clinical_xai.png")
                        )
                        st.image(out_p, use_container_width=True)
                except Exception as e:
                    st.warning(f"Clinical Explainability Failed: {e}")


else:
    st.markdown(
        "<div style='text-align:center; padding:4rem 0'>"
        "<h1 style='color:#00c9ff'>🧠 Medical BraTS AI Workspace</h1>"
        "<p style='color:#8899aa; font-size:1.1rem'>"
        "Enter a compliant patient file path in the sidebar and execute <b>Analyze Scan</b>."
        "</p>"
        "<p style='color:#556677'>Strict Multi-Planar Modality &middot; "
        "Dynamic Model Loading &middot; Clinical Edge Overlays</p>"
        "</div>",
        unsafe_allow_html=True,
    )
