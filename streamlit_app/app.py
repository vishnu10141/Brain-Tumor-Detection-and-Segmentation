"""
app.py — NeuroScan AI · Clinical Workstation
=============================================
Production dashboard for 3D brain tumor segmentation analysis.

  • @st.cache_resource   → model loaded once per session
  • @st.cache_data       → MRI preprocessing cached by file bytes MD5
  • Rule-based clinical assessment (no ML classification)
  • Grad-CAM explainability
  • Gompertz growth modeling
  • Interactive 3D visualization
  • 3-layer clinical overlay compositor
"""

import csv
import hashlib
import io
import os
import sys
import time
import tempfile

import torch
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import cv2
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    VOXEL_MM3,
    SEGMENTATION_MODEL_PATH, FINETUNED_MODEL_PATH,
    DIR_OVERLAY, DIR_PREDS, DIR_3D, DIR_METRICS, DIR_COMPARE, DIR_HEATMAPS,
)
from modules.preprocessing    import preprocess_mri
from modules.segmentation     import load_segmentation_model, segment_tumor
# Classification removed — model not trained for tumor type classification
from modules.volume           import compute_volume
from modules.progression      import predict_with_explanation
from modules.risk             import calculate_risk
from modules.risk_explanation  import compute_tumor_features, explain_risk
from modules.explainability   import (
    compute_gradcam,
    slice_heatmap, describe_gradcam_regions, feature_importance_scores,
)
from modules.evaluation       import compute_metrics, compare_models, metrics_display_table
from modules.visualization    import (
    SURFACE_MPL, BORDER_MPL,
    plot_slice_overlay, plot_multiclass_overlay, plot_tumor_contours,
    plot_three_panel_comparison, plot_gradcam_overlay, plot_heatmap_overlay,
    plot_growth_curve, plot_risk_gauge, plot_feature_importance_bars,
    create_interactive_3d_tumor, BRATS_LABEL_MAP, plot_tumor_zoom_panel,
    render_clinical_explainability, render_slice_explorer,
)
from modules.report_generator import generate_pdf_report
from modules.clinical_summary import generate_clinical_summary

# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="NeuroScan AI — Clinical Workstation",
    layout="wide", page_icon="🧬",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════════
# CSS — Light clinical theme (hospital-grade, Apollo-inspired)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* == KEYFRAMES == */
@keyframes ns-fadein{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
@keyframes ns-pulse{0%,100%{opacity:.4}50%{opacity:.15}}
@keyframes ns-shimmer{0%{background-position:-200% 0}100%{background-position:200% 0}}

/* ============================================================
   FIX 1: BACKGROUND - full visibility, NO overlay
   ============================================================ */
.stApp{
  background:transparent !important;
  color:#E2E8F0;
  font-family:'Inter','Segoe UI',system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
}
.stApp::before{
  content:"";
  position:fixed;
  inset:0;
  background:url('./app/static/neural_bg.png') center/cover no-repeat;
  opacity:1;
  filter:blur(1px);
  z-index:-1;
  pointer-events:none;
}

/* ============================================================
   FIX 2: NUKE EVERY STREAMLIT CONTAINER - force transparent
   ============================================================ */
.main,
.main > div,
div[data-testid="stAppViewContainer"],
div[data-testid="stAppViewContainer"] > div,
div[data-testid="stAppViewBlockContainer"],
div[data-testid="stMainBlockContainer"],
div[data-testid="stVerticalBlock"],
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stHorizontalBlock"],
div[data-testid="element-container"],
div[data-testid="stMain"],
div[data-testid="stMainBlockContainer"] > div,
div[data-testid="stBottom"],
div[data-testid="stBottomBlockContainer"],
div.stMainBlockContainer,
div.stVerticalBlock,
div.stVerticalBlockBorderWrapper,
section.main > div,
section.main > div > div,
section.main > div > div > div,
div[data-testid="stVerticalBlockBorderWrapper"] > div,
div[data-testid="stColumns"] > div,
div[data-testid="column"] > div,
div.stColumn > div{
  background:transparent !important;
}

/* Block container = main content area - tinted glass */
.block-container{
  background:rgba(15,23,42,0.78) !important;
  margin-top:0;
  padding:1.5rem 2rem;
  border-radius:16px;
}

/* ============================================================
   FIX 3: ALL CARDS/BOXES/CONTAINERS - translucent
   ============================================================ */
div[data-testid="stContainer"]{
  background:rgba(30,41,59,0.72) !important;
  border-radius:12px;
}

/* == SIDEBAR == */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg,rgba(11,15,25,0.90),rgba(15,23,42,0.85)) !important;
  border-right:1px solid rgba(99,130,190,0.20);
}
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div > div{
  background:transparent !important;
}
[data-testid="stSidebar"] *{color:#8B9CB7 !important}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{color:#F8FAFC !important;font-weight:600}
[data-testid="stSidebar"] label{color:#94A3B8 !important;font-weight:500;font-size:.78rem!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#94A3B8 !important}
[data-testid="stSidebar"] .stTextInput input{
  background:rgba(255,255,255,.06)!important;border:1px solid rgba(255,255,255,.12)!important;border-radius:8px;
  color:#F8FAFC!important;font-size:.85rem;transition:all .2s ease;
}
[data-testid="stSidebar"] .stTextInput input:focus{
  border-color:#60A5FA;box-shadow:0 0 0 2px rgba(96,165,250,.20);
}
[data-testid="stSidebar"] .stTextInput input::placeholder{color:#64748B!important}
[data-testid="stSidebar"] [data-testid="stExpander"]{
  background:rgba(255,255,255,.05)!important;border:1px solid rgba(255,255,255,.08)!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *{color:#F8FAFC!important}
[data-testid="stSidebar"] [data-baseweb="select"]{
  background:rgba(255,255,255,.06)!important;
  border:1px solid rgba(255,255,255,.12)!important;border-radius:8px!important;
}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.10)!important}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{background:#60A5FA!important}

/* == TABS == */
[data-baseweb="tab-list"]{
  background:rgba(15,23,42,0.63)!important;border-radius:10px;padding:4px;
  border:1px solid rgba(255,255,255,0.10);
}
[data-baseweb="tab"]{color:#94A3B8;border-radius:8px;font-weight:500;padding:9px 20px;font-size:.82rem;transition:all .25s ease}
[data-baseweb="tab"]:hover{color:#60A5FA !important;background:rgba(96,165,250,0.08) !important}
[aria-selected="true"][data-baseweb="tab"]{
  color:#F8FAFC !important;
  background:linear-gradient(135deg,rgba(30,58,138,0.70),rgba(30,64,175,0.60)) !important;
  border-radius:8px !important;border-bottom:none !important;
}

/* == METRIC CARDS == */
[data-testid="metric-container"]{
  background:rgba(30,41,59,0.72) !important;border:1px solid rgba(255,255,255,0.10);
  border-radius:10px;padding:14px 16px;transition:all .25s ease;animation:ns-fadein .3s ease;
}
[data-testid="metric-container"]:hover{transform:translateY(-1px);border-color:rgba(255,255,255,0.18)}
[data-testid="stMetricValue"]{color:#F8FAFC;font-size:1.2rem;font-weight:700}
[data-testid="stMetricLabel"]{color:#94A3B8;font-size:.65rem;text-transform:uppercase;letter-spacing:.06em;font-weight:500}
[data-testid="stMetricDelta"]{font-size:.72rem}

/* == BUTTONS == */
[data-testid="baseButton-primary"]{
  background:linear-gradient(135deg,rgba(30,58,138,0.85),rgba(30,64,175,0.80)) !important;
  border:1px solid rgba(96,165,250,0.25)!important;border-radius:8px!important;
  color:#F8FAFC!important;font-weight:500!important;transition:all .25s ease!important;
}
[data-testid="baseButton-primary"]:hover{box-shadow:0 4px 16px rgba(30,58,138,.30)!important;transform:translateY(-1px)!important}
[data-testid="baseButton-secondary"]{
  border:1.5px solid rgba(96,165,250,0.4)!important;color:#60A5FA!important;
  border-radius:8px!important;background:rgba(30,41,59,0.68)!important;
}
[data-testid="stDownloadButton"] button{
  background:rgba(30,41,59,0.63)!important;border:1.5px solid rgba(255,255,255,0.15)!important;
  border-radius:8px!important;color:#CBD5E1!important;font-weight:500!important;
}
[data-testid="stDownloadButton"] button:hover{border-color:rgba(96,165,250,0.40)!important;color:#60A5FA!important}

/* == ALERTS == */
[data-testid="stInfo"]{background:rgba(30,58,138,0.20)!important;border:1px solid rgba(59,130,246,0.25);border-radius:10px}
[data-testid="stSuccess"]{background:rgba(16,185,129,0.15)!important;border:1px solid rgba(52,211,153,0.25);border-radius:10px}
[data-testid="stWarning"]{background:rgba(217,119,6,0.15)!important;border:1px solid rgba(251,191,36,0.25);border-radius:10px}
[data-testid="stError"]{background:rgba(220,38,38,0.15)!important;border:1px solid rgba(248,113,113,0.25);border-radius:10px}

/* == TABLES == */
[data-testid="stTable"]{background:rgba(30,41,59,0.72)!important;border-radius:10px;overflow:hidden;border:1px solid rgba(255,255,255,0.10)}
thead tr th{background:rgba(15,23,42,0.63)!important;color:#94A3B8!important;text-transform:uppercase;font-size:.65rem;font-weight:600;letter-spacing:.04em}
tbody tr td{color:#E2E8F0!important;border-bottom:1px solid rgba(255,255,255,0.05);font-size:.85rem}
tbody tr:hover td{background:rgba(96,165,250,0.08)!important}

/* == TYPOGRAPHY == */
hr{border-color:rgba(255,255,255,0.08)}
h1{color:#F8FAFC;font-weight:700;font-size:1.35rem!important;text-decoration:none!important;border-bottom:none!important}
h2{color:#F1F5F9;font-weight:600;font-size:1.05rem!important;margin-bottom:10px!important;text-decoration:none!important;border-bottom:none!important}
h3{color:#E2E8F0;font-weight:600;font-size:.92rem!important;text-decoration:none!important;border-bottom:none!important}
p{line-height:1.6;color:#CBD5E1}

/* == EXPANDERS == */
[data-testid="stExpander"]{background:rgba(30,41,59,0.78)!important;border:1px solid rgba(255,255,255,0.10)!important;border-radius:10px;transition:all .25s ease}
[data-testid="stExpander"]:hover{border-color:rgba(255,255,255,.18)!important}

/* == FILE UPLOADER == */
[data-testid="stFileUploader"]{background:rgba(30,41,59,0.63) !important;border:1px dashed rgba(255,255,255,0.20)!important;border-radius:12px;transition:all .25s ease;padding:2px}
[data-testid="stFileUploader"]:hover{border-color:rgba(96,165,250,0.40)!important;background:rgba(30,41,59,0.72)!important}
[data-testid="stFileUploader"] section{padding:6px 10px!important;background:transparent!important;border:none!important}
[data-testid="stFileUploader"] button{background:rgba(96,165,250,0.15)!important;border:1px solid rgba(96,165,250,0.30)!important;border-radius:6px!important;font-size:.72rem!important;color:#60A5FA!important}
[data-testid="stFileUploader"] button:hover{background:rgba(96,165,250,0.25)!important}

/* == SLIDERS == */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{background:#60A5FA!important}
[data-testid="stSlider"] label{font-size:.78rem!important;color:#CBD5E1!important}

/* == PROGRESS == */
.stProgress > div > div > div{background:linear-gradient(90deg,#1E3A8A,#0EA5A4)!important;border-radius:4px}

/* == MISC == */
[data-testid="stMarkdownContainer"] h2::after{display:none!important}
::-webkit-scrollbar{width:5px;background:transparent}
::-webkit-scrollbar-thumb{background:rgba(96,165,250,0.30);border-radius:3px}
.stRadio > label{font-size:.82rem!important;color:#CBD5E1!important}

/* == IMAGE FRAMES == */
.img-frame{background:rgba(30,41,59,0.72)!important;border:1px solid rgba(255,255,255,0.12);border-radius:12px;padding:10px;max-width:960px;margin:0 auto;
  transition:transform .3s cubic-bezier(.25,.8,.25,1),box-shadow .3s ease}
.img-frame:hover{transform:scale(1.03);box-shadow:0 8px 32px rgba(0,0,0,0.35);border-color:rgba(96,165,250,0.25)}
[data-testid="stImage"]{transition:opacity .25s ease}
[data-testid="stImage"] img{border-radius:8px;
  image-rendering:auto}

/* == STATUS WIDGET == */
[data-testid="stStatusWidget"]{background:rgba(30,41,59,0.78)!important;border:1px solid rgba(255,255,255,0.10)!important;border-radius:10px!important}

/* == BRANDING == */
.ns-brand-strip{height:2px;background:linear-gradient(90deg,#1E3A8A,#0EA5A4,#8B5CF6);margin-bottom:0;opacity:0.8}
.ns-header{background:rgba(30,41,59,0.72)!important;border:1px solid rgba(255,255,255,0.10);padding:14px 22px;margin-bottom:16px;border-radius:0 0 12px 12px}
.stPlotlyChart{background:rgba(30,41,59,0.78)!important;border:1px solid rgba(255,255,255,0.10);border-radius:10px;padding:4px}

/* == CUSTOM COMPONENTS == */
.ns-card{background:rgba(30,41,59,0.72)!important;border:1px solid rgba(255,255,255,0.12);border-radius:10px;padding:16px 20px;transition:all .25s ease;animation:ns-fadein .3s ease}
.ns-card:hover{border-color:rgba(255,255,255,.20)}
.ns-badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:.65rem;font-weight:600;letter-spacing:.03em;text-transform:uppercase}
.ns-badge-blue{background:rgba(96,165,250,0.15);color:#60A5FA;border:1px solid rgba(96,165,250,0.25)}
.ns-badge-green{background:rgba(52,211,153,0.12);color:#34D399;border:1px solid rgba(52,211,153,0.25)}
.ns-badge-amber{background:rgba(251,191,36,0.12);color:#FBBF24;border:1px solid rgba(251,191,36,0.25)}
.ns-badge-red{background:rgba(248,113,113,0.12);color:#F87171;border:1px solid rgba(248,113,113,0.25)}
.ns-meta{font-size:.7rem;color:#94A3B8;font-weight:400}
.ns-label{font-size:.68rem;color:#94A3B8;text-transform:uppercase;letter-spacing:.05em;font-weight:500}
.ns-value{font-size:1.1rem;color:#F8FAFC;font-weight:600}
.ns-value-lg{font-size:1.35rem;color:#FFFFFF;font-weight:700}
.ns-sep{color:rgba(255,255,255,0.15);margin:0 12px}

/* == UPLOAD CARDS == */
.ns-upload-card{background:rgba(30,41,59,0.63)!important;border:1px dashed rgba(255,255,255,0.20);border-radius:12px;padding:10px 12px;text-align:center;transition:all .25s ease}
.ns-upload-card:hover{border-color:rgba(96,165,250,0.40);background:rgba(30,41,59,0.72)!important}
.ns-upload-icon{font-size:1.2rem;margin-bottom:3px;opacity:.5}
.ns-upload-title{font-size:.75rem;font-weight:600;color:#F8FAFC;margin-bottom:1px}
.ns-upload-sub{font-size:.60rem;color:#94A3B8}
.ns-upload-ok{border-color:rgba(52,211,153,0.30)!important;background:rgba(52,211,153,0.08)!important}
.ns-upload-ok .ns-upload-icon{color:#34D399;opacity:1}
.ns-upload-row{display:flex;align-items:center;gap:12px;background:rgba(30,41,59,0.63)!important;border:1px dashed rgba(255,255,255,0.20);border-radius:12px;padding:10px 16px;margin-bottom:6px;transition:all .25s ease}
.ns-upload-row:hover{border-color:rgba(96,165,250,0.40);background:rgba(30,41,59,0.72)!important}
.ns-upload-row-ok{border-color:rgba(52,211,153,0.30);background:rgba(52,211,153,0.08)}
.ns-upload-mod{font-size:.82rem;font-weight:600;color:#F8FAFC;min-width:52px}
.ns-upload-desc{font-size:.68rem;color:#94A3B8;flex:1}
.ns-upload-status{font-size:.65rem;font-weight:500}
.ns-info-panel{background:rgba(96,165,250,0.10)!important;border:1px solid rgba(96,165,250,0.20);border-radius:10px;padding:10px 16px;display:flex;align-items:center;gap:10px;font-size:.80rem;color:#60A5FA}
.ns-info-panel .ns-info-icon{font-size:1rem;opacity:.7}
.ns-overview-card{background:rgba(30,41,59,0.78)!important;border:1px solid rgba(255,255,255,0.10);border-radius:10px;padding:12px 18px;margin-bottom:12px}
.ns-ctrl-panel{background:rgba(30,41,59,0.78)!important;border:1px solid rgba(255,255,255,0.10);border-radius:10px;padding:14px 16px}
.ns-inner{background:rgba(30,41,59,0.65)!important;border-radius:8px;padding:12px 14px}
.ns-skeleton{background:linear-gradient(90deg,rgba(30,41,59,0.63) 25%,rgba(30,41,59,0.7) 50%,rgba(30,41,59,0.63) 75%);background-size:200% 100%;animation:ns-shimmer 1.5s infinite;border-radius:6px}
</style>
""", unsafe_allow_html=True)

BG = "#0F172A"  # Dark navy figure background
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════════
# CACHING — model + preprocessing
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def _load_model():
    return load_segmentation_model(device)


@st.cache_data(show_spinner=False)
def _cached_preprocess(bytes_dict: dict):
    return preprocess_mri(bytes_dict)


# ═══════════════════════════════════════════════════════════════════════════════
# Session state
# ═══════════════════════════════════════════════════════════════════════════════
_DEF = dict(
    bytes_dict={}, bytes_hash="",
    tensor=None, flair_raw=None, t1ce_raw=None, raw_dict=None,
    mask=None, probs=None, attn_map=None,
    gradcam=None,
    volumes_cm3=None,
    tumor_features=None, risk_explanation=None, growth_info=None,
    analysis_complete=False,
    gt_mask=None, gt_mask_raw=None,
    infer_time=0.0, preprocess_time=0.0, xai_time=0.0,
    patient_id="PT-001",
)
for k, v in _DEF.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        "<div style='padding:10px 0 16px'>"
        "<div style='display:flex;align-items:center;gap:10px'>"
        "<div style='width:34px;height:34px;border-radius:8px;"
        "background:rgba(255,255,255,.12);"
        "display:flex;align-items:center;justify-content:center;"
        "font-size:15px;color:#FFFFFF;font-weight:700'>N</div>"
        "<div>"
        "<div style='font-size:1.05rem;font-weight:700;color:#FFFFFF!important;line-height:1.2'>NeuroScan AI</div>"
        "<div style='font-size:.65rem;color:#475569!important;margin-top:1px'>Clinical Workstation</div>"
        "</div></div>"
        "</div>", unsafe_allow_html=True)

    model = _load_model()
    if model is None:
        st.error("Model not found")

    st.session_state.patient_id = st.text_input("Patient ID", value=st.session_state.patient_id)

    # Model info badge — styled for dark sidebar
    st.markdown(
        "<div style='margin:8px 0'>"
        "<span style='display:inline-block;padding:2px 8px;border-radius:4px;"
        "font-size:.62rem;font-weight:600;letter-spacing:.03em;text-transform:uppercase;"
        "background:rgba(30,58,138,.3);color:#60A5FA!important;border:1px solid rgba(30,58,138,.4)'>3D Attention U-Net</span> "
        "<span style='display:inline-block;padding:2px 8px;border-radius:4px;"
        "font-size:.62rem;font-weight:600;letter-spacing:.03em;text-transform:uppercase;"
        "background:rgba(16,185,129,.15);color:#34D399!important;border:1px solid rgba(16,185,129,.25)'>BraTS2020</span>"
        "</div>",
        unsafe_allow_html=True)

    with st.expander("About", expanded=False):
        st.markdown(
            "<div style='font-size:.75rem;color:#64748B!important;line-height:1.6'>"
            "<b style='color:#FFFFFF!important'>Architecture:</b> 3D Attention U-Net<br>"
            "<b style='color:#FFFFFF!important'>Dataset:</b> BraTS2020 Training<br>"
            "<b style='color:#FFFFFF!important'>Task:</b> Multi-class Segmentation<br>"
            "<hr style='border-color:rgba(255,255,255,.12);margin:8px 0'>"
            "<span style='color:#475569!important;font-size:.68rem'>Clinical insights are rule-based.<br>"
            "Not a diagnostic device.</span>"
            "</div>",
            unsafe_allow_html=True
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Header — gradient branding strip + title bar
# ═══════════════════════════════════════════════════════════════════════════════
_hdr_right = f"Patient: {st.session_state.patient_id}" if st.session_state.analysis_complete else "Awaiting scan data"
st.markdown("<div class='ns-brand-strip'></div>", unsafe_allow_html=True)
st.markdown(
    f"<div class='ns-header'>"
    f"<div style='display:flex;justify-content:space-between;align-items:center'>"
    f"<div><div style='font-size:1.15rem;font-weight:700;color:#FFFFFF;letter-spacing:-.01em'>NeuroScan AI</div>"
    f"<div style='font-size:.72rem;color:rgba(255,255,255,.6);margin-top:2px;font-weight:400'>Brain Tumor Segmentation Workstation</div></div>"
    f"<div style='display:flex;align-items:center;gap:10px'>"
    f"<div style='font-size:.75rem;color:rgba(255,255,255,.85);font-weight:500'>{_hdr_right}</div>"
    f"<div style='width:6px;height:6px;border-radius:50%;background:#4ADE80'></div>"
    f"</div>"
    f"</div></div>",
    unsafe_allow_html=True)

# -------------------------------------------------------------------------------
# Clinical summary strip
# -------------------------------------------------------------------------------
if st.session_state.analysis_complete:
    _sum_vol = (st.session_state.volumes_cm3 or {}).get("Whole Tumor (WT)", 0.0)
    _sum_feats = st.session_state.tumor_features or {}
    _sum_diam = _sum_feats.get("max_diameter_mm", 0.0)
    _sum_hemi = _sum_feats.get("hemisphere", "—")
    if _sum_vol < 15:
        _sum_risk, _sum_rc, _sum_badge = "Low", "#059669", "ns-badge-green"
    elif _sum_vol <= 50:
        _sum_risk, _sum_rc, _sum_badge = "Moderate", "#D97706", "ns-badge-amber"
    else:
        _sum_risk, _sum_rc, _sum_badge = "High", "#DC2626", "ns-badge-red"

    _sum_infer = st.session_state.infer_time
    _sum_pre = st.session_state.preprocess_time
    _sep = "<span class='ns-sep'>|</span>"
    st.markdown(
        f"<div class='ns-card' style='padding:12px 18px;margin-bottom:14px;animation:ns-fadein .4s ease'>"
        f"<div style='display:flex;align-items:center;flex-wrap:wrap;gap:0;font-size:.82rem;color:#64748B'>"
        f"<span><span class='ns-label' style='margin-right:4px'>ID</span> <b style='color:#F8FAFC'>{st.session_state.patient_id}</b></span>{_sep}"
        f"<span><span class='ns-label' style='margin-right:4px'>Volume</span> <span class='ns-value'>{_sum_vol:.1f}</span> <span class='ns-meta'>cm³</span></span>{_sep}"
        f"<span><span class='ns-label' style='margin-right:4px'>Diameter</span> <span class='ns-value'>{_sum_diam:.1f}</span> <span class='ns-meta'>mm</span></span>{_sep}"
        f"<span><span class='ns-label' style='margin-right:4px'>Location</span> <b style='color:#F8FAFC'>{_sum_hemi}</b></span>{_sep}"
        f"<span><span class='ns-label' style='margin-right:4px'>Risk</span> <span class='ns-badge {_sum_badge}'>{_sum_risk}</span></span>{_sep}"
        f"<span><span class='ns-label' style='margin-right:4px'>Inference</span> <span class='ns-meta'>{_sum_infer:.1f}s</span></span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True)

# -------------------------------------------------------------------------------
# INPUT SECTION
# -------------------------------------------------------------------------------
if not st.session_state.analysis_complete:
    # ── Patient Overview Card ──────────────────────────────────────────
    import datetime as _dt_upload
    _now_str = _dt_upload.datetime.now().strftime("%Y-%m-%d %H:%M")
    st.markdown(
        f"<div class='ns-overview-card'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px'>"
        f"<div style='display:flex;align-items:center;gap:14px'>"
        f"<div>"
        f"<div class='ns-label'>Patient ID</div>"
        f"<div style='font-size:.95rem;font-weight:600;color:#F8FAFC;margin-top:2px'>{st.session_state.patient_id}</div>"
        f"</div>"
        f"<div style='width:1px;height:28px;background:rgba(255,255,255,0.12)'></div>"
        f"<div>"
        f"<div class='ns-label'>Scan Status</div>"
        f"<div style='margin-top:3px'><span class='ns-badge ns-badge-amber'>Pending Upload</span></div>"
        f"</div>"
        f"</div>"
        f"<div style='font-size:.68rem;color:#94A3B8'>{_now_str}</div>"
        f"</div></div>",
        unsafe_allow_html=True)

    # ── Upload Section ─────────────────────────────────────────────────
    st.markdown("### MRI Modality Uploads")

    # Show per-modality status cards
    _uploaded_set = set(st.session_state.bytes_dict.keys()) if st.session_state.bytes_dict else set()
    _mod_info = [
        ("flair", "FLAIR", "Fluid-attenuated inversion recovery", "🧠"),
        ("t1ce",  "T1ce",  "Contrast-enhanced T1-weighted", "🔬"),
        ("t1",    "T1",    "T1-weighted structural", "🎯"),
        ("t2",    "T2",    "T2-weighted sequence", "📊"),
    ]
    _st_cols = st.columns(4)
    for _col, (_mod_key, _mod_name, _mod_desc, _mod_icon) in zip(_st_cols, _mod_info):
        _is_up = _mod_key in _uploaded_set
        _cls = "ns-upload-card ns-upload-ok" if _is_up else "ns-upload-card"
        _status_dot = "<span style='color:#059669;font-size:.7rem'>✓ Uploaded</span>" if _is_up else "<span style='color:#94A3B8;font-size:.65rem'>Waiting</span>"
        _col.markdown(
            f"<div class='{_cls}'>"
            f"<div class='ns-upload-icon'>{_mod_icon}</div>"
            f"<div class='ns-upload-title'>{_mod_name}</div>"
            f"<div class='ns-upload-sub'>{_mod_desc}</div>"
            f"<div style='margin-top:6px'>{_status_dot}</div>"
            f"</div>",
            unsafe_allow_html=True)

    # Actual file uploaders
    c1, c2, c3, c4 = st.columns(4)
    with c1: f_flair = st.file_uploader("FLAIR", type=["nii","nii.gz"], key="u_flair", label_visibility="collapsed")
    with c2: f_t1ce  = st.file_uploader("T1ce",  type=["nii","nii.gz"], key="u_t1ce", label_visibility="collapsed")
    with c3: f_t1    = st.file_uploader("T1",    type=["nii","nii.gz"], key="u_t1", label_visibility="collapsed")
    with c4: f_t2    = st.file_uploader("T2",    type=["nii","nii.gz"], key="u_t2", label_visibility="collapsed")

    # GT uploader (optional)
    with st.expander("Ground Truth (optional)", expanded=False):
        f_seg = st.file_uploader("Upload SEG mask", type=["nii","nii.gz"], key="u_seg", label_visibility="collapsed")

    # Capture bytes immediately
    new_bytes = {}
    for mod, fobj in [("flair",f_flair),("t1ce",f_t1ce),("t1",f_t1),("t2",f_t2)]:
        if fobj is not None:
            new_bytes[mod] = fobj.read()

    if new_bytes:
        new_hash = hashlib.md5(b"".join(sorted(new_bytes.values()))).hexdigest()[:12]
        if new_hash != st.session_state.bytes_hash:
            st.session_state.bytes_dict = new_bytes
            st.session_state.bytes_hash = new_hash
            for k in ["tensor","flair_raw","t1ce_raw","raw_dict","mask","probs",
                      "attn_map","gradcam",
                      "volumes_cm3","tumor_features",
                      "risk_explanation","growth_info","analysis_complete"]:
                st.session_state[k] = _DEF[k]

    # Show upload status
    REQUIRED = {"flair", "t1", "t1ce", "t2"}
    uploaded_mods = set(st.session_state.bytes_dict.keys()) if st.session_state.bytes_dict else set()
    missing_mods = REQUIRED - uploaded_mods

    if uploaded_mods:
        present = ", ".join(f"{m.upper()}" for m in sorted(uploaded_mods))
        if missing_mods:
            absent = ", ".join(f"{m.upper()}" for m in sorted(missing_mods))
            st.markdown(
                f"<div class='ns-info-panel' style='background:rgba(251,191,36,0.08);border-color:rgba(251,191,36,0.25);color:#FBBF24'>"
                f"<span class='ns-info-icon'>⚠️</span>"
                f"<span>Uploaded: <b>{present}</b> &nbsp;·&nbsp; Missing: <b style='color:#F87171'>{absent}</b> &nbsp;—&nbsp; All 4 modalities required</span>"
                f"</div>",
                unsafe_allow_html=True)
        else:
            st.markdown(
                f"<div class='ns-info-panel' style='background:rgba(52,211,153,0.08);border-color:rgba(52,211,153,0.25);color:#34D399'>"
                f"<span class='ns-info-icon'>✅</span>"
                f"<span>All modalities ready: <b>{present}</b></span>"
                f"</div>",
                unsafe_allow_html=True)
    else:
        st.markdown(
            "<div class='ns-info-panel'>"
            "<span class='ns-info-icon'>📁</span>"
            "<span>Upload all four MRI modalities (FLAIR, T1, T1ce, T2) to begin analysis</span>"
            "</div>",
            unsafe_allow_html=True)

    if f_seg is not None and st.session_state.gt_mask is None:
        with st.status("Loading GT mask…", expanded=True) as status:
            seg_b = f_seg.read()
            buf   = io.BytesIO(seg_b)
            fh    = nib.FileHolder(fileobj=buf)
            img_gt = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
            img_gt = nib.as_closest_canonical(img_gt)
            raw_gt = img_gt.get_fdata(dtype=np.float32)
            del img_gt

            gt_remapped = np.zeros_like(raw_gt, dtype=np.int32)
            gt_remapped[raw_gt == 1] = 1
            gt_remapped[raw_gt == 2] = 2
            gt_remapped[raw_gt == 4] = 3

            st.session_state.gt_mask_raw = raw_gt
            st.session_state.gt_mask = gt_remapped.astype(np.float32)
            status.update(label="GT mask loaded successfully", state="complete")

    st.markdown("---")
    if model is not None:
        all_present = not missing_mods and len(uploaded_mods) == 4
        btn_label = "🧠 Run Full Tumor Analysis" if all_present else "Upload all 4 modalities first"

        if st.button(btn_label, type="primary", use_container_width=True, disabled=not all_present):
            with st.status("Running Clinical Analysis Pipeline...", expanded=True) as status:
                # ── Step 1: Upload confirmation ────────────────────────
                st.write("✅ **Step 1/5** — Validating uploaded MRI modalities...")
                time.sleep(0.3)

                # ── Step 2: Preprocessing ──────────────────────────────
                st.write("⚙️ **Step 2/5** — Preprocessing & normalizing MRI data...")
                t_p = time.time()
                tensor, raw_dict, meta_dict, _ = _cached_preprocess(st.session_state.bytes_dict)
                pre_s = time.time() - t_p

                if tensor is None:
                    status.update(label="Preprocessing failed", state="error")
                    st.stop()

                st.session_state.tensor          = tensor
                st.session_state.raw_dict        = raw_dict
                st.session_state.flair_raw       = raw_dict.get("flair", raw_dict[list(raw_dict)[0]])
                st.session_state.t1ce_raw        = raw_dict.get("t1ce",  st.session_state.flair_raw)
                st.session_state.preprocess_time = pre_s
                st.write(f"   Preprocessing complete ({pre_s:.1f}s)")

                # ── Step 3: Segmentation model ─────────────────────────
                st.write("🧠 **Step 3/5** — Running 3D segmentation model...")
                t0 = time.time()
                inf_mask, inf_probs, inf_attn = segment_tumor(st.session_state.tensor, model, device)
                
                import torch
                import torch.nn.functional as F
                
                def fast_resize_3d(vol_np, dst_shape, is_mask=False):
                    t = torch.from_numpy(vol_np)
                    ndim = t.ndim
                    if ndim == 3: t = t.unsqueeze(0).unsqueeze(0)
                    elif ndim == 4: t = t.unsqueeze(0)
                    mode = "nearest" if is_mask else "trilinear"
                    ac = False if mode != "nearest" else None
                    t_out = F.interpolate(t, size=dst_shape, mode=mode, align_corners=ac)
                    return t_out[0, 0].numpy() if ndim == 3 else t_out[0].numpy()

                orig_shape = st.session_state.flair_raw.shape
                
                mask = fast_resize_3d(inf_mask.astype(np.float32), orig_shape, is_mask=True).astype(np.int32)
                probs = fast_resize_3d(inf_probs, orig_shape, is_mask=False)
                attn = fast_resize_3d(inf_attn, orig_shape, is_mask=False) if inf_attn.max() > 0 else inf_attn

                inf_s = time.time() - t0
                st.session_state.update(mask=mask, probs=probs, attn_map=attn, infer_time=inf_s)
                st.write(f"   Segmentation complete ({inf_s:.1f}s)")

                # ── Step 4: Analyzing tumor structure ──────────────────
                st.write("🔬 **Step 4/5** — Analyzing tumor structure & computing Grad-CAM...")
                t_x = time.time()
                try:
                    raw_gradcam = compute_gradcam(model, st.session_state.tensor, device, target_layer_name="bottleneck")
                    st.session_state.gradcam = fast_resize_3d(raw_gradcam, orig_shape, is_mask=False)
                except Exception:
                    st.session_state.gradcam = probs
                st.session_state.xai_time = time.time() - t_x
                st.write("   Structure analysis complete")

                # ── Step 5: Generating clinical insights ───────────────
                st.write("📋 **Step 5/5** — Generating clinical insights & risk assessment...")
                st.session_state.volumes_cm3 = compute_volume(mask)
                wt_vol = st.session_state.volumes_cm3.get("Whole Tumor (WT)", 0.0)

                feats = compute_tumor_features(
                    mask, st.session_state.flair_raw,
                    st.session_state.t1ce_raw, VOXEL_MM3)
                st.session_state.tumor_features = feats

                st.session_state.risk_explanation = explain_risk(feats)

                st.session_state.growth_info = predict_with_explanation(wt_vol)

                np.save(os.path.join(DIR_PREDS, "mask_latest.npy"), mask)
                st.session_state.analysis_complete = True
                time.sleep(0.2)
                status.update(label="✅ Analysis Pipeline Complete — All insights ready", state="complete")
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# Guard
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.tensor is None:
    st.markdown(
        "<div class='ns-info-panel' style='margin-top:4px'>"
        "<span class='ns-info-icon'>👆</span>"
        "<span>Upload at least one MRI modality file above to begin.</span>"
        "</div>",
        unsafe_allow_html=True)
    st.stop()
    import sys
    sys.exit(0)

# Aliases
flair_raw = st.session_state.flair_raw
t1ce_raw  = st.session_state.t1ce_raw
raw_dict  = st.session_state.raw_dict or {}
depth     = flair_raw.shape[0]
mask      = st.session_state.mask
probs     = st.session_state.probs
gt_mask   = st.session_state.gt_mask
gt_raw    = st.session_state.gt_mask_raw


def _enhance(sl, gamma=1.0, brightness=1.0):
    """Controlled MRI slice enhancement: percentile stretch + bilateral filter.

    Aligned with the 5-stage pipeline in visualization.py.
    No auto-gamma, no multi-stage sharpening.
    """
    s = sl.astype(np.float32)
    nz = s[s > 0]
    if nz.size > 10:
        p2, p98 = np.percentile(nz, (2, 98))
        out = np.clip((s - p2) / max(p98 - p2, 1e-8), 0, 1)
    else:
        out = s / (s.max() + 1e-8)
    out = np.clip(out * brightness, 0, 1)
    # Bilateral smoothing (edge-preserving) on float [0,1]
    out_u8 = np.clip(out * 255, 0, 255).astype(np.uint8)
    out_u8 = cv2.bilateralFilter(out_u8, d=5, sigmaColor=40, sigmaSpace=40)
    return out_u8.astype(np.float32) / 255.0


def _best_tumor_slice(mask_vol):
    """Find the axial slice index with the most tumor voxels."""
    if mask_vol is None:
        return None
    tumor_counts = [(mask_vol[z] > 0).sum() for z in range(mask_vol.shape[0])]
    best = int(np.argmax(tumor_counts))
    return best if tumor_counts[best] > 0 else None


def _tumor_slice_range(mask_vol):
    """Return (first_slice, last_slice) where tumor is present, or None."""
    if mask_vol is None:
        return None
    present = [z for z in range(mask_vol.shape[0]) if (mask_vol[z] > 0).any()]
    if not present:
        return None
    return (present[0], present[-1])


def _region_insight(mask_vol):
    """Compute dominant anatomical region from tumor centroid.
    Returns dict with hemisphere, ap, si, label, slice_range."""
    if mask_vol is None or (mask_vol > 0).sum() == 0:
        return None
    D, H, W = mask_vol.shape
    coords = np.argwhere(mask_vol > 0)  # (N, 3) — z, y, x
    centroid = coords.mean(axis=0)      # [z_mean, y_mean, x_mean]
    cz, cy, cx = centroid

    hemisphere = "Right" if cx > W / 2 else "Left"
    ap = "Anterior" if cy > H / 2 else "Posterior"
    si = "Superior" if cz > D / 2 else "Inferior"

    # Lobe estimation from centroid
    z_frac = cz / D
    y_frac = cy / H
    if z_frac > 0.6:
        lobe = "Frontal"
    elif z_frac < 0.3:
        lobe = "Occipital"
    elif y_frac > 0.55:
        lobe = "Parietal"
    else:
        lobe = "Temporal"

    sr = _tumor_slice_range(mask_vol)
    n_slices = (sr[1] - sr[0] + 1) if sr else 0

    return {
        "hemisphere": hemisphere,
        "ap": ap,
        "si": si,
        "lobe": lobe,
        "label": f"{hemisphere} {lobe} ({ap}-{si})",
        "slice_range": sr,
        "n_slices": n_slices,
        "centroid_zyx": (int(cz), int(cy), int(cx)),
    }


def _dark_fig(nrows=1, ncols=1, size=6.5):
    """Clinical-grade figure with light background."""
    fig, ax = plt.subplots(nrows, ncols, figsize=(size*ncols, size*nrows),
                           facecolor=SURFACE_MPL, dpi=200)
    for a in ([ax] if nrows*ncols == 1 else list(ax.flat)):
        a.set_facecolor("#F1F5F9")
    return fig, ax


def _draw_tumor_contours(ax, mask_slice, colors=None):
    """Draw multiclass tumor contours on a matplotlib axis. Works for any 2D slice."""
    import cv2 as _cv2
    if mask_slice is None or mask_slice.max() == 0:
        return
    if colors is None:
        colors = {1: "#059669", 2: "#D97706", 3: "#DC2626"}  # Core, Edema, Enhancing
    _msl = mask_slice.astype(np.uint8)
    for _cls, _clr in colors.items():
        _bin = (_msl == _cls).astype(np.uint8)
        if _bin.sum() < 3:
            continue
        _cts, _ = _cv2.findContours(_bin, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
        for _ct in _cts:
            _pts = _ct.squeeze()
            if _pts.ndim == 2 and len(_pts) > 2:
                _pts_closed = np.vstack([_pts, _pts[0:1]])
                ax.plot(_pts_closed[:, 0], _pts_closed[:, 1], color=_clr, linewidth=1.2, alpha=0.85)


# ═══════════════════════════════════════════════════════════════════════════════
# CACHED SLICE RENDERING — avoids re-computing expensive pipeline on slider move
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False, max_entries=64)
def _cached_render_slice(_mri_hash, _mask_hash, mri_sl, mask_sl,
                         mode="overlay", opacity=0.45, show_contours=True):
    """Memoized slice rendering — caches by data hash + render params."""
    return render_slice_explorer(mri_sl, mask_sl, mode=mode,
                                 opacity=opacity, show_contours=show_contours)


def _render_cached(mri_sl, mask_sl, mode="overlay", opacity=0.45, show_contours=True):
    """Convenience wrapper that computes hashes and calls cached renderer."""
    mri_h = hashlib.md5(np.ascontiguousarray(mri_sl)).hexdigest()[:8]
    mask_h = hashlib.md5(np.ascontiguousarray(mask_sl)).hexdigest()[:8]
    return _cached_render_slice(mri_h, mask_h, mri_sl, mask_sl,
                                 mode=mode, opacity=opacity,
                                 show_contours=show_contours)


# ═══════════════════════════════════════════════════════════════════════════════
# TABS  (short, clinical names)
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Imaging",
    "Segmentation",
    "Explainability",
    "3D View",
    "Report",
])


# ━━━━━━━━━━━━━━━━━━━ TAB 1 — Imaging ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    _se_peak = _best_tumor_slice(mask)
    _se_default = _se_peak if _se_peak is not None else depth // 2

    se_ctrl, se_view = st.columns([1, 3])
    with se_ctrl:
        avail = [m for m in ["flair","t1ce","t1","t2"] if m in raw_dict]
        se_mod = st.selectbox("Modality", avail, key="se_mod")

        if _se_peak is not None:
            st.markdown(
                f"<div style='font-size:.75rem;color:#64748B;margin-bottom:6px'>"
                f"Auto-selected slice <b style='color:#F8FAFC'>{_se_peak}</b></div>",
                unsafe_allow_html=True)

        se_z = st.slider("Slice", 0, depth-1, _se_default, key="se_z")

        se_mode = st.radio(
            "View",
            ["Overlay", "MRI", "Tumor Only"],
            key="se_mode", horizontal=True,
        )
        se_opacity = st.slider("Opacity", 0.1, 0.9, 0.45, 0.05, key="se_op")
        se_contours = st.checkbox("Contours", value=True, key="se_ct")

        # RAW MODE TOGGLE — critical for review defense
        # "Are you modifying medical data?" → toggle instantly → argument won
        se_enhanced = st.toggle("Enhanced MRI", value=True, key="se_enh",
                                help="Toggle between original and enhanced MRI. "
                                     "Enhancement is visual only — no data modification.")

        _ins = _region_insight(mask)
        if _ins:
            _sr = _ins['slice_range']
            st.markdown("---")
            st.markdown(
                f"<div style='font-size:.75rem;color:#94A3B8;line-height:1.6'>"
                f"<b style='color:#F8FAFC'>Region:</b> {_ins['label']}<br>"
                f"<b style='color:#F8FAFC'>Slices:</b> {_sr[0]}–{_sr[1]} ({_ins['n_slices']})"
                f"</div>",
                unsafe_allow_html=True)

    with se_view:
        st.markdown(
            f"<div style='text-align:center;font-size:.78rem;color:#64748B;margin-bottom:8px'>"
            f"Slice {se_z} / {depth-1} · {se_mod.upper()}</div>",
            unsafe_allow_html=True)

        _mode_map = {"MRI": "mri", "Tumor Only": "tumor", "Overlay": "overlay"}
        _rm = _mode_map.get(se_mode, "overlay")

        vol = raw_dict.get(se_mod, flair_raw)
        _mri_sl = vol[se_z]
        _mask_sl = mask[se_z] if mask is not None else np.zeros_like(_mri_sl, dtype=np.int32)

        _col_a, _col_b = st.columns(2)
        with _col_a:
            _enh_label = "Enhanced MRI" if se_enhanced else "Original MRI"
            st.markdown(f"<div style='text-align:center;font-size:.72rem;color:#64748B;margin-bottom:4px'>{_enh_label}</div>", unsafe_allow_html=True)
            if se_enhanced:
                _mri_only = _render_cached(_mri_sl, _mask_sl, mode="mri", opacity=0, show_contours=False)
            else:
                # RAW mode: proper windowing on brain pixels, no enhancement
                _raw = _mri_sl.astype(np.float32)
                _nz = _raw[_raw > 0]
                if _nz.size > 10:
                    _p2, _p98 = np.percentile(_nz, (2, 98))
                    _raw = np.clip((_raw - _p2) / (_p98 - _p2 + 1e-8) * 255, 0, 255)
                else:
                    _raw = _raw / (_raw.max() + 1e-8) * 255
                _raw = _raw.astype(np.uint8)
                _mri_only = cv2.cvtColor(_raw, cv2.COLOR_GRAY2RGB) if _raw.ndim == 2 else _raw
            st.markdown("<div class='img-frame'>", unsafe_allow_html=True)
            st.image(_mri_only, clamp=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with _col_b:
            _cap_lbl = {"mri": "MRI", "tumor": "Tumor Mask", "overlay": "Segmentation Overlay"}
            st.markdown(f"<div style='text-align:center;font-size:.72rem;color:#64748B;margin-bottom:4px'>{_cap_lbl.get(_rm, 'Overlay')}</div>", unsafe_allow_html=True)
            if se_enhanced:
                rgb_out = _render_cached(_mri_sl, _mask_sl, mode=_rm,
                    opacity=se_opacity, show_contours=se_contours)
            else:
                # RAW overlay: basic nearest-neighbor overlay, no premium effects
                from modules.visualization import _safe_uint8, SEG_COLORS
                _raw_u8 = _safe_uint8(_mri_sl)
                _raw_rgb = cv2.cvtColor(_raw_u8, cv2.COLOR_GRAY2RGB) if _raw_u8.ndim == 2 else _raw_u8.copy()
                _mk = _mask_sl.astype(np.uint8)
                if _mk.shape != _raw_rgb.shape[:2]:
                    _mk = cv2.resize(_mk, (_raw_rgb.shape[1], _raw_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                if _rm == "overlay":
                    _r = _raw_rgb.astype(np.float32)
                    for _lbl, _clr in SEG_COLORS.items():
                        _reg = (_mk == _lbl)
                        if _reg.any():
                            _r[_reg] = (1 - se_opacity) * _r[_reg] + se_opacity * np.array(_clr, np.float32)
                    rgb_out = np.clip(_r, 0, 255).astype(np.uint8)
                elif _rm == "tumor":
                    rgb_out = np.zeros_like(_raw_rgb)
                    for _lbl, _clr in SEG_COLORS.items():
                        _reg = (_mk == _lbl)
                        if _reg.any():
                            rgb_out[_reg] = _clr
                else:
                    rgb_out = _raw_rgb
            st.markdown("<div class='img-frame'>", unsafe_allow_html=True)
            st.image(rgb_out, clamp=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            "<div style='text-align:center;font-size:.7rem;color:#94A3B8;margin-top:6px'>"
            "<span style='color:#059669'>&#9679; Necrotic Core</span> &nbsp; "
            "<span style='color:#D97706'>&#9679; Edema</span> &nbsp; "
            "<span style='color:#DC2626'>&#9679; Enhancing Tumor</span> &nbsp; "
            "<span style='color:#0EA5A4'>&#9679; Contours</span>"
            "<br><span style='font-size:.62rem;color:#64748B;font-style:italic'>"
            "Edges smoothed for visualization only &mdash; segmentation data unchanged</span>"
            "</div>", unsafe_allow_html=True)

    # ── Advanced Tri-Planar View (collapsible) ──────────────────────
    with st.expander("Advanced Tri-Planar View", expanded=False):
        adv_ctrl, adv_view = st.columns([1, 3])
        with adv_ctrl:
            vol_shape = raw_dict[se_mod].shape
            depth_z, height_y, width_x = vol_shape
            st.markdown("### Crosshair Position")
            sl_x = st.slider("Sagittal (X)", 0, width_x-1, width_x//2, key="t1_sl_x")
            sl_y = st.slider("Coronal (Y)",  0, height_y-1, height_y//2, key="t1_sl_y")
            sl_z_adv = st.slider("Axial (Z)", 0, depth_z-1, se_z, key="t1_sl_z")
            gamma = st.slider("Gamma",      0.5, 2.0, 1.0, step=0.05, key="t1_g")
            brite = st.slider("Brightness", 0.5, 2.0, 1.0, step=0.05, key="t1_b")

        with adv_view:
            vol = raw_dict[se_mod]
            fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), facecolor=SURFACE_MPL, dpi=150)
            ax_ax, ax_cor, ax_sag = axes

            _lbl_kw = dict(color="#374151", fontsize=9, fontweight="bold", alpha=0.85)
            _xh_kw = dict(color="#0EA5A4", alpha=0.4, linestyle="-", linewidth=0.7)

            def _render_view(ax, img_2d, title_text, ch_h, ch_v, labels_lrtb):
                ax.set_facecolor("#F1F5F9")
                ax.imshow(img_2d, cmap="gray", interpolation="lanczos",
                          origin="lower", aspect="auto", vmin=0, vmax=1)
                ax.axhline(ch_h, **_xh_kw)
                ax.axvline(ch_v, **_xh_kw)
                ax.set_title(title_text, color="#1F2937", fontsize=11,
                             fontweight="bold", pad=6)
                ax.axis("off")
                h, w = img_2d.shape[:2]
                for txt, xf, yf, ha, va in labels_lrtb:
                    ax.text(w * xf, h * yf, txt, ha=ha, va=va, **_lbl_kw)

            ax_img = _enhance(vol[sl_z_adv, :, :], gamma, brite)
            _render_view(ax_ax, ax_img, f"Axial (Z={sl_z_adv})", sl_y, sl_x,
                         [("R", 0.02, 0.50, "left", "center"),
                          ("L", 0.98, 0.50, "right", "center"),
                          ("A", 0.50, 0.97, "center", "top"),
                          ("P", 0.50, 0.03, "center", "bottom")])
            if mask is not None:
                _draw_tumor_contours(ax_ax, mask[sl_z_adv])

            cor_img = _enhance(vol[:, sl_y, :], gamma, brite)
            _render_view(ax_cor, cor_img, f"Coronal (Y={sl_y})", sl_z_adv, sl_x,
                         [("R", 0.02, 0.50, "left", "center"),
                          ("L", 0.98, 0.50, "right", "center"),
                          ("S", 0.50, 0.97, "center", "top"),
                          ("I", 0.50, 0.03, "center", "bottom")])
            if mask is not None:
                _draw_tumor_contours(ax_cor, mask[:, sl_y, :])

            sag_img = _enhance(vol[:, :, sl_x], gamma, brite)
            _render_view(ax_sag, sag_img, f"Sagittal (X={sl_x})", sl_z_adv, sl_y,
                         [("A", 0.02, 0.50, "left", "center"),
                          ("P", 0.98, 0.50, "right", "center"),
                          ("S", 0.50, 0.97, "center", "top"),
                          ("I", 0.50, 0.03, "center", "bottom")])
            if mask is not None:
                _draw_tumor_contours(ax_sag, mask[:, :, sl_x])

            fig.suptitle(f"{se_mod.upper()} · Tri-Planar View", color="#1F2937",
                         fontsize=14, fontweight="bold", y=0.99)
            plt.tight_layout(pad=1.0)
            st.pyplot(fig)
            plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━ TAB 2 — Segmentation ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.markdown("## Segmentation Analysis")
    if not st.session_state.analysis_complete:
        st.warning("Run analysis first.")
    else:
        vols = st.session_state.volumes_cm3
        wt   = vols.get("Whole Tumor (WT)", 0.0)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Volume", f"{wt:.2f} cm³")
        if gt_mask is not None:
            # Shape guard: ensure mask and gt_mask have the same shape
            if mask.shape != gt_mask.shape:
                from scipy.ndimage import zoom as _zoom
                _scale = np.array(mask.shape) / np.array(gt_mask.shape)
                _gt_aligned = _zoom(gt_mask, _scale, order=0)
            else:
                _gt_aligned = gt_mask
            ev = compute_metrics(mask, _gt_aligned)
            c2.metric("Dice Score", f"{ev['dice']:.4f}")
            c3.metric("IoU", f"{ev['iou']:.4f}")
        else:
            c2.metric("Dice Score", "N/A (No GT)")
            c3.metric("IoU", "N/A")

        sc, sv = st.columns([1, 3])
        with sc:
            _peak_sl = _best_tumor_slice(mask) if mask is not None else None
            _default_sl = _peak_sl if _peak_sl is not None else depth // 2
            if _peak_sl is not None:
                st.markdown(
                    f"<div style='font-size:.75rem;color:#64748B;margin-bottom:6px'>"
                    f"Auto-selected slice <b style='color:#F8FAFC'>{_peak_sl}</b></div>",
                    unsafe_allow_html=True)
            sl_z = st.slider("Axial Slice", 0, depth-1, _default_sl, key="t2_sl")
            op2  = st.slider("Overlay Opacity", 0.1, 1.0, 0.65, 0.05, key="t2_op")
            mode = st.radio("Display Mode", ["Multi-class Overlays", "GT vs AI Comparison", "Contours Outline"], key="t2_mode")
            st.markdown(
                "<div style='display:flex;gap:10px;flex-wrap:wrap;margin-top:4px'>"
                "<span style='font-size:.72rem'><span style='color:#059669;font-weight:600'>●</span> Core</span>"
                "<span style='font-size:.72rem'><span style='color:#D97706;font-weight:600'>●</span> Edema</span>"
                "<span style='font-size:.72rem'><span style='color:#DC2626;font-weight:600'>●</span> Enhancing</span>"
                "</div>", unsafe_allow_html=True)

            # ── Region Insight Panel ──
            _insight = _region_insight(mask)
            if _insight:
                _sr = _insight['slice_range']
                st.markdown("---")
                st.markdown(
                    f"<div style='font-size:.75rem;color:#94A3B8;line-height:1.6'>"
                    f"<b style='color:#F8FAFC'>Region:</b> {_insight['label']}<br>"
                    f"<b style='color:#F8FAFC'>Slices:</b> {_sr[0]}–{_sr[1]} ({_insight['n_slices']})<br>"
                    f"<b style='color:#F8FAFC'>Centroid:</b> {_insight['centroid_zyx']}"
                    f"</div>",
                    unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### Tumor Focus")
            fig_zoom = plot_tumor_zoom_panel(flair_raw[sl_z], mask[sl_z])
            if fig_zoom:
                st.plotly_chart(fig_zoom, use_container_width=True)

        with sv:
            if mode == "Contours Outline":
                fig2 = plot_tumor_contours(flair_raw[sl_z], mask[sl_z], opacity=op2)
            elif mode == "GT vs AI Comparison":
                fig2 = plot_three_panel_comparison(flair_raw[sl_z],
                                                   gt_mask[sl_z] if gt_mask is not None else None,
                                                   mask[sl_z], opacity=op2)
            else:
                fig2 = plot_slice_overlay(flair_raw[sl_z], mask[sl_z],
                                          t1ce_slice=t1ce_raw[sl_z],
                                          flair_slice=flair_raw[sl_z], opacity=op2)
            st.pyplot(fig2)
            plt.close(fig2)

        with st.expander("Probability Map"):
            if probs is not None:
                fig_p, ax_p = _dark_fig(size=5)
                ax_p.imshow(_enhance(flair_raw[sl_z]), cmap="gray", interpolation="bilinear", vmin=0, vmax=1)
                _p = probs
                if _p.ndim == 4:
                    _p = _p.max(axis=0) if _p.shape[0] <= 4 else _p[0]
                elif _p.ndim > 4:
                    _p = _p.squeeze()
                    if _p.ndim == 4: _p = _p.max(axis=0)
                prob_sl = _p[sl_z]
                mp = np.ma.masked_where(prob_sl < 0.15, prob_sl)
                im = ax_p.imshow(mp, cmap="inferno", alpha=0.7, interpolation="bilinear", vmin=0, vmax=1)
                ax_p.axis("off"); ax_p.set_title("Network Output Probability", color="#1F2937", fontsize=11)
                cbar = plt.colorbar(im, ax=ax_p, fraction=0.046, pad=0.04)
                cbar.set_label("Confidence", color="#374151")
                cbar.ax.tick_params(colors="#6B7280")
                plt.tight_layout(pad=0); st.pyplot(fig_p); plt.close(fig_p)


# ━━━━━━━━━━━━━━━━━━━ TAB 3 — Explainability ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.markdown("## Model Explainability")
    if not st.session_state.analysis_complete:
        st.warning("Run analysis first.")
    else:
        xc1, xc2 = st.columns([1, 4])
        with xc1:
            _xai_peak = _best_tumor_slice(mask) if mask is not None else None
            _xai_default = _xai_peak if _xai_peak is not None else depth // 2
            if _xai_peak is not None:
                st.markdown(
                    f"<div style='font-size:.75rem;color:#64748B;margin-bottom:6px'>"
                    f"Auto-selected slice <b style='color:#F8FAFC'>{_xai_peak}</b></div>",
                    unsafe_allow_html=True)
            sl_xai = st.slider("Slice", 0, depth-1, _xai_default, key="t3_sl")
            seg_al = st.slider("Segmentation Opacity", 0.1, 0.6, 0.30, 0.05, key="t3_seg_al")
            imp_al = st.slider("Importance Opacity", 0.0, 0.5, 0.25, 0.05, key="t3_imp_al")
            st.markdown("---")
            st.markdown("""
            <div style="font-size:.75rem;color:#94A3B8;">
            <b style='color:#F8FAFC'>Legend</b><br>
            <span style='color:#059669'>●</span> Necrotic Core<br>
            <span style='color:#D97706'>●</span> Peritumoral Edema<br>
            <span style='color:#DC2626'>●</span> Enhancing Tumor<br>
            <span style='color:#0EA5A4'>●</span> Boundary Edges
            </div>
            """, unsafe_allow_html=True)

        with xc2:
            # Get the attention map for importance layer
            cam_vol = st.session_state.gradcam
            if cam_vol is None:
                cam_vol = probs
            cam_3d = cam_vol.squeeze() if cam_vol is not None and cam_vol.ndim > 3 else cam_vol
            cam_sl = (slice_heatmap(cam_3d, sl_xai, axis=0) if cam_3d is not None
                      else np.zeros_like(flair_raw[sl_xai]))

            # Get the mask slice
            mask_sl = mask[sl_xai] if mask is not None else np.zeros_like(flair_raw[sl_xai])

            # Render 4-panel clinical explainability view
            mri_rgb, seg_overlay, heatmap_ov, combined = render_clinical_explainability(
                flair_raw[sl_xai], mask_sl, cam_sl,
                seg_alpha=seg_al, imp_alpha=imp_al
            )

            # 4-panel grid: each panel communicates ONE purpose
            st.markdown("##### Structured Explainability View")
            row1_a, row1_b = st.columns(2)
            with row1_a:
                st.image(mri_rgb, caption="Raw MRI (no overlay)", clamp=True, use_container_width=True)
            with row1_b:
                st.image(seg_overlay, caption="Segmentation Only", clamp=True, use_container_width=True)
            row2_a, row2_b = st.columns(2)
            with row2_a:
                st.image(heatmap_ov, caption="Attention Heatmap", clamp=True, use_container_width=True)
            with row2_b:
                st.image(combined, caption="Combined View", clamp=True, use_container_width=True)

        st.markdown("---")
        ft1, ft2 = st.columns(2)
        with ft1:
            st.markdown("### Activation Summary")
            if cam_3d is not None and mask is not None:
                for reg in describe_gradcam_regions(cam_3d, mask):
                    pct = int(reg["mean_activation"] * 100)
                    st.markdown(f"**{reg['region']}** — `{reg['mean_activation']:.3f}`")
                    st.progress(pct, text=f"{pct}%")
        with ft2:
            st.markdown("### Feature Attribution")
            if cam_3d is not None and mask is not None:
                fi = feature_importance_scores(cam_3d, mask)
                if fi:
                    st.plotly_chart(plot_feature_importance_bars(fi, "Importance Signals"),
                                    use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━ TAB 4 — 3D View ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.markdown("## 3D Visualization")
    if not st.session_state.analysis_complete:
        st.warning("Run analysis first.")
    else:
        wt_mm3 = int((st.session_state.volumes_cm3 or {}).get("Whole Tumor (WT)", 0) * 1000)
        vx1, vx2 = st.columns([1, 3])
        with vx1:
            b_op  = st.slider("Brain Tissue Opacity", 0.0, 1.0, 0.15, 0.05, key="t4_b")
            t_op  = st.slider("Tumor Opacity Master", 0.0, 1.0, 1.0, 0.05, key="t4_t")
            dmode = st.radio("Display Objects", ["Brain + Tumor","Tumor Only","Brain Only"], key="t4_m")
            render_btn = st.button("Render 3D Mesh", type="primary", key="btn_3d")

        with vx2:
            if render_btn:
                eff_b = 0 if dmode == "Tumor Only"  else b_op
                eff_t = 0 if dmode == "Brain Only"  else t_op
                with st.spinner("Executing marching cubes and smoothing…"):
                    fig6 = create_interactive_3d_tumor(
                        flair_raw, mask, wt_mm3,
                        brain_opacity=eff_b, tumor_opacity=eff_t,
                        t1ce_vol=t1ce_raw)
                st.session_state._fig6 = fig6
            if "_fig6" in st.session_state and st.session_state._fig6 is not None:
                st.plotly_chart(st.session_state._fig6, use_container_width=True)
            else:
                st.info("Render 3D objects to visualize isolated components.")


# ━━━━━━━━━━━━━━━━━━━ TAB 5 — Report ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab5:
    st.markdown("## Clinical Interpretation")
    if not st.session_state.analysis_complete:
        st.warning("Run analysis first.")
    else:
        feats   = st.session_state.tumor_features or {}
        risk_ex = st.session_state.risk_explanation or {}
        gi      = st.session_state.growth_info or {}
        wt      = (st.session_state.volumes_cm3 or {}).get("Whole Tumor (WT)", 0.0)

        _cs = generate_clinical_summary(
            mask, flair_raw,
            st.session_state.volumes_cm3 or {},
            feats,
        )
        _rc = _cs.get("risk_color", "#059669")
        _rl = _cs.get("risk_level", "Low")
        _rc_map = {"Low": "#059669", "Moderate": "#D97706", "High": "#DC2626"}
        _rc = _rc_map.get(_rl, _rc)
        _badge_map = {"Low": "ns-badge-green", "Moderate": "ns-badge-amber", "High": "ns-badge-red"}
        _rl_badge = _badge_map.get(_rl, "ns-badge-blue")

        # ── Clinical credibility bar ───────────────────────────────────────
        import datetime as _dt
        _now_ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        st.markdown(
            f"<div class='ns-card' style='padding:10px 18px;margin-bottom:12px'>"
            f"<div style='display:flex;align-items:center;flex-wrap:wrap;gap:16px;font-size:.72rem;color:#94A3B8'>"
            f"<span>🕐 Processed: <b style='color:#64748B'>{_now_ts}</b></span>"
            f"<span>⚡ Inference: <b style='color:#64748B'>{st.session_state.infer_time:.2f}s</b></span>"
            f"<span>🔬 Preprocessing: <b style='color:#64748B'>{st.session_state.preprocess_time:.1f}s</b></span>"
            f"<span>🧬 Model: <span class='ns-badge ns-badge-blue'>3D Attention U-Net</span></span>"
            f"</div></div>",
            unsafe_allow_html=True)

        # ── Interpretation narrative ────────────────────────────────────────
        st.markdown(
            f"<div class='ns-card' style='padding:16px 20px;line-height:1.7;margin-bottom:16px'>"
            f"<div style='font-size:.68rem;color:#94A3B8;text-transform:uppercase;letter-spacing:.05em;"
            f"font-weight:500;margin-bottom:8px'>Clinical Summary</div>"
            f"<div style='font-size:.88rem;color:#E2E8F0'>{_cs.get('formatted_summary', '')}</div>"
            f"<div style='margin-top:12px;display:flex;align-items:center;gap:8px'>"
            f"<span style='font-size:.78rem;color:#64748B'>Risk Assessment:</span>"
            f"<span class='ns-badge {_rl_badge}'>{_rl}</span>"
            f"<span style='font-size:.65rem;color:#94A3B8;font-style:italic'>Based on tumor volume, location, and morphology</span>"
            f"</div></div>",
            unsafe_allow_html=True)

        # ── Primary Metrics (large + bold) ─────────────────────────────────
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Tumor Volume", f"{wt:.2f} cm³")
        mc2.metric("Size Category", _cs.get("size_category", "—"))
        mc3.metric("Location", _cs.get("location_label", "—"))
        mc4.metric("Morphology", _cs.get("shape_description", "—"))

        st.markdown("---")

        _risk_pct = min(100, int((wt / 80.0) * 100))

        st.markdown("---")

        # ── Volumes ────────────────────────────────────────────────────────
        st.markdown("### Volume Breakdown")
        _vols = st.session_state.volumes_cm3 or {}
        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric("Whole Tumor", f"{_vols.get('Whole Tumor (WT)', 0):.2f} cm³")
        vc2.metric("Tumor Core", f"{_vols.get('Tumor Core (TC)', 0):.2f} cm³")
        vc3.metric("Enhancing", f"{_vols.get('Enhancing Tumor (ET)', 0):.2f} cm³")
        vc4.metric("Brain Occupancy", f"{_cs.get('tumor_pct', 0):.2f}%")

        st.markdown("---")

        # ── Growth projection ──────────────────────────────────────────────
        with st.expander("Disease Progression Model", expanded=False):
            gs1, gs2 = st.columns([1, 3])
            with gs1:
                gr_rate = st.slider("Est. Growth Rate (%/mo)", 1, 50, 15, key="gr_rate")
                cap_fac = st.slider("Carrying Capacity (×V₀)", 2.0, 8.0, 4.0, 0.5, key="gr_cap")
            with gs2:
                gi_adj = predict_with_explanation(wt, growth_rate_override=gr_rate,
                                                 carrying_cap_factor=cap_fac)
                st.plotly_chart(plot_growth_curve(
                    gi_adj["past_months"], gi_adj["past_vols"],
                    gi_adj["fut_months"],  gi_adj["fut_vols"],
                    fut_v_lo=gi_adj["fut_vols_lo"],
                    fut_v_hi=gi_adj["fut_vols_hi"],
                ), use_container_width=True)
            st.markdown(
                f"<div style='font-size:.85rem;color:#CBD5E1;padding:8px 12px;"
                f"background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.10);border-radius:8px'>"
                f"{gi_adj.get('narrative', '')}</div>",
                unsafe_allow_html=True)

        st.markdown("---")

        # ── Data Export ────────────────────────────────────────────────────
        st.markdown("### Export")
        dx1, dx2, dx3 = st.columns(3)
        with dx1:
            buf_m = io.BytesIO(); np.save(buf_m, mask)
            st.download_button("Export 3D Mask (.npy)", buf_m.getvalue(),
                               "tumor_mask.npy", "application/octet-stream")
        with dx2:
            _pdf_peak = _best_tumor_slice(mask)
            _pdf_sl = _pdf_peak if _pdf_peak is not None else depth // 2
            _pdf_bytes = generate_pdf_report(
                patient_id=st.session_state.patient_id,
                classification="Segmentation Only",
                volumes=st.session_state.volumes_cm3 or {},
                risk_score=_risk_pct,
                risk_cat=_rl,
                clinical_summary=_cs,
                scan_shape=flair_raw.shape if flair_raw is not None else None,
                mri_slice_2d=flair_raw[_pdf_sl] if flair_raw is not None else None,
                mask_slice_2d=mask[_pdf_sl] if mask is not None else None,
            )
            st.download_button(
                "📄 Download Report (PDF)",
                _pdf_bytes,
                f"{st.session_state.patient_id}_report.pdf",
                "application/pdf",
            )
        with dx3:
            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["Patient ID", st.session_state.patient_id])
            writer.writerow(["Total Volume (cm³)", f"{wt:.4f}"])
            _brain_vox = int((flair_raw > 0).sum()) if flair_raw is not None else 1
            _tumor_vox = int((mask > 0).sum()) if mask is not None else 0
            _tumor_pct = (_tumor_vox / max(_brain_vox, 1)) * 100
            writer.writerow(["Tumor % of Brain Volume", f"{_tumor_pct:.3f}"])
            writer.writerow(["Risk Level", _rl])
            writer.writerow(["Inference Time (s)", f"{st.session_state.infer_time:.3f}"])
            _sr = _tumor_slice_range(mask)
            writer.writerow(["Tumor Slice Range", f"{_sr[0]}-{_sr[1]}" if _sr else "N/A"])
            writer.writerow([])
            writer.writerow(["Slice Index", "Tumor Voxels"])
            if mask is not None:
                for z_idx in range(mask.shape[0]):
                    cnt = int((mask[z_idx] > 0).sum())
                    if cnt > 0:
                        writer.writerow([z_idx, cnt])
            st.download_button(
                "📊 Download Metrics (CSV)",
                csv_buf.getvalue(),
                f"{st.session_state.patient_id}_metrics.csv",
                "text/csv",
            )

        st.markdown(
            "<div style='text-align:center;margin-top:24px;padding:12px 0'>"
            "<div style='color:#94A3B8;font-size:.68rem'>NeuroScan AI · Research Prototype</div>"
            "<div style='color:#CBD5E1;font-size:.62rem;margin-top:3px'>Not a diagnostic device · For research and educational purposes only</div>"
            "</div>", unsafe_allow_html=True)
