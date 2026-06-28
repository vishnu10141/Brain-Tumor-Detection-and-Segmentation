<div align="center">

<h1>🧠 Brain Tumor Detection & Segmentation</h1>

<p><strong>An end-to-end deep learning system for multi-class brain tumor segmentation, volumetric analysis, Grad-CAM++ explainability, and tumor progression forecasting — trained on BraTS 2020.</strong></p>

<br/>

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/YOUR_USERNAME/Brain-Tumor-Detection-and-Segmentation?style=for-the-badge&color=brightgreen)](https://github.com/YOUR_USERNAME/Brain-Tumor-Detection-and-Segmentation/commits/main)
[![Repo Size](https://img.shields.io/github/repo-size/YOUR_USERNAME/Brain-Tumor-Detection-and-Segmentation?style=for-the-badge&color=informational)](https://github.com/YOUR_USERNAME/Brain-Tumor-Detection-and-Segmentation)
[![Stars](https://img.shields.io/github/stars/YOUR_USERNAME/Brain-Tumor-Detection-and-Segmentation?style=for-the-badge&color=gold)](https://github.com/YOUR_USERNAME/Brain-Tumor-Detection-and-Segmentation/stargazers)

<br/>

<img src="assets/demo/tumor_rotation_009.gif" width="900" alt="3D Tumor Visualization"/>

<br/><br/>

> ⚠️ **Research project.** This system is intended for educational and research purposes only. It is not validated for clinical use and must not inform medical decisions.

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Workflow](#-system-workflow)
- [Architecture](#-architecture)
- [Dashboard Showcase](#-dashboard-showcase)
- [Demo Video](#-demo-video)
- [Model Pipeline](#-model-pipeline)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Repository Structure](#-repository-structure)
- [Technologies](#-technologies)
- [Future Improvements](#-future-improvements)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 🔍 Overview

Brain tumor segmentation from multi-modal MRI is one of the most technically demanding tasks in medical image analysis. Tumors are heterogeneous in shape, size, and appearance across patients, and the relevant sub-regions — peritumoral edema, necrotic core, and enhancing tissue — each require independent delineation for treatment planning.

This repository implements a complete brain tumor analysis pipeline trained on the **BraTS 2020** benchmark dataset. Given four MRI modalities (FLAIR, T1, T1CE, T2) in NIfTI format, the system:

1. **Segments** three tumor sub-regions in 3D using a Residual Attention U-Net
2. **Quantifies** tumor volumes, spatial extent, and boundary metrics per sub-region
3. **Explains** predictions via Grad-CAM++ attention heatmaps overlaid on MRI
4. **Projects** future tumor volume using the Gompertz mathematical growth model
5. **Visualizes** results interactively — segmentation overlays, 3D isosurfaces, and a full Streamlit dashboard

The goal is to demonstrate how modern deep learning techniques can be assembled into a coherent, interpretable medical imaging workflow — from raw NIfTI files to a clinician-readable report.

---

## ✨ Key Features

| Feature | Details |
|---|---|
| 🏗️ **3D Residual Attention U-Net** | SE channel attention, GELU activation, InstanceNorm3D, attention gates on all skip connections |
| 🎯 **Multi-modal Input** | 4 MRI modalities: FLAIR · T1 · T1CE · T2 — processed to canonical RAS orientation |
| 🏷️ **4-Class Segmentation** | Background · Peritumoral Edema · Tumor Core · Enhancing Tumor |
| 📉 **Hybrid Loss** | Dice + Tversky(α=0.3,β=0.7) + CE + Boundary + Focal — 5 components with tuned weights |
| 🔁 **Deep Supervision** | 3 auxiliary decoder heads trained simultaneously with weighted loss combination |
| ⚡ **Test-Time Augmentation** | 4-fold axis-flip averaging in softmax probability space for more stable predictions |
| 🔬 **Grad-CAM++** | Second-order gradient XAI targeting the bottleneck layer with clinical overlay rendering |
| 📏 **Full Metrics Suite** | Dice · IoU · Precision · Recall · HD95 per region (Whole Tumor / Core / Enhancing) |
| 📈 **Gompertz Growth Model** | Mathematical 3- and 6-month tumor volume projection with growth direction via PCA |
| 🌐 **Interactive 3D Viewer** | Plotly isosurface — brain surface + per-region tumor meshes, rendered as self-contained HTML |
| 🖥️ **Streamlit Dashboard** | Dark-themed clinical UI with per-patient metrics, visualizations, and PDF report export |
| ☁️ **Dual Environment Support** | Automatic Kaggle / local path detection and configuration |

---

## 🔄 System Workflow

```mermaid
flowchart TD
    A[🗂️ BraTS 2020 NIfTI Files\nFLAIR · T1 · T1CE · T2] --> B

    B[🔧 Preprocessing\nRAS canonicalization · z-score normalization\nResize to 128³ · Patch extraction] --> C

    C[🧠 3D Residual Attention U-Net\nEncoder → Bottleneck → Decoder\nSE blocks · Attention Gates · Deep Supervision] --> D

    D[🎯 Segmentation Mask\nBackground · Edema · Core · Enhancing] --> E

    E[🔩 Post-Processing\nConfidence threshold · Connected component analysis\nMorphological closing · Safety fallback] --> F

    F --> G[🔍 Grad-CAM++\nBottleneck activation gradients\nClinical 3-panel overlay]
    F --> H[📏 Volumetric Analytics\nVolumes mm³/cm³ · Dice · IoU\nHD95 · Centroid · Max diameter]
    F --> I[📈 Growth Forecasting\nGompertz model\n3 and 6-month projections]
    F --> J[🌐 3D Visualization\nPlotly isosurface\nBrain surface + tumor regions]

    G --> K[🖥️ Streamlit Dashboard\nPer-patient report · PDF export\nInteractive 3D viewer]
    H --> K
    I --> K
    J --> K
```

---

## 🏗️ Architecture

The core segmentation model is a **3D Residual Attention U-Net** — a volumetric encoder-decoder with residual blocks, channel attention, and soft spatial attention on skip connections.

```
Input: (B, 4, 128, 128, 128)   ← 4 MRI modalities

┌─────────────────────────────────────────────────────────────────┐
│ ENCODER                                                         │
│   DownBlock  →  ResBlock3D(4  → 32)   + MaxPool3d              │
│   DownBlock  →  ResBlock3D(32 → 64)   + MaxPool3d              │
│   DownBlock  →  ResBlock3D(64 → 128)  + MaxPool3d              │
│   DownBlock  →  ResBlock3D(128→ 256)  + MaxPool3d              │
├─────────────────────────────────────────────────────────────────┤
│ BOTTLENECK                                                      │
│   ResBlock3D(256 → 512)                                         │
├─────────────────────────────────────────────────────────────────┤
│ DECODER                                                         │
│   UpBlock  →  ConvTranspose3d + AttentionGate3D + ResBlock3D   │
│              (512 → 256)                                        │
│   UpBlock  →  ConvTranspose3d + AttentionGate3D + ResBlock3D   │
│              (256 → 128)  ───────────────────── DS aux head    │
│   UpBlock  →  ConvTranspose3d + AttentionGate3D + ResBlock3D   │
│              (128 → 64)   ───────────────────── DS aux head    │
│   UpBlock  →  ConvTranspose3d + AttentionGate3D + ResBlock3D   │
│              (64  → 32)   ───────────────────── DS aux head    │
├─────────────────────────────────────────────────────────────────┤
│ OUTPUT                                                          │
│   Conv3d(32 → 4) + Softmax                                      │
│   Training: (main, ds3, ds2, ds1) — 4 softmax tensors          │
│   Inference: (B, 4, 128, 128, 128) — class probabilities        │
└─────────────────────────────────────────────────────────────────┘
```

**Building blocks:**

<details>
<summary><strong>SEBlock3D — Channel Attention</strong></summary>

```python
# Global avg-pool → FC(channels, channels//4) → GELU → FC → Sigmoid
# Output: per-channel scalar weights applied multiplicatively
pool → fc → sigmoid → x * w
```
</details>

<details>
<summary><strong>ResBlock3D — Residual Convolution</strong></summary>

```python
# Conv3D → InstanceNorm3D → GELU → Conv3D → InstanceNorm3D → SEBlock3D → residual add → GELU
# 1×1 projection if in_ch ≠ out_ch
```
</details>

<details>
<summary><strong>AttentionGate3D — Soft Spatial Attention</strong></summary>

```python
# Additive attention: W_g(decoder_signal) + W_x(skip_feature) → GELU → W_psi → Sigmoid
# Output: skip_feature weighted by spatial attention mask α ∈ [0,1]
```
</details>

<details>
<summary><strong>Loss Function</strong></summary>

```
L_total = 1.0 × L_main  +  0.4 × L_ds3  +  0.3 × L_ds2  +  0.2 × L_ds1

L_hybrid = 0.35 × Dice
         + 0.30 × Tversky(α=0.3, β=0.7)
         + 0.20 × CrossEntropy
         + 0.10 × Boundary (signed distance transform)
         + 0.05 × Focal(γ=2.0)
```

Tversky with `β=0.7` penalises false negatives more than false positives — designed to improve sensitivity on small enhancing tumor regions.
</details>

---

## 🖼️ Dashboard Showcase

### Clinical Dashboard

<div align="center">
<img src="assets/screenshots/gradcam/clinical_panel.png" width="900" alt="Clinical Dashboard Panel"/>
<br/><em>Clinical analysis dashboard — per-patient metrics, segmentation scores, and visualization tabs</em>
</div>

<br/>

<div align="center">
<img src="assets/screenshots/gradcam/ai_diagnosis_summary.png" width="900" alt="AI Diagnosis Summary"/>
<br/><em>AI diagnosis summary view with tumor metrics and volumetric breakdown</em>
</div>

<br/>

<div align="center">
<img src="assets/screenshots/training_plots/interface.png" width="900" alt="Streamlit Interface"/>
<br/><em>Full Streamlit interface — live inference, classification, and segmentation modules</em>
</div>

---

### Segmentation & MRI Comparisons

<div align="center">
<img src="assets/screenshots/comparisions/comparison_001.png" width="900" alt="Multi-modality Comparison"/>
<br/><em>Multi-modality MRI panel — FLAIR · T1 · T1CE · T2 with ground truth vs. predicted segmentation overlay</em>
</div>

<br/>

<div align="center">
<img src="assets/screenshots/comparisions/comparison_002.png" width="900" alt="Segmentation Comparison"/>
<br/><em>Ground truth vs. model prediction comparison — axial slices across multiple patients</em>
</div>

<br/>

<div align="center">

| Axial z=45 | Axial z=48 | Axial z=55 |
|:---:|:---:|:---:|
| <img src="assets/screenshots/comparisions/comparison_z45.png" width="260" alt="Axial z45"/> | <img src="assets/screenshots/comparisions/comparison_z48.png" width="260" alt="Axial z48"/> | <img src="assets/screenshots/comparisions/comparison_z55.png" width="260" alt="Axial z55"/> |

*Per-slice segmentation output — Edema (blue) · Tumor Core (red) · Enhancing Tumor (yellow)*

</div>

---

### Grad-CAM++ Explainability

<div align="center">
<img src="assets/screenshots/gradcam/gradcam_heatmap.png" width="900" alt="Grad-CAM++ Clinical Overlay"/>
<br/><em>Grad-CAM++ clinical explainability — Original MRI | Segmentation Overlay | Attention Heatmap</em>
</div>

<br/>

<div align="center">

| Grad-CAM z=48 | Attention Map z=48 | XAI Overlay z=48 |
|:---:|:---:|:---:|
| <img src="assets/screenshots/gradcam/grad-cam_z48.png" width="260" alt="GradCAM z48"/> | <img src="assets/screenshots/gradcam/gradcam_attention_z48.png" width="260" alt="Attention z48"/> | <img src="assets/screenshots/gradcam/xai_z48.png" width="260" alt="XAI z48"/> |

</div>

<br/>

<div align="center">

| Confidence Map | Uncertainty Map | Tumor Focus Overlay |
|:---:|:---:|:---:|
| <img src="assets/screenshots/gradcam/confidence_map.png" width="260" alt="Confidence Map"/> | <img src="assets/screenshots/gradcam/uncertainty_map.png" width="260" alt="Uncertainty Map"/> | <img src="assets/screenshots/gradcam/tumor_focus_overlay.png" width="260" alt="Tumor Focus Overlay"/> |

*Left: Softmax confidence (max class probability) · Centre: Prediction uncertainty · Right: Tumor focus with boundary contours*

</div>

---

### Training Plots & Metrics

<div align="center">
<img src="assets/screenshots/training_plots/training_curves.png" width="900" alt="Training Curves"/>
<br/><em>Training curves — Loss · Dice (WT/TC/ET) · Mean Dice · Learning rate over epochs</em>
</div>

<br/>

<div align="center">

| Fine-tune Curves | Ensemble Audit | Tumor Volume Distribution |
|:---:|:---:|:---:|
| <img src="assets/screenshots/training_plots/training_curves_finetune.png" width="260" alt="Finetune Curves"/> | <img src="assets/screenshots/training_plots/audit_v3_ensemble.png" width="260" alt="Ensemble Audit"/> | <img src="assets/screenshots/training_plots/tumor_volume_distribution.png" width="260" alt="Volume Distribution"/> |

</div>

<br/>

<div align="center">

| Tumor Metrics Panel | Tumor Location Map |
|:---:|:---:|
| <img src="assets/screenshots/training_plots/tumor_metrics_panel.png" width="420" alt="Metrics Panel"/> | <img src="assets/screenshots/training_plots/tumor_location_map.png" width="420" alt="Location Map"/> |

*Left: Per-patient volumetric metric breakdown · Right: Spatial distribution of tumor centroids across patients*

</div>

---

### 3D Visualization

<div align="center">
<img src="assets/screenshots/3d_visualization/tumor_surface_001.png" width="900" alt="3D Tumor Surface"/>
<br/><em>3D isosurface rendering — semi-transparent brain mesh with per-region tumor surfaces</em>
</div>

<br/>

<div align="center">
<img src="assets/screenshots/3d_visualization/tumor_multiview.png" width="900" alt="3D Multiview"/>
<br/><em>Axial · Coronal · Sagittal multiview projection of the 3D segmentation mask</em>
</div>

<br/>

<div align="center">

| Rotation — Sample A | Rotation — Sample B | Rotation — Sample C |
|:---:|:---:|:---:|
| <img src="assets/demo/tumor_rotation_001.gif" width="250" alt="Tumor Rotation 1"/> | <img src="assets/demo/tumor_rotation_009.gif" width="250" alt="Tumor Rotation 9"/> | <img src="assets/demo/tumor_rotation_020.gif" width="250" alt="Tumor Rotation 20"/> |

*360° animated tumor rotation — generated from volumetric segmentation masks*

</div>

---

## 🎬 Demo Video

Two full screen recordings of the Streamlit dashboard in action are available in the repository:

| Recording | Description | Size |
|---|---|---|
| [`SCREEN_REC_1.mp4`](assets/screen_recordings/SCREEN_REC_1.mp4) | Dashboard walkthrough — metrics, segmentation, and 3D viewer | ~61 MB |
| [`SCREEN_REC_2.mp4`](assets/screen_recordings/SCREEN_REC_2.mp4) | Full pipeline — inference, Grad-CAM++, growth forecasting, PDF report | ~119 MB |

> GitHub does not embed `.mp4` files inline. Download the files to view locally, or use the Streamlit app directly following the [Installation](#-installation) instructions.

---

## ⚙️ Model Pipeline

### 1 — Data Preprocessing

```
NIfTI Load  →  nib.as_closest_canonical()  →  RAS orientation
            →  Voxel spacing from header
            →  Clip intensity to [p0.5, p99.5]  →  z-score normalise within brain mask
            →  Resize to (128, 128, 128) via trilinear interpolation
            →  Stack: (1, 4, 128, 128, 128) tensor
```

**Patch sampling during training:**
- 50% tumor-centred patches  
- 30% tumor-boundary patches  
- 20% random patches

**BraTS 2020 label remapping:**

| BraTS Label | Description | Model Class |
|---|---|---|
| 0 | Background | 0 — Background |
| 1 | NCR/NET | 1 — Peritumoral Edema |
| 2 | Peritumoral Edema | 1 — Peritumoral Edema |
| 4 | Enhancing Tumor | 3 — Enhancing Tumor |

### 2 — Training

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 1e-4 → 1e-6 (Cosine Annealing) |
| Weight decay | 1e-5 |
| Gradient clipping | 1.0 |
| Batch size | 1 |
| AMP | Enabled on CUDA |
| Early stopping | patience = 8 epochs |
| Seed | 42 |

### 3 — Inference & Post-Processing

```
Forward pass (eval mode)
    │
    ├─ TTA enabled:
    │    Original + Flip(depth) + Flip(height) + Flip(width)
    │    → 4 softmax probability maps
    │    → Average in probability space
    │    → Reverse augmentation on each before averaging
    │
    └─ TTA disabled: single forward pass

→ Gaussian probability smoothing (σ = 0.5) per class channel
→ Confidence threshold: suppress voxels where max_softmax < 0.30
→ Argmax decoding → class mask
→ Connected component analysis: remove components < 40 voxels
→ Morphological closing (1 iteration)
→ Safety fallback: restore raw mask if post-processing removes all tumor
```

### 4 — Analytics

- **Volumes** — per-class voxel count × voxel spacing → mm³ / cm³
- **Spatial** — bounding box, centroid (x, y, z), max Euclidean diameter, hemisphere detection
- **Dice / IoU / Precision / Recall / HD95** — computed against ground truth when available
- **HD95** — 95th-percentile Hausdorff distance using surface voxels (subsampled to 2000 pts)

### 5 — Grad-CAM++

Both standard Grad-CAM and Grad-CAM++ are implemented, targeting the bottleneck layer.

**Grad-CAM++ weight formula:**
```
α_k = grad²  /  (2·grad² + Σ(A·grad³) + ε)
w_k = Σ α_k · ReLU(grad)
CAM = ReLU( Σ w_k · A_k )   →   resize to input shape   →   normalise [0, 1]
```

The `render_clinical_overlay()` function produces a 3-panel figure:
1. **Original FLAIR MRI** — best axial slice by tumor coverage
2. **Segmentation overlay** — Core=green · Edema=yellow · Enhancing=red
3. **Grad-CAM++ heatmap** — inferno colormap, masked and thresholded to tumor region + Canny edge contours

### 6 — Gompertz Growth Forecasting

```
V(t) = V_max · exp(−b · exp(−c · t))

V_max  = max(4 × V₀, V₀ + 5000)   ← estimated carrying capacity
b      = ln(V_max / V₀)
c      = 0.15   ← growth rate (per month)
t      = time in months

Outputs: 3-month and 6-month projected volumes with % increase
Growth direction: PCA on tumor voxel coordinates → unit vector + elongation ratio
```

---

## 📊 Results

> The table below is a placeholder. Train the model and run `generate_results.py` to produce a `summary.json` containing real aggregate metrics. Populate the table from that file.

| Region | Dice Score | IoU | Precision | Recall | HD95 (mm) |
|---|---|---|---|---|---|
| Whole Tumor (WT) | — | — | — | — | — |
| Tumor Core (TC) | — | — | — | — | — |
| Enhancing Tumor (ET) | — | — | — | — | — |

| Parameter | Value |
|---|---|
| Dataset | BraTS 2020 (MICCAI) |
| Val split | 12.5% |
| Patch size | 128³ voxels |
| Max patients | 200 |
| Epochs (max) | 40 + early stopping |
| Training hardware | CUDA GPU / CPU fallback |

> Metrics are computed on the validation split using `core/analytics/tumor_metrics.py`. To report results on the official BraTS test set, submission to the BraTS evaluation server is required.

---

## ⚙️ Installation

**Prerequisites:** Python 3.9+, CUDA-capable GPU recommended (CPU works but is slow for training)

```bash
# 1. Clone the repository
git clone https://github.com/vishnu10141/Brain-Tumor-Detection-and-Segmentation.git
cd Brain-Tumor-Detection-and-Segmentation

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install all dependencies
pip install -r requirements.txt

# 4. (Optional) Set data and model paths via environment variables
export BRATS_DATA=/path/to/MICCAI_BraTS2020_TrainingData
export MODEL_PATH=/path/to/models
```

**Dataset:** BraTS 2020 training data is freely available on [Kaggle](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data). Download and extract before running.

---

## 🎯 Usage

### Train the Segmentation Model

```bash
# Basic training — uses Config defaults
python core/training/train.py

# With custom parameters
python core/training/train.py \
  --epochs 40 \
  --max_patients 200 \
  --data_root /path/to/MICCAI_BraTS2020_TrainingData
```

### Run Batch Inference & Generate All Outputs

```bash
# Process 20 patients — creates final_results/ directory
python core/generate_results.py --num_patients 20

# Full options
python core/generate_results.py \
  --num_patients 20 \
  --output_dir results/ \
  --data_root /path/to/BraTS2020 \
  --checkpoint /path/to/best_model.pth \
  --no_tta          # disable test-time augmentation
```

Each patient folder in `final_results/` will contain:

```
patient_001/
  ├── prediction.nii              ← NIfTI segmentation mask
  ├── overlay_slices.png          ← FLAIR + tumor overlay
  ├── comparison_panel.png        ← 4-modality + GT vs. prediction
  ├── clinical_explainability.png ← Grad-CAM++ 3-panel figure
  ├── 3d_brain_tumor.html         ← Interactive Plotly 3D viewer
  ├── growth_prediction.png       ← Gompertz growth curve
  ├── tumor_report.txt            ← Structured clinical report
  └── tumor_metrics.json          ← All metrics (volumes, Dice, HD95, growth)
```

### Run Single-Patient Inference (CLI)

```bash
python core/inference/predict.py \
  --patient_dir /path/to/BraTS20_Training_001 \
  --checkpoint /path/to/best_model.pth
```

### Launch the Pre-Computed Results Dashboard

```bash
# Fast viewer — reads final_results/ directory, no live inference
streamlit run core/app.py
```

### Launch the Full Streamlit Application

```bash
# Live inference, classification, Grad-CAM, PDF reports
cd streamlit_app
streamlit run app.py
```

---

## 📁 Repository Structure

```
Brain-Tumor-Detection-and-Segmentation/
│
├── core/                              # Main Python package (brain_tumor_ai)
│   ├── __init__.py                    # Package init — version string
│   ├── app.py                         # Pre-computed results dashboard (Streamlit)
│   ├── generate_results.py            # Batch pipeline — processes N patients
│   ├── generate_sample.py             # Synthetic sample data generator
│   ├── kaggle_train.py                # Kaggle notebook entry point
│   ├── requirements.txt               # Core module dependencies
│   │
│   ├── configs/
│   │   └── config.py                  # Central config — auto Kaggle/local detection
│   │
│   ├── models/
│   │   └── residual_attention_unet_v3_2.py  # Full architecture definition
│   │
│   ├── training/
│   │   ├── train.py                   # Training loop — AMP, AdamW, CosineAnnealing
│   │   ├── losses.py                  # Hybrid loss — 5 components + deep supervision
│   │   └── dataset.py                 # BraTS2020 loader, patch sampling, augmentation
│   │
│   ├── inference/
│   │   ├── predict.py                 # TTA inference, probability smoothing, safety fallback
│   │   └── postprocess.py             # CCA + morphological post-processing
│   │
│   ├── analytics/
│   │   ├── tumor_metrics.py           # Volumes, bbox, centroid, Dice, IoU, HD95
│   │   ├── growth_prediction.py       # Gompertz growth model
│   │   └── growth_simulation.py       # PCA growth direction estimation
│   │
│   ├── visualization/
│   │   ├── overlays.py                # MRI + segmentation overlay rendering
│   │   ├── explainability.py          # GradCAM3D and GradCAMPP3D
│   │   ├── comparison_panel.py        # Multi-modality comparison figures
│   │   ├── render_3d_interactive.py   # Plotly isosurface renderer
│   │   ├── render_3d.py               # Matplotlib 3D surface plots
│   │   └── slice_viewer.py            # Axial/coronal/sagittal viewer
│   │
│   └── dashboard/
│       └── app.py                     # Dashboard module
│
├── models/                            # Standalone architecture file (backward compat)
│   └── residual_attention_unet_v3_2.py
│
├── segmentation_pipeline/             # 2D segmentation experiments (earlier phase)
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── losses.py
│   ├── predict_tumor.py
│   └── generate_visualizations.py
│
├── segmentation_3d/                   # 3D segmentation experiments and utilities
│   ├── attention_unet_3d.py
│   ├── train_3d_model.py
│   ├── finetune_3d_model.py
│   ├── evaluate_3d_models.py
│   ├── visualize_3d_tumor.py
│   └── generate_3d_visualizations.py
│
├── streamlit_app/                     # Full Streamlit clinical application
│   ├── app.py                         # Main app — live inference + PDF reports
│   ├── requirements.txt
│   ├── modules/                       # Feature UI modules
│   │   ├── classification.py
│   │   ├── segmentation.py
│   │   ├── explainability.py
│   │   ├── visualization.py
│   │   ├── clinical_summary.py
│   │   ├── report_generator.py
│   │   ├── risk.py
│   │   └── progression.py
│   └── utils/
│       ├── config.py
│       ├── data_loader.py
│       └── metrics.py
│
├── assets/
│   ├── architecture/                  # Architecture reference files
│   ├── demo/                          # Rotating tumor GIFs (30 samples)
│   ├── screen_recordings/             # Full dashboard screen recordings (.mp4)
│   └── screenshots/
│       ├── 3d_visualization/          # 3D surface renders and multiview plots
│       ├── comparisions/              # GT vs. prediction comparison panels
│       ├── gradcam/                   # Grad-CAM++ overlays, confidence maps, dashboard
│       └── training_plots/            # Training curves, metrics, audit plots
│
├── README.md
├── requirements.txt                   # Unified project dependencies
├── .gitignore
├── LICENSE
├── CONTRIBUTING.md
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
└── .github/
    ├── ISSUE_TEMPLATE/
    │   ├── bug_report.md
    │   └── feature_request.md
    └── PULL_REQUEST_TEMPLATE.md
```

---

## 🛠️ Technologies

| Category | Technology |
|---|---|
| **Language** | Python 3.9+ |
| **Deep Learning** | PyTorch 2.0+ |
| **Medical Imaging** | nibabel, scikit-image, OpenCV |
| **Scientific Computing** | NumPy, SciPy, pandas |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Dashboard** | Streamlit |
| **Report Generation** | ReportLab |
| **Static Image Export** | Kaleido |
| **Animation** | imageio |
| **Dataset** | BraTS 2020 (MICCAI) |

---

## 🔮 Potential Future Improvements

- [ ] **Swin-UNETR backbone** — replace CNN encoder with a Swin Transformer for improved long-range context modelling
- [ ] **Monte Carlo Dropout** — enable at inference time for epistemic uncertainty quantification
- [ ] **Model weights distribution** — upload to Hugging Face Hub with a `download_weights.py` helper
- [ ] **Unit tests** — smoke tests for preprocessing, metrics, and post-processing modules
- [ ] **ONNX export** — portable inference without a PyTorch installation
- [ ] **Docker container** — reproducible environment packaging
- [ ] **Multi-GPU training** — PyTorch DistributedDataParallel support
- [ ] **Longitudinal analysis** — change detection across serial scan timepoints
- [ ] **Multi-dataset evaluation** — BraTS 2021, BraTS 2023

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

**Medical Disclaimer:** This software is developed for research and educational purposes only. It has not been validated against clinical diagnostic standards and must not be used to make medical decisions about real patients. Always consult a qualified medical professional.

---

## 🙏 Acknowledgements

- [BraTS 2020 Challenge](https://www.med.upenn.edu/cbica/brats2020/) — Bakas et al. (2017, 2018, 2019) for the benchmark dataset
- [PyTorch](https://pytorch.org/) — deep learning framework
- [Plotly](https://plotly.com/) — interactive 3D visualization
- [Streamlit](https://streamlit.io/) — dashboard framework
- [nibabel](https://nipy.org/nibabel/) — NIfTI I/O
- Chattopadhyay et al., *"Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks"*, WACV 2018

---

<div align="center">

**If you found this project useful, consider giving it a ⭐**

*Built with PyTorch and a lot of gradient backpropagation*

</div>
