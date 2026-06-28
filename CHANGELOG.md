# Changelog

Notable changes to this project are documented here.

---

## Current State

The pipeline has evolved through three broad phases during development:

### Phase 3 — Residual Attention U-Net + Full Pipeline

The current version of the core segmentation model:

- Replaced the basic U-Net with a Residual Attention U-Net incorporating Squeeze-Excitation channel attention, GELU activation, and InstanceNorm3D
- Added Attention Gates to all decoder skip connections
- Introduced deep supervision with 3 auxiliary output heads during training
- Replaced single-component loss with a 5-component hybrid loss (Dice + Tversky + CE + Boundary + Focal)
- Added Grad-CAM++ (second-order gradient weighting) for improved explainability localisation
- Implemented Test-Time Augmentation (4-fold flip averaging in probability space)
- Added structured post-processing pipeline: confidence thresholding, CCA, morphological closing, and safety fallback
- Computed HD95 (95th-percentile Hausdorff distance) per tumour region
- Integrated Gompertz growth model for 3/6-month volume projections
- Added PCA-based growth direction estimation
- Built the Streamlit clinical dashboard with glassmorphism dark theme
- Added interactive Plotly 3D brain+tumour isosurface renderer
- Added rotating GIF generation from 3D tumour masks
- Implemented automatic Kaggle/local environment detection in `Config`
- Added backward-compatible checkpoint loading (shape-matched key mapping)
- Implemented batch processing pipeline (`generate_results.py`) producing per-patient JSON, NIfTI, and visual outputs

### Phase 2 — 3D Segmentation Experiments

- Implemented 3D Attention U-Net as the initial 3D architecture (`segmentation_3d/`)
- Extended dataset loader to handle 4-channel NIfTI multi-modal inputs
- Added fine-tuning, evaluation, and multi-variant model comparison scripts
- Added basic 3D visualisation and rotating tumour GIF generation
- First version of the Streamlit dashboard

### Phase 1 — 2D Segmentation Baseline

- Initial 2D slice-based segmentation pipeline (`segmentation_pipeline/`)
- Binary tumour detection with classification head
- Basic FLAIR MRI slice visualisation
- First Streamlit application prototype
