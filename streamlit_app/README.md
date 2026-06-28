# AI Clinical Diagnostic Workflow Dashboard

This unified Streamlit application integrates all machine learning modules developed for the BraTS2020 diagnostic system.

## Modules Implemented:
1. **Automated 3D Segmentation:** Attention U-Net masking.
2. **Pathology Classification System.**
3. **Biological Growth Prediction:** Extrapolating forward tumor mass projections over 6 months via mathematical/LSTM frameworks.
4. **Clinical Risk Dashboard:** Interactive gauge readouts based on composite clinical severity calculations.
5. **PDF Radiologist Reporting.**

## Local Execution Instructions

Ensure you have generated models from the main pipeline first.

1. Navigate to this directory.
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Boot the interactive medical server natively:
   ```bash
   streamlit run app.py
   ```
