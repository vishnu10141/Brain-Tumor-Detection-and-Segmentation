import os

# ── Dynamic base path (works on any machine, not hardcoded) ──────────────────
# streamlit_app/utils/config.py → go up twice to reach project root (BraTS2020_TrainingData)
_STREAMLIT_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT       = os.path.dirname(_STREAMLIT_APP_DIR)

SEG3D_DIR    = os.path.join(PROJECT_ROOT, "segmentation_3d")
MODELS_DIR   = os.path.join(SEG3D_DIR,    "models")
OUTPUT_ROOT  = os.path.join(SEG3D_DIR,    "outputs")

# ── Model paths ──────────────────────────────────────────────────────────────
# Primary model (refined — Dice ≈ 0.87)
SEGMENTATION_MODEL_PATH = os.path.join(MODELS_DIR, "attention_unet_3d_refined.pth")
# Fine-tuned model (created by finetune_3d_model.py — used for comparison)
FINETUNED_MODEL_PATH    = os.path.join(MODELS_DIR, "attention_unet_3d_final.pth")

# ── Output subdirectories ─────────────────────────────────────────────────────
DIR_OVERLAY   = os.path.join(OUTPUT_ROOT, "brain_overlay")
DIR_PREDS     = os.path.join(OUTPUT_ROOT, "predictions_refined")
DIR_3D        = os.path.join(OUTPUT_ROOT, "3d_visualizations")
DIR_METRICS   = os.path.join(OUTPUT_ROOT, "volume_metrics")
DIR_COMPARE   = os.path.join(OUTPUT_ROOT, "comparisons")
DIR_HEATMAPS  = os.path.join(OUTPUT_ROOT, "heatmaps")

for _d in [DIR_OVERLAY, DIR_PREDS, DIR_3D, DIR_METRICS, DIR_COMPARE, DIR_HEATMAPS]:
    os.makedirs(_d, exist_ok=True)

# ── MRI ───────────────────────────────────────────────────────────────────────
MODALITIES  = ["flair", "t1", "t1ce", "t2"]   # order MUST match model training config
TARGET_SIZE = 128                              # must match brain_tumor_ai CFG.target_size
VOXEL_MM3   = 10.09                            # voxel volume in mm³ at TARGET_SIZE=96
