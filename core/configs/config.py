"""
config.py — Central configuration for the Brain Tumor AI system
================================================================
Single source of truth for all hyperparameters, paths, and constants.

Automatically detects Kaggle vs local environment:
  - Kaggle: reads from /kaggle/input, writes to /kaggle/working
  - Local:  uses project-relative paths
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field


def _is_kaggle() -> bool:
    """Detect if running inside a Kaggle notebook."""
    return os.path.exists("/kaggle/working") or "KAGGLE_DATA_PROXY_TOKEN" in os.environ


IS_KAGGLE = _is_kaggle()


@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root: str = os.getenv("BRATS_DATA", "")
    model_dir: str = os.getenv("MODEL_PATH", "")
    output_dir: str = ""
    results_dir: str = ""

    # ── Model ──────────────────────────────────────────────────────────────
    in_channels: int = 4
    num_classes: int = 4
    base_filters: int = 16 if IS_KAGGLE else 32

    # ── Data ───────────────────────────────────────────────────────────────
    modalities: list[str] = field(default_factory=lambda: ["flair", "t1", "t1ce", "t2"])
    target_size: int = 96 if IS_KAGGLE else 128
    patch_size: int = 96 if IS_KAGGLE else 128
    val_split: float = 0.125
    label_map: dict = field(default_factory=lambda: {0: 0, 1: 1, 2: 2, 4: 3})
    class_names: dict = field(default_factory=lambda: {
        0: "Background", 1: "Edema", 2: "Tumor Core", 3: "Enhancing"
    })

    # ── Sampling ───────────────────────────────────────────────────────────
    tumor_patch_ratio: float = 0.50
    boundary_patch_ratio: float = 0.30
    random_patch_ratio: float = 0.20

    # ── Training ───────────────────────────────────────────────────────────
    epochs: int = 40
    batch_size: int = 1
    lr_init: float = 1e-4
    lr_min: float = 1e-6
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    patience: int = 8
    seed: int = 42
    max_patients: int = 200

    # ── Loss weights ───────────────────────────────────────────────────────
    w_dice: float = 0.35
    w_tversky: float = 0.30
    w_ce: float = 0.20
    w_boundary: float = 0.10
    w_focal: float = 0.05

    # ── Deep supervision weights ───────────────────────────────────────────
    ds_main: float = 1.0
    ds3: float = 0.4
    ds2: float = 0.3
    ds1: float = 0.2

    # ── Post-processing ───────────────────────────────────────────────────
    min_component_size: int = 40
    morpho_closing_iters: int = 1

    # ── Visualization ─────────────────────────────────────────────────────
    save_dpi: int = 400
    upsample_factor: int = 2
    overlay_alpha: float = 0.45
    dark_bg: str = "#0a0e18"
    voxel_mm3: float = 1.0

    # ── Colours ────────────────────────────────────────────────────────────
    color_edema: str = "#2196F3"
    color_core: str = "#F44336"
    color_enhancing: str = "#FFC107"

    def __post_init__(self):
        if IS_KAGGLE:
            self._setup_kaggle()
        else:
            self._setup_local()
        # Always create writable directories
        for d in [self.model_dir, self.output_dir, self.results_dir]:
            os.makedirs(d, exist_ok=True)

    def _setup_kaggle(self):
        """Configure paths for Kaggle environment (read-only input)."""
        # ── Data root: try common Kaggle dataset mount points ──
        kaggle_candidates = [
            "/kaggle/input/datasets/nvishnu1014/dataset/MICCAI_BraTS2020_TrainingData",
            "/kaggle/input/brats2020/MICCAI_BraTS2020_TrainingData",
            "/kaggle/input/brats20-dataset-training-validation/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData",
            "/kaggle/input/brats2020-training-data/MICCAI_BraTS2020_TrainingData",
            "/kaggle/input/brats-2020/MICCAI_BraTS2020_TrainingData",
        ]
        if not self.data_root:
            for cand in kaggle_candidates:
                if os.path.isdir(cand):
                    self.data_root = cand
                    break
            if not self.data_root:
                # Fallback: search /kaggle/input
                for root_d in ["/kaggle/input"]:
                    if os.path.isdir(root_d):
                        for item in os.listdir(root_d):
                            check = os.path.join(root_d, item, "MICCAI_BraTS2020_TrainingData")
                            if os.path.isdir(check):
                                self.data_root = check
                                break
                if not self.data_root:
                    self.data_root = "/kaggle/input/brats2020/MICCAI_BraTS2020_TrainingData"

        # ── Writable outputs under /kaggle/working ──
        if not self.model_dir:
            self.model_dir = "/kaggle/working/models"
        if not self.output_dir:
            self.output_dir = "/kaggle/working/outputs"
        if not self.results_dir:
            self.results_dir = "/kaggle/working/results"

    def _setup_local(self):
        """Configure paths for local environment."""
        parent = os.path.dirname(self.project_root)
        if not self.data_root:
            self.data_root = os.path.join(parent, "MICCAI_BraTS2020_TrainingData")
        if not self.model_dir:
            self.model_dir = os.path.join(self.project_root, "outputs", "models")
        if not self.output_dir:
            self.output_dir = os.path.join(self.project_root, "outputs")
        if not self.results_dir:
            self.results_dir = os.path.join(parent, "results")

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.model_dir, "best_model.pth")

    @property
    def last_checkpoint_path(self) -> str:
        return os.path.join(self.model_dir, "last_model.pth")

    @property
    def legacy_checkpoint(self) -> str:
        """Path to the existing v2 checkpoint for backward compatibility."""
        legacy = os.path.join(
            os.path.dirname(self.project_root),
            "segmentation_pipeline", "models",
            "brain_tumor_segmentation_final.pth"
        )
        return legacy


# Singleton
CFG = Config()
