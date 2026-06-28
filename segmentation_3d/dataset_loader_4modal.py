"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : dataset_loader_4modal.py
  Purpose: Multi-modal BraTS 2020 dataset loader (4 MRI channels)
===========================================================================

  Loads all 4 MRI modalities (flair, t1, t1ce, t2) + segmentation mask.
  Stacks them into a (4, D, H, W) tensor.
  Normalises each modality independently with z-score.
  Resizes volumes to a configurable target shape (default 128x128x128).

  Usage
  -----
    from dataset_loader_4modal import BraTS3DDataset, get_dataloaders
    train_loader, val_loader = get_dataloaders(data_root, target_size=128)
===========================================================================
"""

import os
import glob
import sys
import random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import zoom

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODALITIES  = ["flair", "t1", "t1ce", "t2"]
TARGET_SIZE = 128      # resized cube: 128 x 128 x 128
VAL_SPLIT   = 0.15    # 15 % of patients held-out for validation
SEED        = 42


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def zscore_normalise(volume: np.ndarray) -> np.ndarray:
    """
    Z-score normalisation over non-zero brain voxels.
    Brain mask = voxels > 0 in the given modality.
    """
    brain_mask = volume > 0
    if brain_mask.sum() == 0:
        return volume.astype(np.float32)
    mean = volume[brain_mask].mean()
    std  = volume[brain_mask].std()
    if std < 1e-8:
        std = 1.0
    norm = (volume - mean) / std
    # Zero out background so padding is neutral
    norm[~brain_mask] = 0.0
    return norm.astype(np.float32)


def resize_volume(volume: np.ndarray, target: int) -> np.ndarray:
    """
    Resize a 3-D volume to (target, target, target) using spline interpolation.
    """
    d, h, w = volume.shape
    factors = (target / d, target / h, target / w)
    resized = zoom(volume, factors, order=1)   # bilinear (order=1)
    return resized.astype(np.float32)


def resize_mask(mask: np.ndarray, target: int) -> np.ndarray:
    """
    Resize a binary/label mask with nearest-neighbour interpolation.
    """
    d, h, w = mask.shape
    factors = (target / d, target / h, target / w)
    resized = zoom(mask, factors, order=0)     # nearest neighbour
    return (resized > 0).astype(np.float32)


def validate_patient_dir(patient_dir: str) -> bool:
    """
    Return True only when *all* required files are present in patient_dir:
        *_flair.nii, *_t1.nii, *_t1ce.nii, *_t2.nii, *_seg.nii
    Also accepts .nii.gz variants.
    """
    required = MODALITIES + ["seg"]   # ["flair", "t1", "t1ce", "t2", "seg"]
    for suffix in required:
        found = (
            glob.glob(os.path.join(patient_dir, f"*_{suffix}.nii"))
            or glob.glob(os.path.join(patient_dir, f"*_{suffix}.nii.gz"))
        )
        if not found:
            return False
    return True


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class BraTS3DDataset(Dataset):
    """
    PyTorch Dataset for BraTS 2020 3D multi-modal segmentation.

    Parameters
    ----------
    patient_dirs : list[str]
        List of absolute paths to individual patient folders.
    target_size  : int
        Spatial size of the resampled cube (default 128).
    augment      : bool
        Apply random horizontal / vertical flips during training.

    Returns (per sample)
    --------------------
    image : torch.Tensor  shape (4, D, H, W)  dtype float32
    mask  : torch.Tensor  shape (1, D, H, W)  dtype float32
    """

    def __init__(
        self,
        patient_dirs: list,
        target_size:  int  = TARGET_SIZE,
        augment:      bool = False,
    ):
        self.patient_dirs = patient_dirs
        self.target_size  = target_size
        self.augment      = augment

    def __len__(self):
        return len(self.patient_dirs)

    def _load_nii(self, path: str) -> np.ndarray:
        """Load a NIfTI file and return its data array."""
        img = nib.load(path)
        return np.asarray(img.dataobj, dtype=np.float32)

    def _find_file(self, patient_dir: str, suffix: str) -> str:
        """
        Find the file matching *_{suffix}.nii inside patient_dir.
        Raises FileNotFoundError if not found.
        """
        pattern = os.path.join(patient_dir, f"*_{suffix}.nii")
        matches = glob.glob(pattern)
        if not matches:
            # Also try .nii.gz just in case
            matches = glob.glob(
                os.path.join(patient_dir, f"*_{suffix}.nii.gz")
            )
        if not matches:
            raise FileNotFoundError(
                f"Could not find {suffix} modality in {patient_dir}"
            )
        return matches[0]

    def __getitem__(self, idx: int):
        pdir = self.patient_dirs[idx]

        # ── Load 4 modalities ──────────────────────────────────────────────
        modality_vols = []
        for mod in MODALITIES:
            path = self._find_file(pdir, mod)
            vol  = self._load_nii(path)
            vol  = zscore_normalise(vol)
            vol  = resize_volume(vol, self.target_size)
            modality_vols.append(vol)          # (D, H, W)

        image = np.stack(modality_vols, axis=0)  # (4, D, H, W)

        # ── Load segmentation mask ─────────────────────────────────────────
        seg_path = self._find_file(pdir, "seg")
        seg      = self._load_nii(seg_path)
        seg      = resize_mask(seg, self.target_size)  # (D, H, W)
        mask     = seg[np.newaxis, ...]                # (1, D, H, W)

        # ── Optional augmentation ──────────────────────────────────────────
        if self.augment:
            if random.random() > 0.5:
                image = image[:, ::-1, :, :].copy()
                mask  =  mask[:, ::-1, :, :].copy()
            if random.random() > 0.5:
                image = image[:, :, ::-1, :].copy()
                mask  =  mask[:, :, ::-1, :].copy()

        return (
            torch.from_numpy(image),                # float32 (4, D, H, W)
            torch.from_numpy(mask),                 # float32 (1, D, H, W)
        )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def get_dataloaders(
    data_root:      str,
    target_size:    int  = TARGET_SIZE,
    val_split:      float = VAL_SPLIT,
    batch_size:     int  = 1,
    num_workers:    int  = 0,
    seed:           int  = SEED,
):
    """
    Scan *data_root* for BraTS patient folders, apply train/val split,
    and return (train_loader, val_loader).

    Parameters
    ----------
    data_root   : str   Path to MICCAI_BraTS2020_TrainingData
    target_size : int   Isotropic cube size (default 128)
    val_split   : float Fraction of patients for validation (default 0.15)
    batch_size  : int   Samples per batch (default 1, 3-D vols are very large)
    num_workers : int   DataLoader worker count (default 0 = main process)
    seed        : int   Random seed for reproducible split

    Returns
    -------
    train_loader : DataLoader
    val_loader   : DataLoader
    """
    # Discover all candidate patient directories
    all_dirs = sorted([
        os.path.join(data_root, d)
        for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
        and d.startswith("BraTS20_Training_")
    ])

    if not all_dirs:
        raise RuntimeError(
            f"No BraTS patient folders found in {data_root}. "
            "Expected folders matching 'BraTS20_Training_*'."
        )

    # Filter out patients with missing files and warn about each one
    patient_dirs = []
    n_skipped    = 0
    for pdir in all_dirs:
        if validate_patient_dir(pdir):
            patient_dirs.append(pdir)
        else:
            patient_name = os.path.basename(pdir)
            print(
                f"  [WARNING] Skipping patient {patient_name} "
                f"(missing segmentation mask or modality file)"
            )
            n_skipped += 1

    if n_skipped:
        print(f"  Skipped {n_skipped} incomplete patient(s) out of {len(all_dirs)} total.")

    if not patient_dirs:
        raise RuntimeError(
            "No valid patient folders found after filtering. "
            "Check that your BraTS data contains all required .nii files."
        )

    random.seed(seed)
    random.shuffle(patient_dirs)

    n_val      = max(1, int(len(patient_dirs) * val_split))
    val_dirs   = patient_dirs[:n_val]
    train_dirs = patient_dirs[n_val:]

    print(f"  Dataset split  : {len(train_dirs)} train / {len(val_dirs)} val "
          f"(total {len(patient_dirs)} valid)")
    print(f"  Target volume  : {target_size}^3 voxels")
    print(f"  Modalities     : {MODALITIES}")

    train_dataset = BraTS3DDataset(train_dirs, target_size, augment=True)
    val_dataset   = BraTS3DDataset(val_dirs,   target_size, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size          = batch_size,
        shuffle             = True,
        num_workers         = num_workers,
        pin_memory          = False,
        persistent_workers  = (num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size          = batch_size,
        shuffle             = False,
        num_workers         = num_workers,
        pin_memory          = False,
        persistent_workers  = (num_workers > 0),
    )

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Quick sanity-check when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    DATA_ROOT = (
        r"E:\archive\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData"
    )

    print("=" * 60)
    print("  BraTS 2020 -- 4-Modal 3D Dataset Loader Sanity Check")
    print("=" * 60)

    train_loader, val_loader = get_dataloaders(
        data_root   = DATA_ROOT,
        target_size = 128,
        batch_size  = 1,
    )

    print(f"\n  Fetching one train batch ...")
    images, masks = next(iter(train_loader))
    print(f"  Image tensor : {images.shape}   dtype={images.dtype}")
    print(f"  Mask  tensor : {masks.shape}    dtype={masks.dtype}")
    print(f"  Image range  : [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Tumor ratio  : {masks.float().mean():.5f}")
    print("\n  Loader OK.")
