"""
dataset.py — BraTS 2020 with Advanced Sampling (v2)
=====================================================
Upgrades over v1:
  - 50/20/30 patch sampling: tumor-centered / boundary / random
  - MRI bias field simulation augmentation
  - 0.5-99.5 percentile clipping
  - All v1 augmentations retained (flip, rotation, elastic, noise, gamma)
"""

import os
import glob
import random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import zoom, map_coordinates, gaussian_filter, binary_dilation

MODALITIES  = ["flair", "t1", "t1ce", "t2"]
TARGET_SIZE = 128
VAL_SPLIT   = 0.125
SEED        = 42
LABEL_MAP   = {0: 0, 1: 1, 2: 2, 4: 3}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_file(pdir, suffix):
    for ext in [".nii", ".nii.gz"]:
        hits = glob.glob(os.path.join(pdir, f"*_{suffix}{ext}"))
        if hits:
            return hits[0]
    return None


def remap_labels(seg):
    out = np.zeros_like(seg, dtype=np.int64)
    for src, dst in LABEL_MAP.items():
        out[seg == src] = dst
    return out


def preprocess_volume(vol):
    """Percentile clipping + z-score normalisation (brain-masked)."""
    brain = vol > 0
    if brain.sum() > 100:
        p_lo, p_hi = np.percentile(vol[brain], (0.5, 99.5))
        vol = np.clip(vol, p_lo, p_hi)
    if brain.sum() > 0:
        m, s = vol[brain].mean(), vol[brain].std()
        vol = (vol - m) / max(s, 1e-8)
        vol[~brain] = 0.0
    return vol.astype(np.float32)


def resize_volume(vol, target, order=1):
    d, h, w = vol.shape
    return zoom(vol, (target/d, target/h, target/w), order=order).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation v2
# ─────────────────────────────────────────────────────────────────────────────

def elastic_deform(img, seg, sigma=10, alpha=80):
    shape = seg.shape
    dz = gaussian_filter(np.random.randn(*shape) * alpha, sigma=sigma, mode="constant")
    dy = gaussian_filter(np.random.randn(*shape) * alpha, sigma=sigma, mode="constant")
    dx = gaussian_filter(np.random.randn(*shape) * alpha, sigma=sigma, mode="constant")
    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]),
                           np.arange(shape[2]), indexing="ij")
    indices = [np.clip(z+dz, 0, shape[0]-1), np.clip(y+dy, 0, shape[1]-1),
               np.clip(x+dx, 0, shape[2]-1)]
    for c in range(img.shape[0]):
        img[c] = map_coordinates(img[c], indices, order=1, mode="reflect")
    seg = map_coordinates(seg, indices, order=0, mode="reflect")
    return img, seg


def simulate_bias_field(img, order=3):
    """
    Simulate MRI bias field artifact.
    Generates a smooth multiplicative field using low-order polynomials.
    """
    shape = img.shape[1:]  # (D, H, W)
    coords = [np.linspace(-1, 1, s) for s in shape]
    z, y, x = np.meshgrid(*coords, indexing="ij")

    # Random polynomial coefficients
    field = np.ones(shape, dtype=np.float32)
    for _ in range(order):
        a = random.uniform(-0.3, 0.3)
        b = random.uniform(-0.3, 0.3)
        c = random.uniform(-0.3, 0.3)
        field += a * z + b * y + c * x

    field = field / field.mean()
    field = np.clip(field, 0.5, 1.5)

    for ch in range(img.shape[0]):
        img[ch] = img[ch] * field
    return img


def augment_sample(img, seg):
    """
    Production augmentation: flip, rotation, elastic, noise, gamma, bias field.
    img: (4,D,H,W) float32, seg: (D,H,W) int64
    """
    # 1. Random 3-axis flips
    for ax in range(1, 4):
        if random.random() > 0.5:
            img = np.flip(img, axis=ax).copy()
            seg = np.flip(seg, axis=ax-1).copy()

    # 2. Random 90-degree rotation
    k = random.randint(0, 3)
    if k:
        img = np.rot90(img, k=k, axes=(2, 3)).copy()
        seg = np.rot90(seg, k=k, axes=(1, 2)).copy()

    # 3. Elastic deformation (15%)
    if random.random() < 0.15:
        img, seg = elastic_deform(img, seg.astype(np.float32))
        seg = np.round(seg).astype(np.int64)

    # 4. Gaussian noise (35%)
    if random.random() < 0.35:
        sigma = random.uniform(0.02, 0.06)
        img = img + np.random.randn(*img.shape).astype(np.float32) * sigma

    # 5. Intensity scaling per channel (40%)
    for c in range(4):
        if random.random() < 0.40:
            img[c] = img[c] * random.uniform(0.85, 1.15) + random.uniform(-0.1, 0.1)

    # 6. Gamma correction (25%)
    for c in range(4):
        if random.random() < 0.25:
            gamma = random.uniform(0.7, 1.5)
            mn, mx = img[c].min(), img[c].max()
            if mx - mn > 1e-8:
                norm = (img[c] - mn) / (mx - mn)
                img[c] = np.power(norm.clip(0, 1), gamma) * (mx - mn) + mn

    # 7. Bias field simulation (20%)
    if random.random() < 0.20:
        img = simulate_bias_field(img)

    return img.astype(np.float32), seg.astype(np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Patch extraction
# ─────────────────────────────────────────────────────────────────────────────

def _extract_patch(img, seg, centre, patch_size):
    """Extract a patch centred at (cz, cy, cx) with jitter."""
    D, H, W = seg.shape
    ps = patch_size
    if D <= ps and H <= ps and W <= ps:
        return img, seg

    half = ps // 2
    sz = max(0, min(centre[0] - half, D - ps))
    sy = max(0, min(centre[1] - half, H - ps))
    sx = max(0, min(centre[2] - half, W - ps))
    return (img[:, sz:sz+ps, sy:sy+ps, sx:sx+ps],
            seg[sz:sz+ps, sy:sy+ps, sx:sx+ps])


def tumor_centered_patch(img, seg, patch_size):
    """Centre patch on a random tumor voxel."""
    coords = np.argwhere(seg > 0)
    if len(coords) < 5:
        return img, seg
    idx = random.randint(0, len(coords) - 1)
    centre = coords[idx] + np.random.randint(-10, 11, size=3)
    return _extract_patch(img, seg, centre, patch_size)


def boundary_patch(img, seg, patch_size):
    """Centre patch on a tumor boundary voxel."""
    tumor_mask = (seg > 0).astype(np.uint8)
    dilated = binary_dilation(tumor_mask, iterations=2).astype(np.uint8)
    boundary = dilated - tumor_mask
    coords = np.argwhere(boundary > 0)
    if len(coords) < 5:
        return tumor_centered_patch(img, seg, patch_size)
    idx = random.randint(0, len(coords) - 1)
    centre = coords[idx] + np.random.randint(-5, 6, size=3)
    return _extract_patch(img, seg, centre, patch_size)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class BraTSDataset(Dataset):
    """
    BraTS 2020 with 50/20/30 sampling:
      50% tumor-centred, 20% boundary, 30% random.
    """
    def __init__(self, patient_dirs, target_size=TARGET_SIZE, augment=False):
        self.dirs = patient_dirs
        self.target_size = target_size
        self.augment = augment

    def __len__(self):
        return len(self.dirs)

    def _load(self, pdir):
        vols = []
        for mod in MODALITIES:
            p = find_file(pdir, mod)
            if p is None:
                raise FileNotFoundError(f"Missing {mod} in {pdir}")
            data = np.asarray(nib.load(p).dataobj, dtype=np.float32)
            data = preprocess_volume(data)
            data = resize_volume(data, self.target_size, order=1)
            vols.append(data)

        seg_p = find_file(pdir, "seg")
        seg = np.asarray(nib.load(seg_p).dataobj, dtype=np.float32)
        seg = resize_volume(seg, self.target_size, order=0)
        seg = remap_labels(seg)
        return np.stack(vols, axis=0), seg

    def __getitem__(self, idx):
        pdir = self.dirs[idx]
        img, seg = self._load(pdir)

        if self.augment:
            # 50/20/30 sampling
            r = random.random()
            if r < 0.50:
                img, seg = tumor_centered_patch(img, seg, self.target_size)
            elif r < 0.70:
                img, seg = boundary_patch(img, seg, self.target_size)
            # else: random (full volume)

            img, seg = augment_sample(img, seg)

        return torch.from_numpy(img), torch.from_numpy(seg)


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(data_root, target_size=TARGET_SIZE, val_split=VAL_SPLIT,
                    batch_size=1, num_workers=0, max_patients=None, seed=SEED):
    all_dirs = sorted([
        os.path.join(data_root, d) for d in os.listdir(data_root)
        if d.startswith("BraTS20_Training_") and os.path.isdir(os.path.join(data_root, d))
    ])
    valid = [d for d in all_dirs
             if all(find_file(d, m) for m in MODALITIES + ["seg"])]
    if max_patients:
        valid = valid[:max_patients]

    if not valid:
        raise RuntimeError(f"No valid BraTS patients in {data_root}")

    random.seed(seed)
    random.shuffle(valid)
    n_val = max(1, int(len(valid) * val_split))
    val_dirs = valid[:n_val]
    tr_dirs  = valid[n_val:]

    print(f"  Dataset  : {len(valid)} patients -> {len(tr_dirs)} train / {len(val_dirs)} val")
    print(f"  Sampling : 50% tumor / 20% boundary / 30% random")

    tr_ds = BraTSDataset(tr_dirs, target_size, augment=True)
    vl_ds = BraTSDataset(val_dirs, target_size, augment=False)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                           num_workers=num_workers, pin_memory=False)
    vl_loader = DataLoader(vl_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=False)
    return tr_loader, vl_loader
