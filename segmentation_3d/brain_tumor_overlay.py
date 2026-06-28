"""
brain_tumor_overlay.py
======================
Batch generator for Brain + Tumor 2D overlay PNGs.

For each patient:
  1. Loads and z-scores 4 MRI modalities (for inference).
  2. Preserves raw (unnormalized) FLAIR for display.
  3. Runs model inference to get binary tumor mask.
  4. Renders middle axial slice: grayscale FLAIR + RGBA tumor overlay.
  5. Saves overlay PNG to outputs/brain_overlay/.

Usage
-----
    python segmentation_3d/brain_tumor_overlay.py

Outputs
-------
    segmentation_3d/outputs/brain_overlay/overlay_001.png
    ...
"""

import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import nibabel as nib
from scipy.ndimage import zoom, gaussian_filter

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "attention_unet_3d_refined.pth")
DATA_ROOT   = os.path.join(os.path.dirname(BASE_DIR), "MICCAI_BraTS2020_TrainingData")
OUT_DIR     = os.path.join(BASE_DIR, "outputs", "brain_overlay")
CMP_DIR     = os.path.join(BASE_DIR, "outputs", "comparisons")

MODALITIES   = ["flair", "t1", "t1ce", "t2"]
MAX_PATIENTS = 50
TARGET_SIZE  = 96


# ── Helpers ────────────────────────────────────────────────────────────────────

def find_file(patient_dir: str, suffix: str) -> str | None:
    for ext in [".nii", ".nii.gz"]:
        hits = glob.glob(os.path.join(patient_dir, f"*_{suffix}{ext}"))
        if hits:
            return hits[0]
    return None


def contrast_enhance(sl: np.ndarray) -> np.ndarray:
    """Stretch a 2-D slice to [0, 1] via 1st/99th percentile clipping."""
    nz = sl[sl > 0]
    if len(nz) < 10:
        return sl
    p1, p99 = np.percentile(nz, (1, 99))
    return np.clip((sl - p1) / (p99 - p1), 0.0, 1.0) if p99 > p1 else sl


def load_patient(patient_dir: str, target: int):
    """
    Returns:
        tensor    : (1, 4, D, H, W) float32 — z-scored, for inference
        flair_raw : (D, H, W) float32        — raw unnormalized FLAIR, for display
        t1ce_raw  : (D, H, W) float32        — raw unnormalized T1ce, for multi-class heuristic
    """
    norm_vols = []
    flair_raw = t1ce_raw = None

    for mod in MODALITIES:
        path = find_file(patient_dir, mod)
        if path is None:
            raise FileNotFoundError(f"Missing '{mod}' in {patient_dir}")

        data = np.asarray(nib.load(path).dataobj, dtype=np.float32)
        d, h, w = data.shape
        scale = (target / d, target / h, target / w)

        # Save raw (unnormalized) resized copies for visualization
        raw = zoom(data, scale, order=1).astype(np.float32)
        if mod == "flair":
            flair_raw = raw
        if mod == "t1ce":
            t1ce_raw = raw

        # Z-score over brain voxels for inference
        brain = data > 0
        if brain.sum() > 0:
            m, s = data[brain].mean(), data[brain].std()
            s = s if s > 1e-8 else 1.0
            norm = (data - m) / s
            norm[~brain] = 0.0
        else:
            norm = data.copy()

        norm_vols.append(zoom(norm, scale, order=1).astype(np.float32))

    img = np.stack(norm_vols, axis=0)
    return torch.from_numpy(img).unsqueeze(0), flair_raw, t1ce_raw


def make_rgba_overlay(mask_slice: np.ndarray, t1ce_slice: np.ndarray,
                      flair_slice: np.ndarray, opacity: float = 0.65) -> np.ndarray:
    """Build an RGBA overlay (H, W, 4) with transparent background."""
    overlay = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
    tumor = mask_slice > 0
    if tumor.sum() == 0:
        return overlay

    t1ce_px  = t1ce_slice[tumor]
    flair_px = flair_slice[tumor]
    t1ce_thr  = np.percentile(t1ce_px, 75)  if t1ce_px.size  else 0.0
    flair_thr = np.percentile(flair_px, 50) if flair_px.size else 0.0

    enhancing = tumor & (t1ce_slice > t1ce_thr)
    edema     = tumor & (flair_slice > flair_thr) & ~enhancing
    core      = tumor & ~enhancing & ~edema

    overlay[enhancing] = [1.0, 0.9, 0.0, opacity]   # Yellow — Enhancing
    overlay[core]      = [1.0, 0.0, 0.0, opacity]   # Red    — Core
    overlay[edema]     = [0.0, 0.5, 1.0, opacity]   # Blue   — Edema
    return overlay


def render_overlay(flair_raw: np.ndarray, mask: np.ndarray,
                   t1ce_raw: np.ndarray, patient_id: str,
                   gt_mask: np.ndarray | None, out_path: str, cmp_path: str):
    """Render and save overlay PNG. Optionally saves a GT vs AI comparison."""
    BG = "#0d1117"
    mid = flair_raw.shape[0] // 2

    base  = contrast_enhance(flair_raw[mid])
    ov_ai = make_rgba_overlay(mask[mid], t1ce_raw[mid], flair_raw[mid])

    # Single overlay
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.imshow(base, cmap="gray", vmin=0, vmax=1)
    ax.imshow(ov_ai)
    ax.axis("off")
    ax.set_title(f"AI Prediction — {patient_id}", color="white", fontsize=10)
    plt.tight_layout(pad=0)
    plt.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    # Comparison (GT vs AI) if ground truth is available
    if gt_mask is not None and cmp_path:
        ov_gt = make_rgba_overlay(gt_mask[mid], t1ce_raw[mid], flair_raw[mid])
        fig2, (ax_gt, ax_ai) = plt.subplots(1, 2, figsize=(12, 6), facecolor=BG)
        for axs, ov, title in [(ax_gt, ov_gt, "Ground Truth"), (ax_ai, ov_ai, "AI Prediction")]:
            axs.set_facecolor(BG)
            axs.imshow(base, cmap="gray", vmin=0, vmax=1)
            axs.imshow(ov)
            axs.axis("off")
            axs.set_title(f"{title} — {patient_id}", color="white", fontsize=10)
        plt.suptitle("GT vs AI Comparison", color="white", fontsize=12, fontweight="bold")
        plt.tight_layout(pad=0)
        plt.savefig(cmp_path, dpi=120, facecolor=BG, bbox_inches="tight")
        plt.close(fig2)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CMP_DIR, exist_ok=True)
    device = torch.device("cpu")

    print("\n" + "=" * 65)
    print("  Brain Tumor Overlay Generator — Using Refined Model")
    print("=" * 65)
    print(f"  Model     : {MODEL_PATH}")
    print(f"  Data root : {DATA_ROOT}")
    print(f"  Patients  : max {MAX_PATIENTS}")

    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Model not found: {MODEL_PATH}")
        return
    if not os.path.isdir(DATA_ROOT):
        print(f"\n[ERROR] Data root not found: {DATA_ROOT}")
        return

    # Collect valid patient directories
    all_dirs = sorted([
        os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT)
        if d.startswith("BraTS20_Training_")
    ])
    valid = [
        d for d in all_dirs
        if all(find_file(d, m) for m in MODALITIES)
    ][:MAX_PATIENTS]
    print(f"  Found {len(valid)} valid patient(s).\n")

    # Load model
    sys.path.insert(0, BASE_DIR)
    from attention_unet_3d import build_model
    ckpt  = torch.load(MODEL_PATH, map_location=device)
    bf    = ckpt.get("args", {}).get("base_filters", 16)
    model = build_model(in_channels=4, out_channels=1, base_filters=bf, device=str(device))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    success = failures = 0
    for i, pdir in enumerate(valid, 1):
        pid = os.path.basename(pdir)
        print(f"  [{i:02d}/{len(valid)}] {pid} … ", end="", flush=True)
        try:
            img_tensor, flair_raw, t1ce_raw = load_patient(pdir, TARGET_SIZE)

            with torch.no_grad():
                pred = model(img_tensor.to(device)).squeeze().cpu().numpy()
            mask = (pred > 0.5).astype(np.float32)

            # Load ground truth if present
            seg_path = find_file(pdir, "seg")
            gt_mask  = None
            if seg_path:
                raw_gt = np.asarray(nib.load(seg_path).dataobj, dtype=np.float32)
                d, h, w = raw_gt.shape
                gt_mask = (zoom(raw_gt, (TARGET_SIZE/d, TARGET_SIZE/h, TARGET_SIZE/w),
                                order=0) > 0).astype(np.float32)

            out_path = os.path.join(OUT_DIR, f"overlay_{i:03d}.png")
            cmp_path = os.path.join(CMP_DIR, f"comparison_{i:03d}.png") if gt_mask is not None else None

            render_overlay(flair_raw, mask, t1ce_raw, pid, gt_mask, out_path, cmp_path)
            tag = "overlay+comparison" if gt_mask is not None else "overlay"
            print(f"saved ({tag})")
            success += 1
        except Exception as exc:
            print(f"FAILED: {exc}")
            failures += 1

    print(f"\n{'=' * 65}")
    print(f"  Done — {success} succeeded, {failures} failed")
    print(f"  Overlays    → {OUT_DIR}")
    print(f"  Comparisons → {CMP_DIR}\n")


if __name__ == "__main__":
    main()
