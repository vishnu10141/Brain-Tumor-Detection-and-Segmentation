"""
predict_tumor.py — Inference with TTA + Post-Processing (v2)
==============================================================
Production inference script with:
  - Test-Time Augmentation (TTA): original + flip_x + flip_y + flip_z
  - Connected component filtering (remove blobs < 200 voxels)
  - Morphological closing for smooth boundaries

Usage:
  python segmentation_pipeline/predict_tumor.py --patient_dir /path/to/BraTS20_Training_001

Library:
  from predict_tumor import load_model, predict, predict_with_tta
"""

import os
import sys
import glob
import argparse
import numpy as np
import nibabel as nib
import torch
from scipy.ndimage import zoom, label as nd_label, binary_closing, generate_binary_structure

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

sys.path.insert(0, BASE_DIR)
from model import build_resunet

MODALITIES  = ["flair", "t1", "t1ce", "t2"]
TARGET_SIZE = 128
MIN_COMPONENT_SIZE = 200  # remove blobs < 200 voxels


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_file(pdir, suffix):
    for ext in [".nii", ".nii.gz"]:
        hits = glob.glob(os.path.join(pdir, f"*_{suffix}{ext}"))
        if hits:
            return hits[0]
    return None


def preprocess(patient_dir, target_size=TARGET_SIZE):
    """Load and preprocess 4 modalities. Returns (1,4,D,H,W) FloatTensor."""
    vols = []
    for mod in MODALITIES:
        p = find_file(patient_dir, mod)
        if p is None:
            raise FileNotFoundError(f"Missing {mod} in {patient_dir}")
        data = np.asarray(nib.load(p).dataobj, dtype=np.float32)
        brain = data > 0
        if brain.sum() > 100:
            p_lo, p_hi = np.percentile(data[brain], (0.5, 99.5))
            data = np.clip(data, p_lo, p_hi)
        if brain.sum() > 0:
            m, s = data[brain].mean(), data[brain].std()
            data = (data - m) / max(s, 1e-8)
            data[~brain] = 0.0
        d, h, w = data.shape
        data = zoom(data, (target_size/d, target_size/h, target_size/w), order=1)
        vols.append(data.astype(np.float32))
    return torch.from_numpy(np.stack(vols, axis=0)).unsqueeze(0)


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(device="cpu"):
    """Load trained ResidualUNet3D v2."""
    ckpt_path = os.path.join(MODEL_DIR, "brain_tumor_segmentation_final.pth")
    if not os.path.exists(ckpt_path):
        print("[ERROR] Model not found: %s" % ckpt_path)
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    bf = args.get("base_filters", 32)
    nc = args.get("num_classes", 4)

    model = build_resunet(in_channels=4, num_classes=nc,
                          base_filters=bf, device=str(device))
    model_sd = model.state_dict()
    state = ckpt.get("model_state", ckpt)
    filtered = {k: v for k, v in state.items()
                if k in model_sd and v.shape == model_sd[k].shape}
    model.load_state_dict(filtered, strict=False)
    model.eval()
    print("[OK] Loaded: %s (%d weights, classes=%d)" %
          (os.path.basename(ckpt_path), len(filtered), nc))
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def predict_single(tensor, model, device="cpu"):
    """Single forward pass. Returns (4,D,H,W) softmax probabilities."""
    model.eval()
    with torch.no_grad():
        out = model(tensor.to(device))
    return out.cpu().numpy()[0]  # (4,D,H,W)


def predict_with_tta(tensor, model, device="cpu"):
    """
    Test-Time Augmentation: average predictions over 4 views.
    Views: original, flip_x (dim=2), flip_y (dim=3), flip_z (dim=4)
    Returns (4,D,H,W) averaged softmax probabilities.
    """
    model.eval()
    preds = []

    with torch.no_grad():
        # Original
        out = model(tensor.to(device))
        preds.append(out.cpu().numpy()[0])

        # Flip along depth (dim=2)
        flipped = torch.flip(tensor, dims=[2])
        out = model(flipped.to(device))
        preds.append(np.flip(out.cpu().numpy()[0], axis=1).copy())  # un-flip

        # Flip along height (dim=3)
        flipped = torch.flip(tensor, dims=[3])
        out = model(flipped.to(device))
        preds.append(np.flip(out.cpu().numpy()[0], axis=2).copy())

        # Flip along width (dim=4)
        flipped = torch.flip(tensor, dims=[4])
        out = model(flipped.to(device))
        preds.append(np.flip(out.cpu().numpy()[0], axis=3).copy())

    avg = np.mean(preds, axis=0)  # (4,D,H,W)
    return avg


# ─────────────────────────────────────────────────────────────────────────────
# Post-Processing
# ─────────────────────────────────────────────────────────────────────────────

def remove_small_components(mask, min_size=MIN_COMPONENT_SIZE):
    """Remove connected components smaller than min_size voxels."""
    cleaned = np.zeros_like(mask)
    for c in range(1, 4):  # skip background
        binary = (mask == c).astype(np.uint8)
        if binary.sum() == 0:
            continue
        labelled, n_components = nd_label(binary)
        for comp_id in range(1, n_components + 1):
            component = labelled == comp_id
            if component.sum() >= min_size:
                cleaned[component] = c
    return cleaned


def smooth_boundaries(mask):
    """Apply morphological closing to smooth tumor boundaries."""
    struct = generate_binary_structure(3, 2)  # 3D connectivity
    smoothed = np.zeros_like(mask)
    for c in range(1, 4):
        binary = (mask == c).astype(np.uint8)
        if binary.sum() > 0:
            closed = binary_closing(binary, structure=struct, iterations=1)
            smoothed[closed & (smoothed == 0)] = c
    return smoothed


def postprocess(probs):
    """
    Full post-processing pipeline.
    probs: (4,D,H,W) softmax probabilities.
    Returns: mask (D,H,W) int with classes {0,1,2,3}, prob (D,H,W) float.
    """
    mask = probs.argmax(axis=0).astype(np.int32)
    prob = probs.max(axis=0).astype(np.float32)

    # Remove small components
    mask = remove_small_components(mask)

    # Smooth boundaries
    mask = smooth_boundaries(mask)

    return mask.astype(np.float32), prob


# ─────────────────────────────────────────────────────────────────────────────
# High-level API
# ─────────────────────────────────────────────────────────────────────────────

def predict(tensor, model, device="cpu", use_tta=True):
    """
    Full prediction pipeline: TTA + post-processing.

    Returns:
      mask : (D,H,W) float32 class labels {0,1,2,3}
      prob : (D,H,W) float32 max probability
    """
    if use_tta:
        probs = predict_with_tta(tensor, model, device)
    else:
        probs = predict_single(tensor, model, device)
    return postprocess(probs)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_dir", required=True)
    parser.add_argument("--output", default=None, help="Save mask as .npy")
    parser.add_argument("--no_tta", action="store_true", help="Disable TTA")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    if model is None:
        return

    print("Processing: %s" % args.patient_dir)
    tensor = preprocess(args.patient_dir)
    mask, prob = predict(tensor, model, device, use_tta=not args.no_tta)

    labels, counts = np.unique(mask, return_counts=True)
    names = {0: "Background", 1: "Edema", 2: "Core", 3: "Enhancing"}
    print("Prediction summary:")
    for l, c in zip(labels, counts):
        print("  %-12s : %s voxels" % (names.get(int(l), "Class %d" % int(l)), f"{c:,}"))

    if args.output:
        np.save(args.output, mask)
        print("Saved: %s" % args.output)


if __name__ == "__main__":
    main()
# ─────────────────────────────────────────
# Save prediction outputs
# ─────────────────────────────────────────
import os
import numpy as np
import matplotlib.pyplot as plt

output_dir = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(output_dir, exist_ok=True)

# Save mask
mask_path = os.path.join(output_dir, "prediction_mask.npy")
np.save(mask_path, pred_mask)

# Save volume statistics
vol_path = os.path.join(output_dir, "tumor_volume.txt")
with open(vol_path, "w") as f:
    for cls, vox in summary.items():
        f.write(f"{cls}: {vox} voxels\n")

# Save visualization slice
slice_idx = pred_mask.shape[0] // 2
plt.figure(figsize=(6,6))
plt.imshow(pred_mask[slice_idx], cmap="jet")
plt.title("Predicted Tumor Segmentation")
plt.axis("off")

img_path = os.path.join(output_dir, "tumor_overlay.png")
plt.savefig(img_path, bbox_inches="tight")
plt.close()

print(f"[Saved] Mask → {mask_path}")
print(f"[Saved] Volume → {vol_path}")
print(f"[Saved] Overlay → {img_path}")