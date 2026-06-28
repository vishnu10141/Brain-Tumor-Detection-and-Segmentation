"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : tumor_volume_distribution.py
  Purpose: Generate histogram of tumor volumes across 100 predictions
===========================================================================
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
from scipy.ndimage import zoom

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "attention_unet_3d.pth")
DATA_ROOT   = os.path.join(os.path.dirname(BASE_DIR), "MICCAI_BraTS2020_TrainingData")
OUT_PATH    = os.path.join(BASE_DIR, "outputs", "tumor_volume_distribution.png")

MODALITIES  = ["flair", "t1", "t1ce", "t2"]
MAX_PATIENTS = 100
TARGET_SIZE  = 96

def find_file(p, s):
    for e in [".nii", ".nii.gz"]:
        m = glob.glob(os.path.join(p, f"*_{s}{e}"))
        if m: return m[0]
    return None

def load_and_preprocess(pdir, target):
    vols = []
    for mod in MODALITIES:
        path = find_file(pdir, mod)
        data = np.asarray(nib.load(path).dataobj, dtype=np.float32)
        b = data > 0
        if b.sum() > 0:
            m, s = data[b].mean(), data[b].std()
            data = (data - m) / (s if s > 1e-8 else 1.0)
            data[~b] = 0.0
        data = zoom(data, (target/data.shape[0], target/data.shape[1], target/data.shape[2]), order=1).astype(np.float32)
        vols.append(data)
    img = np.stack(vols, axis=0)
    return torch.from_numpy(img).unsqueeze(0)

def main():
    device = torch.device("cpu")
    print("\n=======================================================")
    print("  TASK 3: Tumor Volume Distribution")
    print("=======================================================")
    
    dirs = [os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT) if d.startswith("BraTS20")]
    vdirs = [d for d in dirs if all(find_file(d, m) for m in MODALITIES + ["seg"])][:MAX_PATIENTS]

    sys.path.insert(0, BASE_DIR)
    from attention_unet_3d import build_model
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = build_model(4, 1, 16, str(device))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    volumes_mm3 = []
    
    # 96^3 volume. Assuming standard BraTS 240x240x155 is ~ 8.9 million mm3
    # 1 voxel in 96^3 = (240/96 * 240/96 * 155/96) roughly 10.09 mm^3
    voxel_vol_mm3 = 10.09 

    for i, pdir in enumerate(vdirs, 1):
        pid = os.path.basename(pdir)
        print(f"Predicting volume {i:03d}/{len(vdirs)} [{pid}] ... ", end="", flush=True)
        img_tens = load_and_preprocess(pdir, TARGET_SIZE)
        
        with torch.no_grad():
            pred = model(img_tens.to(device)).squeeze().cpu().numpy()
        mask = (pred > 0.5).astype(np.float32)
        
        vol = mask.sum() * voxel_vol_mm3
        volumes_mm3.append(vol)
        print(f"{vol:.0f} mm³")

    # Plot
    BG = "#0d1117"
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    ax.set_facecolor(BG)
    
    ax.hist(volumes_mm3, bins=20, color="#00c9ff", edgecolor="white", alpha=0.8)
    ax.set_title(f"Predicted Tumor Volume Distribution (n={len(volumes_mm3)})", color="white", fontsize=14)
    ax.set_xlabel("Tumor Volume (mm³)", color="white", fontsize=12)
    ax.set_ylabel("Number of Patients", color="white", fontsize=12)
    ax.tick_params(colors="white")
    
    for spine in ax.spines.values():
        spine.set_color("#444")
        
    ax.grid(color="#ffffff", alpha=0.1, axis="y")

    plt.savefig(OUT_PATH, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    
    print("\nDONE: Histogram saved to", OUT_PATH, "\n")

if __name__ == "__main__":
    main()
