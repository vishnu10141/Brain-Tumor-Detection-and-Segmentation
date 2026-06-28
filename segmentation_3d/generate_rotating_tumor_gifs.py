"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : generate_rotating_tumor_gifs.py
  Purpose: Generate rotating 3D tumor GIF animations from predictions
===========================================================================

  Usage
  -----
    python segmentation_3d/generate_rotating_tumor_gifs.py

  Files Output
  ------------
    segmentation_3d/outputs/rotating_tumors/tumor_rotation_001.gif
    ...
===========================================================================
"""

import os
import sys
import glob
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "attention_unet_3d_refined.pth")
DATA_ROOT   = os.path.join(
    os.path.dirname(BASE_DIR),
    "MICCAI_BraTS2020_TrainingData",
)
OUT_DIR     = os.path.join(BASE_DIR, "outputs", "rotating_tumors")

MODALITIES  = ["flair", "t1", "t1ce", "t2"]
MAX_PATIENTS = 30
TARGET_SIZE  = 96
FRAMES       = 36          # 36 frames = 10 degrees per frame

try:
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter, zoom
    import nibabel as nib
except ImportError:
    print("[ERROR] Required packages missing. Run:")
    print("pip install scikit-image scipy nibabel imageio")
    sys.exit(1)


# ===========================================================================
# Helpers
# ===========================================================================

def find_file(patient_dir: str, suffix: str):
    for ext in [".nii", ".nii.gz"]:
        matches = glob.glob(os.path.join(patient_dir, f"*_{suffix}{ext}"))
        if matches: return matches[0]
    return None

def load_and_preprocess(patient_dir: str, target: int) -> torch.Tensor:
    vols = []
    for mod in MODALITIES:
        path = find_file(patient_dir, mod)
        data = np.asarray(nib.load(path).dataobj, dtype=np.float32)

        brain = data > 0
        if brain.sum() > 0:
            m, s = data[brain].mean(), data[brain].std()
            s = s if s > 1e-8 else 1.0
            data = (data - m) / s
            data[~brain] = 0.0

        d, h, w = data.shape
        data = zoom(data, (target/d, target/h, target/w), order=1).astype(np.float32)
        vols.append(data)

    image = np.stack(vols, axis=0)               # (4, D, H, W)
    return torch.from_numpy(image).unsqueeze(0)  # (1, 4, D, H, W)

def load_model(device):
    sys.path.insert(0, BASE_DIR)
    from attention_unet_3d import build_model
    ckpt = torch.load(MODEL_PATH, map_location=device)
    bf = ckpt.get("args", {}).get("base_filters", 16)
    m = build_model(in_channels=4, out_channels=1, base_filters=bf, device=str(device))
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m

@torch.no_grad()
def predict(model, image, device):
    p = model(image.to(device)).squeeze().cpu().numpy()
    return (p > 0.5).astype(np.float32)


# ===========================================================================
# GIF Generation
# ===========================================================================

def create_rotation_gif(mask: np.ndarray, out_path: str, patient_id: str):
    if mask.sum() < 10:
        print(f"  [WARN] {patient_id} has <10 tumor voxels. Skipping.")
        return

    smooth = gaussian_filter(mask, sigma=1.0)
    try:
        verts, faces, _, _ = marching_cubes(smooth, level=0.5)
    except Exception as e:
        print(f"  [WARN] Marching cubes failed for {patient_id}: {e}")
        return

    BG = "#0d1117"
    fig = plt.figure(figsize=(6, 6), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)

    mesh = Poly3DCollection(verts[faces], alpha=0.88, linewidth=0)
    mesh.set_facecolor("#e05252")    # Red tumor
    mesh.set_edgecolor("none")
    ax.add_collection3d(mesh)

    ax.set_xlim(0, mask.shape[0])
    ax.set_ylim(0, mask.shape[1])
    ax.set_zlim(0, mask.shape[2])
    ax.set_axis_off()

    fig.suptitle(f"3D Tumor Volume\nPatient: {patient_id}", color="white", y=0.92)
    plt.tight_layout()

    def update(frame):
        ax.view_init(elev=20, azim=frame * (360 / FRAMES))
        return [mesh]

    anim = FuncAnimation(fig, update, frames=FRAMES, blit=False)
    
    # Save as GIF using pillow pillow
    anim.save(out_path, writer="pillow", fps=10, savefig_kwargs={"facecolor": BG})
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cpu")
    print("\n=======================================================")
    print("  TASK 1: Rotating 3D Tumor GIF Generator")
    print("=======================================================")
    
    all_dirs = sorted([
        os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT)
        if d.startswith("BraTS20_Training_")
    ])
    
    # Filter valid
    valid_dirs = []
    for d in all_dirs:
        if all(find_file(d, m) for m in MODALITIES + ["seg"]):
            valid_dirs.append(d)
        if len(valid_dirs) == MAX_PATIENTS: break

    model = load_model(device)
    
    for i, pdir in enumerate(valid_dirs, 1):
        pid = os.path.basename(pdir)
        out_name = f"tumor_rotation_{i:03d}.gif"
        out_path = os.path.join(OUT_DIR, out_name)
        
        print(f"Processing patient {i:02d}/{len(valid_dirs)} [{pid}] ... ", end="", flush=True)
        try:
            img = load_and_preprocess(pdir, TARGET_SIZE)
            mask = predict(model, img, device)
            t0 = time.time()
            create_rotation_gif(mask, out_path, pid)
            print(f"saved {out_name} ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"FAILED: {e}")

    print("\nDONE: All GIFs generated in", OUT_DIR, "\n")


if __name__ == "__main__":
    main()
