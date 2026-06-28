"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : visualize_3d_tumor.py
  Purpose: 3D tumor surface + volume rendering from segmentation mask
===========================================================================

  What it does
  ------------
  1. Loads a predicted (or ground-truth) tumor mask  -- NIfTI or numpy
  2. Reconstructs the tumor volume from the mask
  3. Uses Marching Cubes to extract the 3D isosurface mesh
  4. Renders the surface with matplotlib 3D + lighting
  5. Saves multi-view images → segmentation_3d/outputs/
  6. Exports the reconstructed volume → segmentation_3d/volumes/

  Outputs
  -------
  outputs/tumor_surface.png         -- 3D surface (marching cubes mesh)
  outputs/tumor_volume_render.png   -- opacity-mapped volume slice mosaic
  outputs/tumor_multiview.png       -- 4-view turntable (front/side/top/iso)
  volumes/tumor_volume.npy          -- reconstructed volume numpy array

  Run
  ---
    # Use ground-truth mask of first patient (demo mode, no model required):
    python visualize_3d_tumor.py --mode demo

    # Use a trained model to predict and then visualise:
    python visualize_3d_tumor.py --mode predict --patient_dir <path>

===========================================================================
"""

import os
import sys
import glob
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.gridspec as gridspec

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import nibabel as nib
    HAS_NIB = True
except ImportError:
    HAS_NIB = False

import torch

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
VOLUME_DIR  = os.path.join(BASE_DIR, "volumes")
MODEL_PATH  = os.path.join(BASE_DIR, "models", "attention_unet_3d_final.pth")

DATA_ROOT = (
    r"E:\archive\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData"
)

TARGET_SIZE = 128


# ===========================================================================
# Utility
# ===========================================================================

def pad_or_crop(volume: np.ndarray, target: int) -> np.ndarray:
    """Central pad or crop a volume to (target, target, target)."""
    from scipy.ndimage import zoom as _zoom
    d, h, w = volume.shape
    if (d, h, w) != (target, target, target):
        factors = (target / d, target / h, target / w)
        volume  = _zoom(volume, factors, order=0)
    return volume


def load_nii_seg(path: str) -> np.ndarray:
    """Load a NIfTI segmentation and binarise it."""
    img = nib.load(path)
    data = np.asarray(img.dataobj).astype(np.float32)
    return (data > 0).astype(np.float32)


def find_file(patient_dir: str, suffix: str) -> str:
    pattern = os.path.join(patient_dir, f"*_{suffix}.nii")
    matches = glob.glob(pattern)
    if not matches:
        matches = glob.glob(os.path.join(patient_dir, f"*_{suffix}.nii.gz"))
    return matches[0] if matches else None


def get_first_patient_dir(data_root: str) -> str:
    dirs = sorted([
        os.path.join(data_root, d)
        for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
        and d.startswith("BraTS20_Training_")
    ])
    return dirs[0] if dirs else None


def predict_mask(patient_dir: str, model_path: str, target_size: int) -> np.ndarray:
    """
    Load the trained model and run inference on a patient,
    returning the predicted binary mask (D, H, W) as numpy array.
    """
    sys.path.insert(0, BASE_DIR)
    from dataset_loader_4modal import zscore_normalise, resize_volume, resize_mask, MODALITIES
    from attention_unet_3d import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    ckpt  = torch.load(model_path, map_location=device)
    args  = ckpt.get("args", {})
    bf    = args.get("base_filters", 16)
    model = build_model(in_channels=4, out_channels=1, base_filters=bf, device=str(device))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Load and preprocess patient
    vols = []
    for mod in MODALITIES:
        path = find_file(patient_dir, mod)
        if path is None:
            raise FileNotFoundError(f"Missing modality '{mod}' in {patient_dir}")
        img  = nib.load(path)
        vol  = np.asarray(img.dataobj, dtype=np.float32)
        vol  = zscore_normalise(vol)
        vol  = resize_volume(vol, target_size)
        vols.append(vol)

    image = np.stack(vols, axis=0)                         # (4, D, H, W)
    image = torch.from_numpy(image).unsqueeze(0).to(device)  # (1,4,D,H,W)

    with torch.no_grad():
        pred = model(image)                                  # (1,1,D,H,W)

    mask = (pred.squeeze().cpu().numpy() > 0.5).astype(np.float32)
    return mask


# ===========================================================================
# Surface rendering via Marching Cubes
# ===========================================================================

def render_surface(mask: np.ndarray, out_path: str, title: str = "Tumor Surface"):
    """
    Extract isosurface from binary mask using Marching Cubes
    and render a 3D surface plot.
    """
    if not HAS_SKIMAGE:
        print("  [WARN] scikit-image not found. "
              "Install with:  pip install scikit-image")
        # Fall-back: scatter plot of non-zero voxels
        _render_voxel_scatter(mask, out_path, title)
        return

    if mask.sum() < 1:
        print("  [WARN] Mask is empty -- nothing to render for surface.")
        return

    print("  Extracting isosurface (Marching Cubes) ...")
    # Smooth slightly for nicer surface
    from scipy.ndimage import gaussian_filter
    smooth = gaussian_filter(mask.astype(np.float32), sigma=1.0)

    try:
        verts, faces, normals, _ = marching_cubes(smooth, level=0.5)
    except Exception as e:
        print(f"  [WARN] Marching cubes failed: {e}")
        _render_voxel_scatter(mask, out_path, title)
        return

    BG = "#0d1117"
    fig = plt.figure(figsize=(14, 10), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)

    mesh = Poly3DCollection(
        verts[faces],
        alpha     = 0.85,
        linewidth = 0.0,
    )
    # Gradient colour: warm red-orange, cool toward surface edge
    mesh.set_facecolor("#e05252")
    mesh.set_edgecolor("none")
    ax.add_collection3d(mesh)

    ax.set_xlim(0, mask.shape[0])
    ax.set_ylim(0, mask.shape[1])
    ax.set_zlim(0, mask.shape[2])

    ax.set_xlabel("X (Axial)",   color="white", labelpad=8)
    ax.set_ylabel("Y (Coronal)", color="white", labelpad=8)
    ax.set_zlabel("Z (Sagittal)",color="white", labelpad=8)
    ax.tick_params(colors="gray", labelsize=7)

    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill  = False
        pane.set_edgecolor(BG)

    ax.view_init(elev=25, azim=45)

    n_verts  = len(verts)
    n_faces  = len(faces)
    vol_vox  = int(mask.sum())
    fig.suptitle(
        f"{title}\n"
        f"Vertices: {n_verts:,}  |  Faces: {n_faces:,}  |  "
        f"Tumor voxels: {vol_vox:,}",
        color="white", fontsize=12, fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Surface render saved --> {out_path}")


def _render_voxel_scatter(mask: np.ndarray, out_path: str, title: str):
    """Fallback: scatter plot of non-zero voxels."""
    coords = np.array(np.where(mask > 0)).T          # (N, 3)
    if len(coords) > 5000:
        idx    = np.random.choice(len(coords), 5000, replace=False)
        coords = coords[idx]

    BG  = "#0d1117"
    fig = plt.figure(figsize=(12, 9), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)

    ax.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c="#e05252", alpha=0.3, s=1,
    )
    ax.set_title(title, color="white", fontweight="bold")
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Voxel scatter saved --> {out_path}")


# ===========================================================================
# Volume rendering (slice mosaic with opacity map)
# ===========================================================================

def render_volume_mosaic(mask: np.ndarray, out_path: str):
    """
    Volume rendering approximation: display 12 axial slices coloured by
    tumor probability, simulating a 3D opacity render.
    """
    BG     = "#0d1117"
    depth  = mask.shape[0]
    # Choose 12 slices evenly across the full depth
    n_cols = 4
    n_rows = 3
    indices = np.linspace(0, depth - 1, n_cols * n_rows, dtype=int)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(16, 12), facecolor=BG
    )
    fig.suptitle(
        "Tumor Volume Render - Axial Slice Mosaic",
        color="white", fontsize=14, fontweight="bold",
    )

    cmap = plt.get_cmap("hot")

    for i, (ax, sl_idx) in enumerate(zip(axes.flat, indices)):
        sl = mask[sl_idx]                  # (H, W)
        ax.set_facecolor(BG)
        ax.imshow(sl, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"z={sl_idx}", color="#aaa", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Volume mosaic saved --> {out_path}")


# ===========================================================================
# Multi-view turntable
# ===========================================================================

def render_multiview(mask: np.ndarray, out_path: str):
    """
    Render 4 views of the 3D tumor surface: front, side, top, isometric.
    """
    if not HAS_SKIMAGE:
        print("  [SKIP] Multi-view render requires scikit-image.")
        return
    if mask.sum() < 1:
        return

    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(mask.astype(np.float32), sigma=1.0)
    try:
        verts, faces, _, _ = marching_cubes(smooth, level=0.5)
    except Exception as e:
        print(f"  [WARN] Multi-view marching cubes failed: {e}")
        return

    views = [
        (25,   45,  "Isometric"),
        (0,    0,   "Front (Axial)"),
        (0,    90,  "Side (Sagittal)"),
        (90,   0,   "Top (Coronal)"),
    ]

    BG  = "#0d1117"
    fig = plt.figure(figsize=(20, 5), facecolor=BG)
    fig.suptitle(
        "3D Tumor Multi-View Render",
        color="white", fontsize=14, fontweight="bold",
    )

    for i, (elev, azim, label) in enumerate(views):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.set_facecolor(BG)

        mesh = Poly3DCollection(verts[faces], alpha=0.88, linewidth=0)
        mesh.set_facecolor("#e05252")
        mesh.set_edgecolor("none")
        ax.add_collection3d(mesh)

        ax.set_xlim(0, mask.shape[0])
        ax.set_ylim(0, mask.shape[1])
        ax.set_zlim(0, mask.shape[2])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(label, color="white", fontsize=10, fontweight="bold")
        ax.set_axis_off()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Multi-view render saved --> {out_path}")


# ===========================================================================
# Volume export
# ===========================================================================

def export_volume(mask: np.ndarray, volume_dir: str, patient_id: str = "demo"):
    """Save the 3D mask volume as a numpy array to volumes/."""
    os.makedirs(volume_dir, exist_ok=True)
    out_path = os.path.join(volume_dir, f"tumor_volume_{patient_id}.npy")
    np.save(out_path, mask)
    voxels = int(mask.sum())
    print(f"  Volume exported --> {out_path}  ({voxels:,} tumor voxels)")
    return out_path


# ===========================================================================
# Main
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Visualise 3D brain tumor from BraTS segmentation mask"
    )
    p.add_argument(
        "--mode", choices=["demo", "predict"], default="demo",
        help="'demo' = use GT mask; 'predict' = run trained model",
    )
    p.add_argument(
        "--patient_dir", type=str, default="",
        help="Path to specific patient folder (used in 'predict' mode)",
    )
    p.add_argument(
        "--target_size", type=int, default=TARGET_SIZE,
        help="Volume cube size (should match training)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VOLUME_DIR, exist_ok=True)

    print()
    print("=" * 65)
    print("   BRAIN TUMOR AI - 3D Tumor Visualizer")
    print("=" * 65)

    # ── Step 1: Get binary mask ─────────────────────────────────────────────
    if args.mode == "predict":
        patient_dir = args.patient_dir or get_first_patient_dir(DATA_ROOT)
        if not patient_dir:
            print("  [ERROR] No patient directory found.")
            sys.exit(1)

        if not os.path.exists(MODEL_PATH):
            print(f"  [ERROR] Trained model not found at {MODEL_PATH}")
            print("  Run 'python train_3d_model.py' first.")
            sys.exit(1)

        print(f"  Mode         : predict (model inference)")
        print(f"  Patient      : {os.path.basename(patient_dir)}")
        print(f"  Model        : {MODEL_PATH}")
        mask = predict_mask(patient_dir, MODEL_PATH, args.target_size)
        patient_id = os.path.basename(patient_dir)

    else:  # demo — use ground-truth seg from first patient
        patient_dir = get_first_patient_dir(DATA_ROOT)
        if not patient_dir:
            print("  [ERROR] BraTS data not found.")
            sys.exit(1)

        seg_path = find_file(patient_dir, "seg")
        if seg_path is None:
            print(f"  [ERROR] No seg file in {patient_dir}")
            sys.exit(1)

        print(f"  Mode         : demo (ground-truth mask)")
        print(f"  Patient      : {os.path.basename(patient_dir)}")
        print(f"  Seg file     : {os.path.basename(seg_path)}")

        if not HAS_NIB:
            print("  [ERROR] nibabel not installed.  pip install nibabel")
            sys.exit(1)

        raw_mask = load_nii_seg(seg_path)
        mask     = pad_or_crop(raw_mask, args.target_size)
        patient_id = os.path.basename(patient_dir)

    voxels = int(mask.sum())
    print(f"\n  Mask shape   : {mask.shape}")
    print(f"  Tumor voxels : {voxels:,}")

    if voxels == 0:
        print("  [WARN] Mask is all zeros -- the scan may have no tumor label.")

    # ── Step 2: 3D Surface render ───────────────────────────────────────────
    print(f"\n  --> Rendering tumor surface (Marching Cubes) ...")
    render_surface(
        mask,
        out_path = os.path.join(OUTPUT_DIR, "tumor_surface.png"),
        title    = f"3D Tumor Surface -- {patient_id}",
    )

    # ── Step 3: Volume slice mosaic ─────────────────────────────────────────
    print(f"\n  --> Rendering volume slice mosaic ...")
    render_volume_mosaic(
        mask,
        out_path = os.path.join(OUTPUT_DIR, "tumor_volume_render.png"),
    )

    # ── Step 4: Multi-view turntable ────────────────────────────────────────
    print(f"\n  --> Rendering multi-view turntable ...")
    render_multiview(
        mask,
        out_path = os.path.join(OUTPUT_DIR, "tumor_multiview.png"),
    )

    # ── Step 5: Export volume ───────────────────────────────────────────────
    print(f"\n  --> Exporting tumor volume to {VOLUME_DIR} ...")
    export_volume(mask, VOLUME_DIR, patient_id)

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  VISUALIZATION COMPLETE")
    print(f"{'='*65}")
    print(f"  outputs/tumor_surface.png       --> 3D Marching Cubes surface")
    print(f"  outputs/tumor_volume_render.png --> Axial slice mosaic")
    print(f"  outputs/tumor_multiview.png     --> 4-view turntable")
    print(f"  volumes/tumor_volume_*.npy      --> Numpy volume export\n")


if __name__ == "__main__":
    main()
