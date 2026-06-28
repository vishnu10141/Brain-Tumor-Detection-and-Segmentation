"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : generate_3d_visualizations.py
  Purpose: Batch 3D tumor visualization using the trained Attention U-Net
===========================================================================

  For the first 100 BraTS patients this script will:
    1.  Load the trained model from  models/attention_unet_3d.pth
    2.  Load all 4 MRI modalities   (flair, t1, t1ce, t2)
    3.  Run model inference          -> predicted binary tumor mask
    4.  Render a 3D surface + slice mosaic via Marching Cubes
    5.  Save each figure as          outputs/3d_visualizations/tumor_NNN.png

  Run
  ---
    python segmentation_3d/generate_3d_visualizations.py

  Outputs
  -------
    segmentation_3d/outputs/3d_visualizations/tumor_001.png
    segmentation_3d/outputs/3d_visualizations/tumor_002.png
    ...
    segmentation_3d/outputs/3d_visualizations/tumor_100.png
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
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = "models/attention_unet_3d_final.pth"
DATA_ROOT   = os.path.join(
    os.path.dirname(BASE_DIR),
    "MICCAI_BraTS2020_TrainingData",
)
VIZ_DIR     = os.path.join(BASE_DIR, "outputs", "3d_visualizations")

MODALITIES  = ["flair", "t1", "t1ce", "t2"]
MAX_PATIENTS = 100
TARGET_SIZE  = 96          # must match the size used during training

# ---------------------------------------------------------------------------
# Lazy-import optional deps
# ---------------------------------------------------------------------------
try:
    import nibabel as nib
    HAS_NIB = True
except ImportError:
    HAS_NIB = False
    print("[ERROR] nibabel not installed.  Run: pip install nibabel")
    sys.exit(1)

try:
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter, zoom
    HAS_SKIMAGE = True
except ImportError:
    from scipy.ndimage import gaussian_filter, zoom
    HAS_SKIMAGE = False
    print("[WARN] scikit-image not found; surface plots will use scatter.")


# ===========================================================================
# NIfTI helpers
# ===========================================================================

def find_file(patient_dir: str, suffix: str):
    for ext in [".nii", ".nii.gz"]:
        matches = glob.glob(os.path.join(patient_dir, f"*_{suffix}{ext}"))
        if matches:
            return matches[0]
    return None


def load_and_preprocess(patient_dir: str, target: int) -> torch.Tensor:
    """
    Load 4 modalities, z-score normalise each, resize to (target)^3,
    and return a (1, 4, D, H, W) float32 tensor.
    """
    vols = []
    for mod in MODALITIES:
        path = find_file(patient_dir, mod)
        if path is None:
            raise FileNotFoundError(
                f"Missing '{mod}' in {os.path.basename(patient_dir)}"
            )
        data = np.asarray(nib.load(path).dataobj, dtype=np.float32)

        # Z-score over brain voxels
        brain = data > 0
        if brain.sum() > 0:
            m, s = data[brain].mean(), data[brain].std()
            s = s if s > 1e-8 else 1.0
            data = (data - m) / s
            data[~brain] = 0.0

        # Resize to target^3
        d, h, w = data.shape
        factors = (target / d, target / h, target / w)
        data = zoom(data, factors, order=1).astype(np.float32)
        vols.append(data)

    image = np.stack(vols, axis=0)               # (4, D, H, W)
    return torch.from_numpy(image).unsqueeze(0)  # (1, 4, D, H, W)


# ===========================================================================
# Inference
# ===========================================================================

def load_model(model_path: str, device: torch.device):
    sys.path.insert(0, BASE_DIR)
    from attention_unet_3d import build_model

    ckpt = torch.load(model_path, map_location=device)
    args = ckpt.get("args", {})
    bf   = args.get("base_filters", 16)

    model = build_model(
        in_channels  = 4,
        out_channels = 1,
        base_filters = bf,
        device       = str(device),
    )
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()
    return model


@torch.no_grad()
def predict(model: torch.nn.Module, image: torch.Tensor,
            device: torch.device, threshold: float = 0.5) -> np.ndarray:
    """
    Returns binary mask (D, H, W) numpy float32 from a (1,4,D,H,W) tensor.
    """
    image = image.to(device)
    pred  = model(image)                              # (1,1,D,H,W)
    mask  = (pred.squeeze().cpu().numpy() > threshold).astype(np.float32)
    return mask


# ===========================================================================
# Visualization
# ===========================================================================

BG       = "#0d1117"
ANNOT    = "#e8eaed"
GRID_COL = "#1e2935"
TUMOR_C  = "#e05252"


def _surface_ax(ax, mask: np.ndarray, title: str, elev: int, azim: int):
    """Populate one 3D subplot with a Marching-Cubes surface or scatter."""
    ax.set_facecolor(BG)

    if HAS_SKIMAGE and mask.sum() > 0:
        smooth = gaussian_filter(mask, sigma=1.0)
        try:
            verts, faces, _, _ = marching_cubes(smooth, level=0.5)
            mesh = Poly3DCollection(verts[faces], alpha=0.88, linewidth=0)
            mesh.set_facecolor(TUMOR_C)
            mesh.set_edgecolor("none")
            ax.add_collection3d(mesh)
            ax.set_xlim(0, mask.shape[0])
            ax.set_ylim(0, mask.shape[1])
            ax.set_zlim(0, mask.shape[2])
        except Exception:
            _scatter_ax(ax, mask)
    else:
        _scatter_ax(ax, mask)

    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, color=ANNOT, fontsize=9, pad=4)
    ax.set_axis_off()
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor(BG)


def _scatter_ax(ax, mask: np.ndarray):
    coords = np.array(np.where(mask > 0)).T
    if len(coords) > 3000:
        idx    = np.random.choice(len(coords), 3000, replace=False)
        coords = coords[idx]
    if len(coords):
        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=TUMOR_C, alpha=0.3, s=1)
    ax.set_xlim(0, mask.shape[0])
    ax.set_ylim(0, mask.shape[1])
    ax.set_zlim(0, mask.shape[2])


def render_and_save(mask: np.ndarray, patient_id: str,
                    patient_idx: int, out_path: str):
    """
    Compose a 2-row figure:
      Top row  : 3 views of the 3D Marching-Cubes surface (iso/front/top)
      Bottom row: 9 axial slice thumbnails through the tumor volume
    """
    voxels = int(mask.sum())

    fig = plt.figure(figsize=(18, 9), facecolor=BG)
    fig.suptitle(
        f"3D Tumor Visualization  |  Patient: {patient_id}  |  "
        f"Voxels: {voxels:,}",
        color="white", fontsize=12, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(
        2, 9,
        figure=fig,
        hspace=0.35, wspace=0.05,
        left=0.02, right=0.98,
        top=0.92, bottom=0.03,
    )

    # ── Top row: 3 surface views spanning 3 columns each ──────────────────
    views = [
        (20,  45, "Isometric"),
        (0,   0,  "Front"),
        (90,  0,  "Top"),
    ]
    for col_start, (elev, azim, label) in zip([0, 3, 6], views):
        ax3d = fig.add_subplot(
            gs[0, col_start:col_start + 3], projection="3d"
        )
        _surface_ax(ax3d, mask, label, elev, azim)

    # ── Bottom row: 9 axial slices evenly spaced through the volume ────────
    depth   = mask.shape[0]
    indices = np.linspace(0, depth - 1, 9, dtype=int)
    cmap    = plt.get_cmap("hot")

    for col_i, sl_idx in enumerate(indices):
        ax2d = fig.add_subplot(gs[1, col_i])
        ax2d.set_facecolor(BG)
        ax2d.imshow(mask[sl_idx], cmap=cmap, vmin=0, vmax=1,
                    interpolation="nearest", aspect="equal")
        ax2d.set_title(f"z={sl_idx}", color="#888", fontsize=7, pad=2)
        ax2d.axis("off")

    # ── Label indicator when mask is empty ────────────────────────────────
    if voxels == 0:
        fig.text(0.5, 0.5, "No tumor detected in prediction",
                 ha="center", va="center", color="#ff6b6b",
                 fontsize=14, fontweight="bold",
                 transform=fig.transFigure)

    plt.savefig(out_path, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def get_valid_patient_dirs(data_root: str, max_n: int):
    """Return up to max_n patient dirs that have all 5 required files."""
    all_dirs = sorted([
        os.path.join(data_root, d)
        for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
        and d.startswith("BraTS20_Training_")
    ])
    valid = []
    for pdir in all_dirs:
        required = MODALITIES + ["seg"]
        ok = all(find_file(pdir, s) is not None for s in required)
        if ok:
            valid.append(pdir)
        if len(valid) == max_n:
            break
    return valid


def main():
    print()
    print("=" * 65)
    print("   BRAIN TUMOR AI - Batch 3D Visualization Generator")
    print("=" * 65)

    # ── Sanity checks ──────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Trained model not found:\n  {MODEL_PATH}")
        print("  Run  python train_3d_model.py  first.")
        sys.exit(1)

    if not os.path.isdir(DATA_ROOT):
        print(f"[ERROR] BraTS data folder not found:\n  {DATA_ROOT}")
        sys.exit(1)

    os.makedirs(VIZ_DIR, exist_ok=True)

    device = torch.device("cpu")
    print(f"\n  Model   : {MODEL_PATH}")
    print(f"  Data    : {DATA_ROOT}")
    print(f"  Output  : {VIZ_DIR}")
    print(f"  Device  : {device}")
    print(f"  Volume  : {TARGET_SIZE}^3")
    print(f"  Patients: {MAX_PATIENTS}")

    # ── Load model ─────────────────────────────────────────────────────────
    print("\n  Loading trained model ...")
    model = load_model(MODEL_PATH, device)
    print("  Model loaded OK.")

    # ── Patient list ───────────────────────────────────────────────────────
    print(f"\n  Scanning for valid patients ...")
    patient_dirs = get_valid_patient_dirs(DATA_ROOT, MAX_PATIENTS)
    n_patients   = len(patient_dirs)
    print(f"  Found {n_patients} valid patient(s).")

    if n_patients == 0:
        print("[ERROR] No valid patients found.  Check DATA_ROOT path.")
        sys.exit(1)

    # ── Batch loop ─────────────────────────────────────────────────────────
    print(f"\n  Starting visualization loop ...\n")
    t_total  = time.time()
    success  = 0
    failures = []

    for i, pdir in enumerate(patient_dirs, 1):
        patient_id = os.path.basename(pdir)
        out_name   = f"tumor_{i:03d}.png"
        out_path   = os.path.join(VIZ_DIR, out_name)

        print(f"  Processing patient {i}/{n_patients}  [{patient_id}] ...",
              end=" ", flush=True)
        t0 = time.time()

        try:
            # 1. Preprocess
            image = load_and_preprocess(pdir, TARGET_SIZE)

            # 2. Predict
            mask  = predict(model, image, device)

            # 3. Render + save
            render_and_save(mask, patient_id, i, out_path)

            elapsed = time.time() - t0
            voxels  = int(mask.sum())
            print(f"saved {out_name}  [{voxels:,} voxels  {elapsed:.1f}s]")
            success += 1

        except Exception as exc:
            elapsed = time.time() - t0
            print(f"FAILED ({exc})  [{elapsed:.1f}s]")
            failures.append((patient_id, str(exc)))

    # ── Summary ────────────────────────────────────────────────────────────
    total_elapsed = time.time() - t_total
    mm, ss = divmod(int(total_elapsed), 60)

    print(f"\n{'='*65}")
    print(f"  VISUALIZATION COMPLETE")
    print(f"{'='*65}")
    print(f"  Successful : {success} / {n_patients}")
    print(f"  Failed     : {len(failures)}")
    print(f"  Total time : {mm}m {ss}s")
    print(f"  Saved to   : {VIZ_DIR}")

    if failures:
        print(f"\n  Failed patients:")
        for pid, err in failures:
            print(f"    {pid}: {err}")

    print()


if __name__ == "__main__":
    main()
