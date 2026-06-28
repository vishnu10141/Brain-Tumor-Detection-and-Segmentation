"""
===========================================================================
  BRAIN TUMOR AI SYSTEM - 3D Segmentation Pipeline
  File   : generate_interactive_3d_tumors.py
  Purpose: Generate interactive 3D HTML visualizations (Brain + Tumor)
===========================================================================

  Usage
  -----
    python segmentation_3d/generate_interactive_3d_tumors.py

  Files Output
  ------------
    segmentation_3d/outputs/brain_overlay/brain_tumor_interactive_001.html
    ... (30 patients)
===========================================================================
"""

import os
import sys
import glob
import time
import numpy as np
import torch
import nibabel as nib
from scipy.ndimage import gaussian_filter, zoom

try:
    from skimage.measure import marching_cubes
    import plotly.graph_objects as go
except ImportError:
    print("[ERROR] Required packages missing. Run:")
    print("pip install scikit-image plotly")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "attention_unet_3d_refined.pth")
DATA_ROOT   = os.path.join(
    os.path.dirname(BASE_DIR),
    "MICCAI_BraTS2020_TrainingData",
)
OUT_DIR     = os.path.join(BASE_DIR, "outputs", "brain_overlay")

MODALITIES   = ["flair", "t1", "t1ce", "t2"]
MAX_PATIENTS = 30
TARGET_SIZE  = 96
VOXEL_MM3    = 10.09  # Approx for 96^3 resized BraTS


# ===========================================================================
# Helpers
# ===========================================================================

def find_file(patient_dir: str, suffix: str):
    for ext in [".nii", ".nii.gz"]:
        matches = glob.glob(os.path.join(patient_dir, f"*_{suffix}{ext}"))
        if matches: return matches[0]
    return None

def load_and_preprocess(patient_dir: str, target: int):
    """
    Returns:
      tensor_img     : (1, 4, D, H, W) float32 for model inference
      flair_down     : (D, H, W) float32 raw brain volume (for surface mesh)
    """
    vols = []
    flair_down = None
    
    for mod in MODALITIES:
        path = find_file(patient_dir, mod)
        data = np.asarray(nib.load(path).dataobj, dtype=np.float32)
        
        # Keep raw FLAIR for the brain mesh (before Z-score)
        if mod == "flair":
            d, h, w = data.shape
            flair_down = zoom(data, (target/d, target/h, target/w), order=1).astype(np.float32)

        brain = data > 0
        if brain.sum() > 0:
            m, s = data[brain].mean(), data[brain].std()
            s = s if s > 1e-8 else 1.0
            data = (data - m) / s
            data[~brain] = 0.0

        d, h, w = data.shape
        data = zoom(data, (target/d, target/h, target/w), order=1).astype(np.float32)
        vols.append(data)

    image = np.stack(vols, axis=0)
    return torch.from_numpy(image).unsqueeze(0), flair_down

def load_model(device):
    sys.path.insert(0, BASE_DIR)
    from attention_unet_3d import build_model
    ckpt = torch.load(MODEL_PATH, map_location=device)
    bf = ckpt.get("args", {}).get("base_filters", 16)
    m = build_model(in_channels=4, out_channels=1, base_filters=bf, device=str(device))
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


# ===========================================================================
# Plotly Generation
# ===========================================================================

def create_interactive_html(flair_vol: np.ndarray, mask_vol: np.ndarray, 
                            out_path: str, patient_id: str):
    
    # 1. Extract Brain surface (from FLAIR > minor threshold)
    brain_mask = (flair_vol > np.percentile(flair_vol[flair_vol > 0], 5)).astype(np.float32)
    brain_smooth = gaussian_filter(brain_mask, sigma=1.5)
    
    try:
        b_verts, b_faces, _, _ = marching_cubes(brain_smooth, level=0.5)
    except Exception as e:
        print(f"  [WARN] Brain mesh extraction failed for {patient_id}: {e}")
        return

    # 2. Extract Tumor surface (from predicted mask)
    has_tumor = mask_vol.sum() > 5
    t_verts, t_faces = None, None
    tumor_volume_mm3 = int(mask_vol.sum() * VOXEL_MM3)
    
    if has_tumor:
        tumor_smooth = gaussian_filter(mask_vol, sigma=1.0)
        try:
            t_verts, t_faces, _, _ = marching_cubes(tumor_smooth, level=0.5)
        except Exception:
            has_tumor = False

    # 3. Build Plotly figure
    fig = go.Figure()

    # Add brain mesh (gray, 0.25 opacity)
    fig.add_trace(go.Mesh3d(
        x=b_verts[:, 0], y=b_verts[:, 1], z=b_verts[:, 2],
        i=b_faces[:, 0], j=b_faces[:, 1], k=b_faces[:, 2],
        opacity=0.25,
        color='gray',
        name='Brain Surface',
        hoverinfo='skip'
    ))

    # Add tumor mesh (red, 1.0 opacity, with hover text)
    if has_tumor:
        hover_str = f"Tumor Volume: {tumor_volume_mm3:,} mm³"
        fig.add_trace(go.Mesh3d(
            x=t_verts[:, 0], y=t_verts[:, 1], z=t_verts[:, 2],
            i=t_faces[:, 0], j=t_faces[:, 1], k=t_faces[:, 2],
            opacity=1.0,
            color='#e05252',
            name='Tumor Region',
            text=hover_str,
            hoverinfo='text'
        ))

    # Dark theme layout matching previous scripts
    fig.update_layout(
        title=f"Interactive 3D Brain & Tumor  |  Patient: {patient_id}",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data'
        ),
        paper_bgcolor="#0d1117",
        font=dict(color="white")
    )

    fig.write_html(out_path)


# ===========================================================================
# Main
# ===========================================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cpu")
    print("\n=======================================================")
    print("  TASK: Interactive 3D Brain + Tumor HTML")
    print("=======================================================")
    
    all_dirs = sorted([
        os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT)
        if d.startswith("BraTS20_Training_")
    ])
    
    valid_dirs = []
    for d in all_dirs:
        if all(find_file(d, m) for m in MODALITIES + ["seg"]):
            valid_dirs.append(d)
        if len(valid_dirs) == MAX_PATIENTS: break

    print("Loading model...")
    model = load_model(device)
    
    for i, pdir in enumerate(valid_dirs, 1):
        pid = os.path.basename(pdir)
        out_name = f"brain_tumor_interactive_{i:03d}.html"
        out_path = os.path.join(OUT_DIR, out_name)
        
        print(f"Processing patient {i:02d}/{len(valid_dirs)} [{pid}] ... ", end="", flush=True)
        try:
            img_tens, flair_raw = load_and_preprocess(pdir, TARGET_SIZE)
            with torch.no_grad():
                pred = model(img_tens.to(device)).squeeze().cpu().numpy()
            mask = (pred > 0.5).astype(np.float32)
            
            t0 = time.time()
            create_interactive_html(flair_raw, mask, out_path, pid)
            print(f"saved {out_name} ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"FAILED: {e}")

    print("\nDONE: All HTML visuals saved to", OUT_DIR, "\n")


if __name__ == "__main__":
    main()
