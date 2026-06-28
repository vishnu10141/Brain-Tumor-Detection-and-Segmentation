"""
render_3d_interactive.py — Realistic 3D Brain + Tumor Visualization
=====================================================================
Produces a clinically realistic interactive 3D scene showing:
  - Semi-transparent brain surface providing anatomical context
  - Tumor sub-regions as colored meshes INSIDE the brain
  - Coordinate axes (X, Y, Z) with labels
  - Tumor centroid marker  
  - Bounding box wireframe
  - Physical dimensions based on voxel spacing

Uses Plotly Mesh3d with proper Phong lighting for realistic appearance.
Exports self-contained HTML.
"""

from __future__ import annotations

import numpy as np

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor_ai.configs.config import CFG


LABELS = {1: "Edema (WT)", 2: "Tumor Core (TC)", 3: "Enhancing (ET)"}
HEX_COLORS = {1: "#2196F3", 2: "#F44336", 3: "#FFC107"}
OPACITIES = {1: 0.40, 2: 0.75, 3: 0.90}


def _extract_mesh(binary: np.ndarray, step_size: int = 2,
                  spacing: tuple = (1.0, 1.0, 1.0)):
    """Extract surface mesh via marching cubes with proper spacing."""
    if not HAS_SKIMAGE or binary.sum() < 30:
        return None
    try:
        verts, faces, _, _ = marching_cubes(
            binary.astype(np.float32), level=0.5,
            step_size=step_size, spacing=spacing
        )
        return verts, faces
    except Exception:
        return None


def _mesh3d_trace(verts, faces, color, name, opacity=0.8):
    """Create a Plotly Mesh3d trace with Phong lighting."""
    return go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=opacity, name=name,
        flatshading=False,
        showlegend=True,
        lighting=dict(
            ambient=0.35,
            diffuse=0.65,
            specular=0.25,
            roughness=0.6,
            fresnel=0.15,
        ),
        lightposition=dict(x=100, y=200, z=150),
    )


def _bbox_wireframe(mask: np.ndarray, spacing=(1., 1., 1.)):
    """Create bounding box wireframe traces."""
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return []
    mins = coords.min(axis=0).astype(float) * np.array(spacing)
    maxs = coords.max(axis=0).astype(float) * np.array(spacing)

    corners = np.array([
        [mins[0], mins[1], mins[2]], [maxs[0], mins[1], mins[2]],
        [maxs[0], maxs[1], mins[2]], [mins[0], maxs[1], mins[2]],
        [mins[0], mins[1], maxs[2]], [maxs[0], mins[1], maxs[2]],
        [maxs[0], maxs[1], maxs[2]], [mins[0], maxs[1], maxs[2]],
    ])
    edges = [
        (0,1),(1,2),(2,3),(3,0),
        (4,5),(5,6),(6,7),(7,4),
        (0,4),(1,5),(2,6),(3,7),
    ]
    traces = []
    for i, (a, b) in enumerate(edges):
        traces.append(go.Scatter3d(
            x=[corners[a][0], corners[b][0]],
            y=[corners[a][1], corners[b][1]],
            z=[corners[a][2], corners[b][2]],
            mode="lines",
            line=dict(color="rgba(0, 201, 255, 0.4)", width=2),
            showlegend=(i == 0),
            name="Bounding Box" if i == 0 else None,
            hoverinfo="skip",
        ))
    return traces


def render_interactive_3d(mask: np.ndarray, patient_id: str,
                          out_path: str,
                          voxel_spacing: tuple = (1.0, 1.0, 1.0),
                          brain_vol: np.ndarray | None = None,
                          show_bbox: bool = True,
                          return_figure: bool = False):
    """
    Generate an interactive 3D HTML visualization of brain + tumor.

    Parameters:
        mask          (D,H,W) int32 segmentation mask {0,1,2,3}
        patient_id    Patient identifier string
        out_path      Output path for HTML file
        voxel_spacing (sz, sy, sx) in mm
        brain_vol     (D,H,W) float32 — MRI volume for brain surface
                      (uses FLAIR or any modality). If None, uses mask>= 0.
        show_bbox     Show tumor bounding box wireframe

    Returns:
        Path to saved HTML file or None
    """
    if not (HAS_SKIMAGE and HAS_PLOTLY):
        print("  [WARN] plotly or scikit-image not available for 3D render.")
        return None

    spacing = voxel_spacing
    traces = []

    # ── Brain surface (semi-transparent) ──
    # Use MRI volume if available for realistic brain shape
    if brain_vol is not None:
        # Threshold the MRI volume to get brain mask
        brain_thresh = brain_vol > np.percentile(brain_vol[brain_vol > 0], 5) if (brain_vol > 0).sum() > 100 else brain_vol > 0
        brain_binary = brain_thresh.astype(np.float32)
    else:
        brain_binary = (mask >= 0).astype(np.float32)

    res = _extract_mesh(brain_binary, step_size=3, spacing=spacing)
    if res:
        v, f = res
        traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color="rgba(200, 200, 215, 0.08)",
            opacity=0.08,
            name="Brain Surface",
            flatshading=False,
            showlegend=True,
            lighting=dict(ambient=0.5, diffuse=0.5, specular=0.1,
                          roughness=0.8),
            lightposition=dict(x=0, y=200, z=200),
        ))

    # ── Tumor sub-regions ──
    drawn = False
    for cls in (1, 2, 3):
        binary = (mask == cls).astype(np.float32)
        if binary.sum() < 20:
            continue
        res = _extract_mesh(binary, step_size=2, spacing=spacing)
        if res:
            v, f = res
            traces.append(_mesh3d_trace(
                v, f, HEX_COLORS[cls], LABELS[cls], OPACITIES[cls]
            ))
            drawn = True

    if not drawn:
        return None

    # ── Tumor centroid marker ──
    coords = np.argwhere(mask > 0)
    if len(coords) > 0:
        centroid = coords.mean(axis=0) * np.array(spacing)
        traces.append(go.Scatter3d(
            x=[centroid[0]], y=[centroid[1]], z=[centroid[2]],
            mode="markers+text",
            marker=dict(size=7, color="#00FF88", symbol="diamond",
                        line=dict(width=1.5, color="white")),
            text=[f"Centroid<br>({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f}) mm"],
            textposition="top center",
            textfont=dict(size=10, color="#ccddee"),
            name="Centroid",
            showlegend=True,
        ))

    # ── Bounding box ──
    if show_bbox:
        traces.extend(_bbox_wireframe(mask, spacing))

    # ── Compute physical info ──
    D, H, W = mask.shape
    phys_dims = (D * spacing[0], H * spacing[1], W * spacing[2])
    tumor_voxels = int((mask > 0).sum())
    voxel_vol = spacing[0] * spacing[1] * spacing[2]
    tumor_vol_mm3 = tumor_voxels * voxel_vol
    tumor_vol_cm3 = tumor_vol_mm3 / 1000.0

    # ── Layout ──
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=(f"<b>🧠 {patient_id}</b> — 3D Brain + Tumor<br>"
                  f"<span style='font-size:12px; color:#8899aa'>"
                  f"Volume: {tumor_vol_cm3:.2f} cm³  |  "
                  f"Voxels: {tumor_voxels:,}  |  "
                  f"Spacing: {spacing[0]:.1f}×{spacing[1]:.1f}×{spacing[2]:.1f} mm</span>"),
            font=dict(size=16, color="white"),
            x=0.5,
        ),
        scene=dict(
            xaxis=dict(title="Superior-Inferior (mm)",
                       backgroundcolor="#0a0e18",
                       gridcolor="#1a2040", showbackground=True,
                       color="#667788", zerolinecolor="#334455"),
            yaxis=dict(title="Anterior-Posterior (mm)",
                       backgroundcolor="#0a0e18",
                       gridcolor="#1a2040", showbackground=True,
                       color="#667788", zerolinecolor="#334455"),
            zaxis=dict(title="Left-Right (mm)",
                       backgroundcolor="#0a0e18",
                       gridcolor="#1a2040", showbackground=True,
                       color="#667788", zerolinecolor="#334455"),
            bgcolor="#0a0e18",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
            aspectmode="data",
        ),
        paper_bgcolor="#0a0e18",
        plot_bgcolor="#0a0e18",
        font=dict(color="white"),
        legend=dict(
            bgcolor="rgba(18, 24, 42, 0.85)",
            bordercolor="rgba(255,255,255,0.1)",
            borderwidth=1,
            font=dict(size=11, color="white"),
            x=0.02, y=0.98,
        ),
        margin=dict(l=0, r=0, t=80, b=0),
        width=1200, height=800,
    )

    if return_figure:
        return fig

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".",
                exist_ok=True)
    fig.write_html(out_path, include_plotlyjs=True, full_html=True,
                   config={"displayModeBar": True, "scrollZoom": True})
    return out_path
