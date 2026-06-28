"""
generate_results.py — Batch Processing Pipeline
=================================================
Processes the first N BraTS2020 patients and generates all visual outputs
into the final_results/ directory.

Each patient folder contains:
  prediction.nii        — NIfTI segmentation mask
  overlay_slices.png    — MRI + tumor overlay
  comparison_panel.png  — 4-modality + GT vs Prediction
  gradcam_heatmap.png   — Grad-CAM++ explainability
  3d_tumor.html         — Interactive Plotly 3D visualization
  tumor_metrics.json    — Volume, centroid, Dice, growth predictions
  growth_prediction.png — Gompertz growth curve

Usage:
  python brain_tumor_ai/generate_results.py
  python brain_tumor_ai/generate_results.py --num_patients 5
  python brain_tumor_ai/generate_results.py --output_dir my_results
"""

from __future__ import annotations

import os
import sys
import json
import time
import glob
import argparse
import traceback
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# ── Path setup ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "brain_tumor_ai" else SCRIPT_DIR
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import torch
import nibabel as nib

from brain_tumor_ai.configs.config import CFG
from brain_tumor_ai.inference.predict import (
    load_model, load_patient_all_modalities, run_inference
)
from brain_tumor_ai.analytics.tumor_metrics import (
    compute_all_metrics, compute_volumes
)
from brain_tumor_ai.analytics.growth_prediction import (
    predict_growth, plot_growth_curve
)
from brain_tumor_ai.analytics.growth_simulation import (
    estimate_growth_direction, growth_direction_description
)
from brain_tumor_ai.visualization.overlays import generate_overlay
from brain_tumor_ai.visualization.render_3d_interactive import render_interactive_3d
from brain_tumor_ai.visualization.comparison_panel import generate_comparison_panel
from brain_tumor_ai.visualization.explainability import (
    GradCAMPP3D, render_clinical_overlay
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def discover_patients(data_root: str, max_patients: int = 20) -> list[str]:
    """Find the first N patient directories sorted numerically."""
    pattern = os.path.join(data_root, "BraTS20_Training_*")
    dirs = sorted(glob.glob(pattern))
    dirs = [d for d in dirs if os.path.isdir(d)]
    return dirs[:max_patients]


def generate_tumor_description(metrics: dict, growth_data: dict | None = None) -> str:
    """Generate a natural-language clinical description from metrics."""
    total_mm3 = metrics.get("total_vol_mm3", 0)
    total_cm3 = total_mm3 / 1000.0
    edema = metrics.get("edema_vol_mm3", 0)
    core = metrics.get("core_vol_mm3", 0)
    enhancing = metrics.get("enhancing_vol_mm3", 0)

    cz = metrics.get("centroid_z", 64)
    cy = metrics.get("centroid_y", 64)

    # Use hemisphere from metrics (computed from RAS-oriented mask)
    hemisphere = metrics.get("hemisphere", "unknown")

    brain_mid = CFG.target_size / 2.0
    if cz > brain_mid * 1.3:
        lobe = "frontal"
    elif cz < brain_mid * 0.7:
        lobe = "occipital"
    elif cy > brain_mid:
        lobe = "parietal"
    else:
        lobe = "temporal"

    desc = (
        f"The segmented tumor occupies approximately {total_cm3:.1f} cm³ "
        f"({total_mm3:,.0f} mm³) primarily within the {hemisphere} {lobe} lobe"
    )

    if edema > 0:
        desc += f" with surrounding edema extending into adjacent tissue"
    desc += ". "

    if total_mm3 > 0:
        edema_pct = 100 * edema / total_mm3
        core_pct = 100 * core / total_mm3
        enh_pct = 100 * enhancing / total_mm3
        desc += (
            f"Tumor composition: "
            f"peritumoral edema {edema_pct:.0f}%, "
            f"tumor core {core_pct:.0f}%, "
            f"enhancing tissue {enh_pct:.0f}%. "
        )

    max_diam = metrics.get("max_diameter_mm", 0)
    if max_diam > 0:
        desc += f"Maximum tumor diameter measures {max_diam:.1f} mm. "

    # Dice score if available
    wt_dice = metrics.get("WT_dice", None)
    if wt_dice is not None:
        desc += f"Whole tumor Dice score: {wt_dice}. "

    # HD95 if available
    wt_hd95 = metrics.get("WT_hausdorff95", None)
    if wt_hd95 is not None:
        desc += f"Hausdorff95 distance: {wt_hd95:.1f} mm. "

    # Add growth direction if available
    if growth_data and growth_data.get("tumor_voxels", 0) > 0:
        growth_desc = growth_direction_description(growth_data)
        desc += growth_desc

    return desc


def generate_tumor_report(metrics: dict, growth_data: dict | None,
                          out_path: str) -> str:
    """Generate a readable clinical tumor report and save to text file."""
    pid = metrics.get("patient_id", "Unknown")
    desc = metrics.get("tumor_description", "")

    lines = [
        "=" * 70,
        f"  TUMOR ANALYSIS REPORT — {pid}",
        "=" * 70,
        "",
        "CLINICAL SUMMARY:",
        desc,
        "",
        "VOLUMETRIC ANALYSIS:",
        f"  Total tumor volume:    {metrics.get('total_vol_cm3', 0):.2f} cm³ ({metrics.get('total_vol_mm3', 0):,.0f} mm³)",
        f"  Edema volume:          {metrics.get('edema_vol_cm3', 0):.2f} cm³",
        f"  Tumor core volume:     {metrics.get('core_vol_cm3', 0):.2f} cm³",
        f"  Enhancing volume:      {metrics.get('enhancing_vol_cm3', 0):.2f} cm³",
        f"  Maximum diameter:      {metrics.get('max_diameter_mm', 0):.1f} mm",
        "",
        "SPATIAL INFORMATION:",
        f"  Hemisphere:            {metrics.get('hemisphere', 'unknown')}",
        f"  Centroid (x,y,z):      ({metrics.get('centroid_x', 0):.1f}, {metrics.get('centroid_y', 0):.1f}, {metrics.get('centroid_z', 0):.1f})",
        f"  Bounding box:          ({metrics.get('xmin', 0)},{metrics.get('ymin', 0)},{metrics.get('zmin', 0)}) → ({metrics.get('xmax', 0)},{metrics.get('ymax', 0)},{metrics.get('zmax', 0)})",
        f"  Voxel spacing (mm):    {metrics.get('voxel_spacing', [1,1,1])}",
        "",
    ]

    if "WT_dice" in metrics:
        def _fmt(v):
            try: return f"{float(v):.4f}"
            except: return str(v)
        lines.extend([
            "SEGMENTATION SCORES:",
            f"  Whole Tumor (WT):  Dice={_fmt(metrics.get('WT_dice'))}  IoU={_fmt(metrics.get('WT_iou'))}  HD95={metrics.get('WT_hausdorff95', 'N/A')} mm",
            f"  Tumor Core (TC):   Dice={_fmt(metrics.get('TC_dice'))}  IoU={_fmt(metrics.get('TC_iou'))}  HD95={metrics.get('TC_hausdorff95', 'N/A')} mm",
            f"  Enhancing (ET):    Dice={_fmt(metrics.get('ET_dice'))}  IoU={_fmt(metrics.get('ET_iou'))}  HD95={metrics.get('ET_hausdorff95', 'N/A')} mm",
            "",
        ])

    gp = metrics.get("growth_prediction", {})
    if gp:
        lines.extend([
            "GROWTH PREDICTION (Gompertz model):",
            f"  Current volume:   {gp.get('current_mm3', 0):,.0f} mm³",
            f"  3-month estimate: {gp.get('3_month_mm3', 0):,.0f} mm³ (+{gp.get('growth_pct_3m', 0):.1f}%)",
            f"  6-month estimate: {gp.get('6_month_mm3', 0):,.0f} mm³ (+{gp.get('growth_pct_6m', 0):.1f}%)",
            "",
        ])

    if growth_data and growth_data.get("tumor_voxels", 0) > 0:
        gv = growth_data.get('growth_vector', (0,0,0))
        gv_str = f"({float(gv[0]):.4f}, {float(gv[1]):.4f}, {float(gv[2]):.4f})"
        lines.extend([
            "GROWTH DIRECTION (PCA analysis):",
            f"  Growth vector:     {gv_str}",
            f"  Elongation ratio:  {growth_data.get('elongation_ratio', 1.0):.2f}x",
            "",
        ])

    lines.extend([
        "=" * 70,
        f"  Generated by Brain.AI v3.2 — Residual Attention U-Net",
        "=" * 70,
    ])

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Per-patient processing
# ─────────────────────────────────────────────────────────────────────────────

def process_patient(patient_dir: str, patient_idx: int,
                    model: torch.nn.Module, device: torch.device,
                    output_root: str, use_tta: bool = True) -> dict | None:
    """Process a single patient and generate all outputs."""
    pid_num = f"patient_{patient_idx:03d}"
    out_dir = os.path.join(output_root, pid_num)
    os.makedirs(out_dir, exist_ok=True)

    real_pid = os.path.basename(patient_dir)
    print(f"\n{'='*70}")
    print(f"  [{patient_idx:02d}] {real_pid} → {pid_num}")
    print(f"{'='*70}")

    t0 = time.time()

    try:
        # ── 1. Load patient data ──
        print(f"  Loading MRI data...")
        pdata = load_patient_all_modalities(patient_dir)
        voxel_spacing = pdata.get("voxel_spacing", (1.0, 1.0, 1.0))

        # ── 2. Run inference ──
        print(f"  Running segmentation inference (TTA={use_tta})...")
        mask, probs = run_inference(pdata["tensor"], model, device,
                                     use_tta=use_tta,
                                     mri_volume=pdata.get("flair_raw"))

        # ── 3. Save prediction NIfTI ──
        print(f"  Saving prediction.nii...")
        affine = pdata.get("affine")
        if affine is None:
            affine = np.eye(4)
        nii_img = nib.Nifti1Image(mask.astype(np.int16), affine)
        nib.save(nii_img, os.path.join(out_dir, "prediction.nii"))

        # ── 4. Compute metrics ──
        print(f"  Computing tumor metrics...")
        metrics = compute_all_metrics(real_pid, mask, pdata.get("seg_gt"),
                                       voxel_spacing=voxel_spacing)

        # Add volumes in cm³
        metrics["total_vol_cm3"] = round(metrics.get("total_vol_mm3", 0) / 1000, 3)
        metrics["edema_vol_cm3"] = round(metrics.get("edema_vol_mm3", 0) / 1000, 3)
        metrics["core_vol_cm3"] = round(metrics.get("core_vol_mm3", 0) / 1000, 3)
        metrics["enhancing_vol_cm3"] = round(metrics.get("enhancing_vol_mm3", 0) / 1000, 3)

        # Class distribution percentages
        total = metrics.get("total_vol_mm3", 1)
        if total > 0:
            metrics["edema_pct"] = round(100 * metrics.get("edema_vol_mm3", 0) / total, 1)
            metrics["core_pct"] = round(100 * metrics.get("core_vol_mm3", 0) / total, 1)
            metrics["enhancing_pct"] = round(100 * metrics.get("enhancing_vol_mm3", 0) / total, 1)

        # Growth prediction (Gompertz)
        total_vol = metrics.get("total_vol_mm3", 0)
        if total_vol > 0:
            growth_pred = predict_growth(total_vol)
            metrics["growth_prediction"] = growth_pred

        # Growth direction estimation (PCA)
        growth_data = estimate_growth_direction(mask, voxel_spacing)
        metrics["growth_direction"] = growth_data

        # Tumor description
        metrics["tumor_description"] = generate_tumor_description(metrics, growth_data)
        metrics["voxel_spacing"] = list(voxel_spacing)

        # Save metrics JSON
        print(f"  Saving tumor_metrics.json...")
        with open(os.path.join(out_dir, "tumor_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        # ── 5. Generate overlay ──
        print(f"  Generating overlay_slices.png...")
        generate_overlay(pdata, mask,
                         os.path.join(out_dir, "overlay_slices.png"))

        # ── 6. Generate comparison panel ──
        print(f"  Generating comparison_panel.png...")
        modality_vols = {
            "flair": pdata.get("flair_raw"),
            "t1": pdata.get("t1_raw"),
            "t1ce": pdata.get("t1ce_raw"),
            "t2": pdata.get("t2_raw"),
        }
        generate_comparison_panel(
            modality_vols, mask, pdata.get("seg_gt"),
            real_pid, os.path.join(out_dir, "comparison_panel.png"),
            metrics=metrics,
        )

        # ── 7. Generate 3D visualization (with brain surface from FLAIR) ──
        print(f"  Generating 3d_brain_tumor.html...")
        render_interactive_3d(
            mask, real_pid,
            os.path.join(out_dir, "3d_brain_tumor.html"),
            voxel_spacing=voxel_spacing,
            brain_vol=pdata.get("flair_raw"),
        )

        # ── 8. Generate clinical explainability overlay ──
        print(f"  Generating clinical_explainability.png...")
        try:
            gcam = GradCAMPP3D(model)
            hmap = gcam.compute(pdata["tensor"], device, target_class=3)
            gcam.release()
            render_clinical_overlay(
                pdata["flair_raw"], mask, hmap,
                real_pid,
                os.path.join(out_dir, "clinical_explainability.png")
            )
        except Exception as e:
            print(f"    [WARN] Clinical overlay failed: {e}")

        # ── 9. Generate growth prediction curve ──
        print(f"  Generating growth_prediction.png...")
        if total_vol > 0:
            plot_growth_curve(
                total_vol, real_pid,
                os.path.join(out_dir, "growth_prediction.png")
            )

        # ── 10. Generate tumor report ──
        print(f"  Generating tumor_report.txt...")
        generate_tumor_report(metrics, growth_data,
                              os.path.join(out_dir, "tumor_report.txt"))

        elapsed = time.time() - t0
        print(f"  ✅ Done in {elapsed:.1f}s")

        metrics["_processing_time_s"] = round(elapsed, 1)
        metrics["_patient_dir"] = patient_dir
        metrics["_output_dir"] = out_dir
        return metrics

    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        traceback.print_exc()
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Summary generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_summary(all_metrics: list[dict], output_root: str):
    """Generate aggregated summary.json across all patients."""
    n = len(all_metrics)
    if n == 0:
        return

    summary = {
        "total_patients_processed": n,
        "model": "Residual Attention U-Net v3.2",
        "dataset": "BraTS2020",
    }

    # Aggregate volumes
    vols = [m.get("total_vol_mm3", 0) for m in all_metrics]
    summary["avg_tumor_vol_mm3"] = round(np.mean(vols), 2)
    summary["max_tumor_vol_mm3"] = round(np.max(vols), 2)
    summary["min_tumor_vol_mm3"] = round(np.min(vols), 2)
    summary["std_tumor_vol_mm3"] = round(np.std(vols), 2)

    # Largest tumor
    max_idx = int(np.argmax(vols))
    summary["largest_tumor_patient"] = all_metrics[max_idx].get("patient_id", "")

    # Dice scores if available
    for region in ["WT", "TC", "ET"]:
        key = f"{region}_dice"
        scores = [m.get(key, None) for m in all_metrics if key in m]
        if scores:
            summary[f"avg_{key}"] = round(np.mean(scores), 4)
            summary[f"std_{key}"] = round(np.std(scores), 4)

    # Processing time
    times = [m.get("_processing_time_s", 0) for m in all_metrics]
    summary["total_processing_time_s"] = round(sum(times), 1)
    summary["avg_processing_time_s"] = round(np.mean(times), 1)

    # Per-patient summary
    patient_summary = []
    for m in all_metrics:
        ps = {
            "patient_id": m.get("patient_id", ""),
            "total_vol_mm3": m.get("total_vol_mm3", 0),
            "total_vol_cm3": m.get("total_vol_cm3", 0),
        }
        if "WT_dice" in m:
            ps["WT_dice"] = m["WT_dice"]
        if "TC_dice" in m:
            ps["TC_dice"] = m["TC_dice"]
        if "ET_dice" in m:
            ps["ET_dice"] = m["ET_dice"]
        patient_summary.append(ps)
    summary["patients"] = patient_summary

    out_path = os.path.join(output_root, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n📊 Summary saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Brain.AI Batch Processing Pipeline")
    parser.add_argument("--num_patients", type=int, default=20,
                        help="Number of patients to process (default: 20)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: final_results/)")
    parser.add_argument("--data_root", type=str, default=None,
                        help="BraTS dataset root")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Model checkpoint path")
    parser.add_argument("--no_tta", action="store_true",
                        help="Disable test-time augmentation")
    args = parser.parse_args()

    # Resolve paths
    data_root = args.data_root or CFG.data_root
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "final_results"
    )

    print(f"\n{'='*70}")
    print(f"  🧠 Brain.AI — Batch Processing Pipeline")
    print(f"{'='*70}")
    print(f"  Data root  : {data_root}")
    print(f"  Output     : {output_dir}")
    print(f"  Patients   : {args.num_patients}")
    print(f"  TTA        : {not args.no_tta}")
    print(f"{'='*70}")

    # Discover patients
    patients = discover_patients(data_root, args.num_patients)
    if not patients:
        print(f"  ❌ No patients found in {data_root}")
        return

    print(f"  Found {len(patients)} patients")
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print(f"\n  Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device, args.checkpoint)
    print(f"  Device: {device}")

    # Process all patients
    all_metrics = []
    t_start = time.time()

    for i, patient_dir in enumerate(patients, 1):
        metrics = process_patient(
            patient_dir, i, model, device,
            output_dir, use_tta=not args.no_tta
        )
        if metrics:
            all_metrics.append(metrics)

    # Generate summary
    generate_summary(all_metrics, output_dir)

    total_time = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  ✅ Pipeline complete!")
    print(f"  Patients processed: {len(all_metrics)}/{len(patients)}")
    print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  Results: {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
