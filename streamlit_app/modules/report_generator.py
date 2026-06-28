"""
report_generator.py — Professional Clinical PDF Report
========================================================
Generates a clean, print-ready medical report using ReportLab Platypus.

The output is designed to look like a real diagnostic report:
  • Proper typography and spacing
  • Section headers with horizontal rules
  • Embedded MRI/segmentation/overlay images
  • Professional clinical tone throughout
  • Aligned layout ready for printing

Public API
----------
generate_pdf_report(
    patient_id, classification, volumes, risk_score, risk_cat,
    clinical_summary=None, scan_shape=None, images=None
) → bytes
"""

import os
import io
import tempfile
import datetime
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _render_slice_image(data_2d, cmap="gray", title=None) -> bytes:
    """Render a 2D array to PNG bytes for PDF embedding."""
    fig, ax = plt.subplots(1, 1, figsize=(3.0, 3.0), dpi=150,
                           facecolor="#000000")
    ax.set_facecolor("#000000")
    sl = data_2d.astype(np.float32)
    nz = sl[sl > 0]
    if nz.size > 10:
        p2, p98 = np.percentile(nz, (2, 98))
        sl = np.clip((sl - p2) / max(p98 - p2, 1e-8), 0, 1)
    else:
        sl = sl / (sl.max() + 1e-8)
    ax.imshow(sl, cmap=cmap, interpolation="bilinear", origin="lower",
              vmin=0, vmax=1)
    ax.axis("off")
    if title:
        ax.set_title(title, color="white", fontsize=8, pad=4)
    plt.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#000000",
                pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _render_overlay_image(mri_2d, mask_2d) -> bytes:
    """Render MRI + segmentation overlay to PNG bytes."""
    fig, ax = plt.subplots(1, 1, figsize=(3.0, 3.0), dpi=150,
                           facecolor="#000000")
    ax.set_facecolor("#000000")
    sl = mri_2d.astype(np.float32)
    nz = sl[sl > 0]
    if nz.size > 10:
        p2, p98 = np.percentile(nz, (2, 98))
        sl = np.clip((sl - p2) / max(p98 - p2, 1e-8), 0, 1)
    else:
        sl = sl / (sl.max() + 1e-8)
    ax.imshow(sl, cmap="gray", interpolation="bilinear", origin="lower",
              vmin=0, vmax=1)
    # Overlay colored mask
    colors = {1: [0, 1, 0, 0.35], 2: [1, 1, 0, 0.35], 3: [1, 0, 0, 0.45]}
    h, w = mask_2d.shape
    overlay = np.zeros((h, w, 4), dtype=np.float32)
    for label, rgba in colors.items():
        region = (mask_2d == label)
        if region.any():
            for c in range(4):
                overlay[region, c] = rgba[c]
    ax.imshow(overlay, interpolation="nearest", origin="lower")
    ax.axis("off")
    ax.set_title("Overlay", color="white", fontsize=8, pad=4)
    plt.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#000000",
                pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _render_mask_image(mask_2d) -> bytes:
    """Render colored segmentation mask on black background."""
    fig, ax = plt.subplots(1, 1, figsize=(3.0, 3.0), dpi=150,
                           facecolor="#000000")
    ax.set_facecolor("#000000")
    h, w = mask_2d.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    colors = {1: [0, 1, 0], 2: [1, 1, 0], 3: [1, 0, 0]}
    for label, clr in colors.items():
        region = (mask_2d == label)
        if region.any():
            for c in range(3):
                rgb[region, c] = clr[c]
    ax.imshow(rgb, interpolation="nearest", origin="lower")
    ax.axis("off")
    ax.set_title("Segmentation", color="white", fontsize=8, pad=4)
    plt.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#000000",
                pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def generate_pdf_report(
    patient_id: str,
    classification: str,
    volumes: dict,
    risk_score: int,
    risk_cat: str,
    clinical_summary: dict | None = None,
    scan_shape: tuple | None = None,
    mri_slice_2d=None,
    mask_slice_2d=None,
) -> bytes:
    """
    Generate a professional clinical PDF report.

    Parameters
    ----------
    patient_id       : str — patient identifier
    classification   : str — tumor class (e.g. "Glioma")
    volumes          : dict — {"Whole Tumor (WT)": float, ...}
    risk_score       : int — 0-100 risk score
    risk_cat         : str — "Low Risk" / "Moderate Risk" / "High Risk"
    clinical_summary : dict — from generate_clinical_summary() (optional)
    scan_shape       : tuple — (D, H, W) of the MRI volume (optional)
    mri_slice_2d     : ndarray — 2D MRI slice for visual evidence (optional)
    mask_slice_2d    : ndarray — 2D mask slice for visual evidence (optional)

    Returns
    -------
    bytes — PDF file content
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.units import inch
        from reportlab.lib.colors import HexColor, black, white
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_LEFT, TA_CENTER
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            HRFlowable, Image as RLImage
        )
    except ImportError:
        return b"Error: reportlab is not installed."

    # ── Setup ─────────────────────────────────────────────────────────
    fd, path = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)

    doc = SimpleDocTemplate(
        path, pagesize=letter,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    s_title = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"],
        fontSize=20, leading=24, alignment=TA_CENTER,
        textColor=HexColor("#1a3a5c"), spaceAfter=4,
    )
    s_subtitle = ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"],
        fontSize=9, alignment=TA_CENTER,
        textColor=HexColor("#6d88a8"), spaceAfter=12,
    )
    s_section = ParagraphStyle(
        "SectionHeader", parent=styles["Heading2"],
        fontSize=13, leading=16, textColor=HexColor("#1a4f8c"),
        spaceBefore=14, spaceAfter=6,
    )
    s_body = ParagraphStyle(
        "BodyText", parent=styles["Normal"],
        fontSize=10, leading=14, textColor=HexColor("#2c3e50"),
        spaceAfter=6,
    )
    s_label = ParagraphStyle(
        "FieldLabel", parent=styles["Normal"],
        fontSize=9, textColor=HexColor("#6d88a8"),
    )
    s_value = ParagraphStyle(
        "FieldValue", parent=styles["Normal"],
        fontSize=10, textColor=HexColor("#1a1a2e"),
    )
    s_disclaimer = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"],
        fontSize=7.5, leading=10, textColor=HexColor("#8899aa"),
        alignment=TA_CENTER, spaceBefore=20,
    )

    elements = []
    hr = HRFlowable(width="100%", thickness=0.5, color=HexColor("#c0d0e0"),
                     spaceAfter=10, spaceBefore=4)

    # ── Title ─────────────────────────────────────────────────────────
    elements.append(Paragraph("BRAIN TUMOR SEGMENTATION REPORT", s_title))
    elements.append(Paragraph(
        f"NeuroScan AI · Clinical Prototype · {datetime.date.today().strftime('%B %d, %Y')}",
        s_subtitle
    ))
    elements.append(hr)

    # ── Section 1: Patient Information ────────────────────────────────
    elements.append(Paragraph("1. Patient Information", s_section))

    patient_data = [
        ["Patient ID", str(patient_id)],
        ["Scan Date", datetime.date.today().strftime("%Y-%m-%d")],
        ["Modalities", "FLAIR, T1, T1ce, T2"],
        ["Referring Physician", "—"],
    ]
    if scan_shape:
        patient_data.append(["Volume Dimensions", f"{scan_shape[0]} × {scan_shape[1]} × {scan_shape[2]} voxels"])
        patient_data.append(["Total Slices", str(scan_shape[0])])

    t_patient = Table(patient_data, colWidths=[2.0 * inch, 4.5 * inch])
    t_patient.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), HexColor("#6d88a8")),
        ("TEXTCOLOR", (1, 0), (1, -1), HexColor("#1a1a2e")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -2), 0.3, HexColor("#e0e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(t_patient)
    elements.append(Spacer(1, 8))
    elements.append(hr)

    # ── Section 2: Scan Overview ──────────────────────────────────────
    elements.append(Paragraph("2. Scan Overview", s_section))
    elements.append(Paragraph(
        f"Four-modality MRI scan (FLAIR, T1, T1-contrast, T2) was processed "
        f"using a 3D Attention U-Net segmentation model. The scan consists of "
        f"{scan_shape[0] if scan_shape else '—'} axial slices at "
        f"{scan_shape[1] if scan_shape else '—'} × {scan_shape[2] if scan_shape else '—'} "
        f"resolution per slice.",
        s_body
    ))
    elements.append(Spacer(1, 4))
    elements.append(hr)

    # ── Section 3: Tumor Analysis ─────────────────────────────────────
    elements.append(Paragraph("3. Tumor Analysis", s_section))

    wt = volumes.get("Whole Tumor (WT)", 0.0)
    tc = volumes.get("Tumor Core (TC)", 0.0)
    et = volumes.get("Enhancing Tumor (ET)", 0.0)

    cs = clinical_summary or {}
    analysis_data = [
        ["Tumor Classification", str(classification)],
        ["Total Volume", f"{wt:.2f} cm³ ({cs.get('size_category', '—')})"],
        ["Brain Occupancy", f"{cs.get('tumor_pct', 0):.2f}%"],
        ["Location", cs.get("location_label", "—")],
        ["Shape", cs.get("shape_description", "—")],
        ["Risk Assessment", f"{risk_cat} (Score: {risk_score}/100)"],
        ["Tumor Core Volume", f"{tc:.2f} cm³"],
        ["Enhancing Volume", f"{et:.2f} cm³"],
    ]

    t_analysis = Table(analysis_data, colWidths=[2.2 * inch, 4.3 * inch])
    t_analysis.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), HexColor("#6d88a8")),
        ("TEXTCOLOR", (1, 0), (1, -1), HexColor("#1a1a2e")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.3, HexColor("#e0e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(t_analysis)

    # Clinical summary narrative
    if cs.get("formatted_summary"):
        elements.append(Spacer(1, 8))
        elements.append(Paragraph(
            f"<b>Clinical Summary:</b> {cs['formatted_summary']}", s_body
        ))

    elements.append(Spacer(1, 4))
    elements.append(hr)

    # ── Section 4: Visual Evidence ────────────────────────────────────
    if mri_slice_2d is not None and mask_slice_2d is not None:
        elements.append(Paragraph("4. Visual Evidence", s_section))
        elements.append(Paragraph(
            "Representative axial slice showing the original MRI scan, "
            "AI-predicted segmentation mask, and composite overlay.",
            s_body
        ))

        # Generate image bytes
        mri_png = _render_slice_image(mri_slice_2d, cmap="gray", title="Original MRI")
        mask_png = _render_mask_image(mask_slice_2d)
        overlay_png = _render_overlay_image(mri_slice_2d, mask_slice_2d)

        # Write temp image files for ReportLab
        img_paths = []
        for png_data in [mri_png, mask_png, overlay_png]:
            fd_img, p_img = tempfile.mkstemp(suffix=".png")
            os.close(fd_img)
            with open(p_img, "wb") as f:
                f.write(png_data)
            img_paths.append(p_img)

        # Build image row table
        img_row = []
        captions = ["Original MRI", "Segmentation", "Overlay"]
        for p_img in img_paths:
            img_row.append(RLImage(p_img, width=2.1 * inch, height=2.1 * inch))

        t_images = Table([img_row, captions], colWidths=[2.2 * inch] * 3)
        t_images.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, 1), 8),
            ("TEXTCOLOR", (0, 1), (-1, 1), HexColor("#6d88a8")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(Spacer(1, 6))
        elements.append(t_images)

        # Clean up temp images after build
        for p_img in img_paths:
            try:
                os.remove(p_img)
            except OSError:
                pass

        elements.append(Spacer(1, 6))
        elements.append(Paragraph(
            "<i>Green = Necrotic Core | Yellow = Peritumoral Edema | Red = Enhancing Tumor</i>",
            ParagraphStyle("ImgLegend", parent=s_body, fontSize=8,
                           textColor=HexColor("#8899aa"), alignment=TA_CENTER)
        ))
        elements.append(hr)

    # ── Disclaimer ────────────────────────────────────────────────────
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(
        "This report was generated by NeuroScan AI (3D Attention U-Net, BraTS2020). "
        "It is intended for research and educational purposes only. "
        "It does not constitute a medical diagnosis and has not been evaluated by the FDA. "
        "All findings require verification by a qualified radiologist.",
        s_disclaimer
    ))

    # ── Build PDF ─────────────────────────────────────────────────────
    # We need to handle the image cleanup issue — images must exist at build time
    # Re-generate temp images for build
    temp_imgs_for_cleanup = []
    if mri_slice_2d is not None and mask_slice_2d is not None:
        mri_png = _render_slice_image(mri_slice_2d, cmap="gray", title="Original MRI")
        mask_png = _render_mask_image(mask_slice_2d)
        overlay_png = _render_overlay_image(mri_slice_2d, mask_slice_2d)

        img_paths_2 = []
        for png_data in [mri_png, mask_png, overlay_png]:
            fd_img, p_img = tempfile.mkstemp(suffix=".png")
            os.close(fd_img)
            with open(p_img, "wb") as f:
                f.write(png_data)
            img_paths_2.append(p_img)
            temp_imgs_for_cleanup.append(p_img)

        # Rebuild the image section with new paths
        img_row_2 = [RLImage(p, width=2.1 * inch, height=2.1 * inch) for p in img_paths_2]
        captions_2 = ["Original MRI", "Segmentation", "Overlay"]
        t_images_2 = Table([img_row_2, captions_2], colWidths=[2.2 * inch] * 3)
        t_images_2.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, 1), 8),
            ("TEXTCOLOR", (0, 1), (-1, 1), HexColor("#6d88a8")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))

        # Replace the old image table in elements
        for i, el in enumerate(elements):
            if isinstance(el, Table) and hasattr(el, '_cellvalues'):
                try:
                    if any(isinstance(cell, RLImage) for row in el._cellvalues for cell in row):
                        elements[i] = t_images_2
                        break
                except Exception:
                    pass

    doc.build(elements)

    # Read and return PDF bytes
    with open(path, "rb") as f:
        pdf_bytes = f.read()

    os.remove(path)
    for p in temp_imgs_for_cleanup:
        try:
            os.remove(p)
        except OSError:
            pass

    return pdf_bytes
