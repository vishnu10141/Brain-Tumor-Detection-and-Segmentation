"""
evaluation.py
=============
Model evaluation metrics for brain tumor segmentation.

Computes per-volume and per-slice metrics from predicted binary masks
and ground truth masks.

Public API
----------
compute_metrics(pred_mask, gt_mask)  → dict
    Keys: dice, iou, precision, recall, f1

compare_models(metrics_a, metrics_b, labels) → plotly.Figure
    Interactive bar chart comparing two model metric sets.
"""

import numpy as np
import plotly.graph_objects as go


# ──────────────────────────────────────────────────────────────────────────────
# Core Metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    pred_mask: np.ndarray,
    gt_mask:   np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Compute binary segmentation metrics.

    Parameters
    ----------
    pred_mask : (D, H, W) float32 — model sigmoid output or binary mask
    gt_mask   : (D, H, W) float32 — ground truth binary mask
    threshold : float — binarization threshold for prob maps

    Returns
    -------
    dict with keys: dice, iou, precision, recall, f1, tp, fp, fn
    """
    # Shape guard — if shapes differ, align to pred_mask shape
    if pred_mask.shape != gt_mask.shape:
        from scipy.ndimage import zoom as _zoom
        _scale = np.array(pred_mask.shape) / np.array(gt_mask.shape)
        gt_mask = _zoom(gt_mask.astype(np.float32), _scale, order=0)

    # Binarize for WT
    if pred_mask.max() > 1.0:
        p = (pred_mask > 0).astype(np.float32).ravel()
    else:
        p = (pred_mask > threshold).astype(np.float32).ravel()
    t = (gt_mask > 0).astype(np.float32).ravel()

    tp = float((p * t).sum())
    fp = float((p * (1 - t)).sum())
    fn = float(((1 - p) * t).sum())

    prec  = tp / (tp + fp + 1e-8)
    rec   = tp / (tp + fn + 1e-8)
    f1    = 2 * prec * rec / (prec + rec + 1e-8)
    denom = p.sum() + t.sum()
    dice  = 2 * tp / (denom + 1e-8) if denom > 0 else 1.0
    iou   = tp / (tp + fp + fn + 1e-8) if (tp + fp + fn) > 0 else 1.0

    metrics = {
        "dice":      round(dice, 4),
        "iou":       round(iou, 4),
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "tp":        int(tp),
        "fp":        int(fp),
        "fn":        int(fn),
    }

    # If it's a discrete multiclass mask, compute subregion dice
    if gt_mask.max() > 1 and pred_mask.max() > 1:
        unique = set(np.unique(pred_mask).astype(int)) - {0}
        use_model = (3 in unique and 4 not in unique)
        
        # TC
        if use_model:
            p_tc = ((pred_mask == 2) | (pred_mask == 3)).astype(np.float32).ravel()
        else:
            p_tc = ((pred_mask == 1) | (pred_mask == 4)).astype(np.float32).ravel()
            
        t_tc = ((gt_mask == 1) | (gt_mask == 4)).astype(np.float32).ravel()
        
        den_tc = p_tc.sum() + t_tc.sum()
        dsc_tc = float(2 * (p_tc * t_tc).sum() / (den_tc + 1e-8)) if den_tc > 0 else 1.0
        
        # ET
        if use_model:
            p_et = (pred_mask == 3).astype(np.float32).ravel()
        else:
            p_et = (pred_mask == 4).astype(np.float32).ravel()
            
        t_et = (gt_mask == 4).astype(np.float32).ravel()
        
        den_et = p_et.sum() + t_et.sum()
        dsc_et = float(2 * (p_et * t_et).sum() / (den_et + 1e-8)) if den_et > 0 else 1.0

        metrics["dice_tc"] = round(dsc_tc, 4)
        metrics["dice_et"] = round(dsc_et, 4)

    return metrics


def metrics_display_table(metrics: dict) -> dict:
    """Format metrics dict into a Streamlit-displayable table structure."""
    key_display = {
        "dice": "Dice (WT)",
        "dice_tc": "Dice (TC)",
        "dice_et": "Dice (ET)",
        "iou": "IoU",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1 Score",
    }
    
    # Filter to only keys present in metrics
    valid_key_display = {k: v for k, v in key_display.items() if k in metrics}
    
    return {
        "Metric": list(valid_key_display.values()),
        "Value": [f"{metrics[k]:.4f}" for k in valid_key_display],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Model Comparison Chart
# ──────────────────────────────────────────────────────────────────────────────

BG = "#0d1117"
_METRIC_KEYS = ["dice", "iou", "precision", "recall", "f1"]
_METRIC_NAMES = ["Dice", "IoU", "Precision", "Recall", "F1"]


def compare_models(
    metrics_a: dict,
    metrics_b: dict,
    label_a: str = "Original Model",
    label_b: str = "Fine-Tuned Model",
) -> go.Figure:
    """
    Grouped bar chart comparing two sets of evaluation metrics.

    Parameters
    ----------
    metrics_a / metrics_b : dicts from compute_metrics()
    label_a / label_b     : display names for the two models

    Returns
    -------
    Plotly Figure ready for st.plotly_chart()
    """
    vals_a = [metrics_a.get(k, 0) for k in _METRIC_KEYS]
    vals_b = [metrics_b.get(k, 0) for k in _METRIC_KEYS]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name=label_a,
        x=_METRIC_NAMES, y=vals_a,
        marker_color="#00c9ff", opacity=0.85,
        text=[f"{v:.3f}" for v in vals_a],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name=label_b,
        x=_METRIC_NAMES, y=vals_b,
        marker_color="#f1c40f", opacity=0.85,
        text=[f"{v:.3f}" for v in vals_b],
        textposition="outside",
    ))

    fig.update_layout(
        title="Model Evaluation Comparison",
        barmode="group",
        yaxis=dict(range=[0, 1.1], title="Score"),
        xaxis=dict(title="Metric"),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color="white"),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(30,41,51,0.8)",
                    bordercolor="#333", borderwidth=1),
        margin=dict(t=50, b=40, l=40, r=20),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#1e2935")
    return fig
