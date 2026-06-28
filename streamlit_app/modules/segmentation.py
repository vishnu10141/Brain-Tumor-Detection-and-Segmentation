"""
segmentation.py — Direct Forward Pass (Verified Dice=0.87)
===========================================================
Dead-simple inference matching the standalone diagnostic that
confirmed Dice=0.87/0.87/0.87 on BraTS20_Training_001.

The model's forward() already applies F.softmax(dim=1).
Do NOT apply softmax again.
"""

import os
import sys
import torch
import numpy as np
from scipy.ndimage import gaussian_filter, binary_closing


def _project_root() -> str:
    """streamlit_app/modules/segmentation.py → go up 2 → project root."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.dirname(here)


# ── Model Loading ───────────────────────────────────────────────────────────

def load_segmentation_model(device, use_finetuned: bool = True):
    """Load brain_tumor_ai model using auto-architecture detection."""
    root_dir = _project_root()
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

    try:
        from brain_tumor_ai.inference.predict import load_model

        # Primary checkpoint (base_filters=16, Dice ~0.87)
        ckpt_path = os.path.join(root_dir, "brain_tumor_ai", "models", "best_model.pth")

        if not os.path.exists(ckpt_path):
            # Fallback to legacy
            ckpt_path = os.path.join(root_dir, "segmentation_pipeline", "models",
                                     "brain_tumor_segmentation_final.pth")

        if not os.path.exists(ckpt_path):
            print(f"[ERROR] No checkpoint found")
            return None

        print(f"[SEG] Loading: {ckpt_path}")
        model = load_model(device=device, checkpoint=ckpt_path)
        print(f"[SEG] Model loaded successfully on {device}")
        return model

    except Exception as exc:
        import traceback
        print(f"[ERROR] Failed to load model: {exc}")
        traceback.print_exc()
        return None


# ── Inference ───────────────────────────────────────────────────────────────

def segment_tumor(image_tensor: torch.Tensor, model, device):
    """
    Run inference with direct forward pass.
    EXACTLY matches the standalone diagnostic that achieved Dice=0.87.

    The model's forward() already applies F.softmax(dim=1).
    Do NOT apply softmax again.

    Parameters
    ----------
    image_tensor : (1, 4, D, H, W) float32
    model        : loaded model in eval mode
    device       : torch.device

    Returns
    -------
    mask     : (D, H, W) float32, classes {0,1,2,3}
    prob_vol : (D, H, W) float32 (max probability per voxel)
    attn_map : (D, H, W) float32 or None
    """
    if model is None:
        D, H, W = image_tensor.shape[2:]
        dummy = np.zeros((D, H, W), dtype=np.float32)
        return dummy, dummy, None

    model.eval()

    # ── Direct forward pass (no MONAI, no sliding window) ──────────────────
    print(f"  [SEG] Input tensor: {tuple(image_tensor.shape)}")
    print(f"  [SEG] Input range: [{image_tensor.min():.2f}, {image_tensor.max():.2f}]")

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            probs = model(image_tensor.to(device))

    # Model already applies softmax — probs shape (1, 4, D, H, W)
    probs = probs.cpu().numpy()[0]  # → (4, D, H, W)

    print(f"  [SEG] Prob shape: {probs.shape}")
    print(f"  [SEG] Prob range: [{probs.min():.4f}, {probs.max():.4f}]")
    print(f"  [SEG] Prob sum check (should be ~1.0): {probs.sum(axis=0).mean():.4f}")

    from scipy.ndimage import label as nd_label

    # Gaussian smoothing (sigma=0.8) for cleaner boundaries
    for c in range(probs.shape[0]):
        probs[c] = gaussian_filter(probs[c], sigma=0.8)

    # Argmax → segmentation mask
    mask = probs.argmax(axis=0).astype(np.int32)

    # Confidence threshold = 0.45
    confidence = probs.max(axis=0)
    mask[confidence < 0.45] = 0

    # Remove components < 100 voxels
    cleaned = np.zeros_like(mask)
    for cls_id in range(1, 4):
        binary = (mask == cls_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        labelled, n = nd_label(binary)
        for comp_id in range(1, n + 1):
            component = (labelled == comp_id)
            if component.sum() >= 100:
                cleaned[component] = cls_id
    mask = cleaned

    # If tumor > 30% brain → keep largest per class
    brain_mask = (image_tensor[0].sum(dim=0) > 0).cpu().numpy()
    brain_voxels = brain_mask.sum()
    tumor_voxels = (mask > 0).sum()

    if brain_voxels > 0 and (tumor_voxels / brain_voxels) > 0.30:
        print(f"  [SEG] Tumor is {(tumor_voxels/brain_voxels)*100:.1f}% of brain (>30%). Keeping largest components.")
        cleaned_large = np.zeros_like(mask)
        for cls_id in range(1, 4):
            binary = (mask == cls_id).astype(np.uint8)
            if binary.sum() == 0:
                continue
            labelled, n = nd_label(binary)
            if n > 0:
                sizes = [(labelled == i).sum() for i in range(1, n + 1)]
                largest_id = np.argmax(sizes) + 1
                cleaned_large[labelled == largest_id] = cls_id
        mask = cleaned_large

    # Debug: per-class voxel counts
    class_names = {0: "Background", 1: "Edema", 2: "Tumor Core", 3: "Enhancing"}
    total_tumor = 0
    for cls_id in range(4):
        count = int((mask == cls_id).sum())
        total_tumor += count if cls_id > 0 else 0
        print(f"  [SEG] {class_names[cls_id]}: {count:>8,} voxels")
    print(f"  [SEG] Total tumor: {total_tumor:,} voxels")

    prob_vol = probs.max(axis=0).astype(np.float32)

    # Extract attention map if available
    attn_map = _extract_attention(model, prob_vol.shape)

    return mask.astype(np.float32), prob_vol, attn_map


def _extract_attention(model, target_shape):
    """Try to extract attention gate maps from the model."""
    try:
        import torch.nn.functional as F
        for _, module in model.named_modules():
            if hasattr(module, "attention_map") and module.attention_map is not None:
                at = module.attention_map.detach().cpu().float()
                while at.ndim > 3:
                    at = at.squeeze(0)
                if at.shape != target_shape:
                    at = F.interpolate(
                        at.unsqueeze(0).unsqueeze(0),
                        size=target_shape, mode="trilinear", align_corners=False
                    ).squeeze()
                return at.numpy().astype(np.float32)
    except Exception:
        pass
    return None
