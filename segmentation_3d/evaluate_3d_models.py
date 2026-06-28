import os
import sys
import glob
import torch
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from attention_unet_3d import build_model
from generate_3d_visualizations import load_and_preprocess, predict, TARGET_SIZE

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "MICCAI_BraTS2020_TrainingData")
PATIENT_ID = "BraTS20_Training_003"
PATIENT_DIR = os.path.join(DATA_DIR, PATIENT_ID)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_state_dict(ckpt):
    if "model_state" in ckpt: return ckpt["model_state"]
    if "state_dict" in ckpt: return ckpt["state_dict"]
    if "model_state_dict" in ckpt: return ckpt["model_state_dict"]
    return ckpt

def main():
    # Load Ground Truth
    seg_path = os.path.join(PATIENT_DIR, f"{PATIENT_ID}_seg.nii")
    if not os.path.exists(seg_path):
        seg_path = os.path.join(PATIENT_DIR, f"{PATIENT_ID}_seg.nii.gz")
        
    gt_data = nib.load(seg_path).get_fdata()
    d, h, w = gt_data.shape
    factors = (TARGET_SIZE / d, TARGET_SIZE / h, TARGET_SIZE / w)
    gt_resized = zoom(gt_data, factors, order=0)
    gt_mask = (gt_resized > 0).astype(np.float32)

    image_tensor = load_and_preprocess(PATIENT_DIR, TARGET_SIZE)
    results = []

    for pth_file in glob.glob(os.path.join(MODEL_DIR, "*.pth")):
        model_name = os.path.basename(pth_file)
        
        try:
            ckpt = torch.load(pth_file, map_location=device)
            args_dict = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
            bf = args_dict.get("base_filters", 16)
            
            model = build_model(in_channels=4, out_channels=1, base_filters=bf, device=str(device))
            state_dict = get_state_dict(ckpt)
            
            if "output_conv.weight" not in state_dict and "out.weight" in state_dict: # handle very old stuff maybe
                state_dict["output_conv.weight"] = state_dict.pop("out.weight")
                state_dict["output_conv.bias"] = state_dict.pop("out.bias")
            
            # The original attention_unet_3d checkpoint might not have SE blocks etc.
            # strict=False allows some fuzziness but we'll check if output_conv is there
            try:
                msg = model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                # fall back to strict=False if it's close enough (e.g. SE blocks added)
                msg = model.load_state_dict(state_dict, strict=False)
                # Ensure the core convolutions are loaded (e.g., enc1.conv.block.0.weight)
                if len(msg.missing_keys) > 50:
                    raise ValueError(f"Too many missing keys: {len(msg.missing_keys)}")
            
            model.eval()
            pred_mask = predict(model, image_tensor, device)
            
            intersection = np.sum(pred_mask * gt_mask)
            union = np.sum(pred_mask) + np.sum(gt_mask) - intersection
            
            dice = 2 * intersection / (np.sum(pred_mask) + np.sum(gt_mask) + 1e-8)
            iou = intersection / (union + 1e-8)
            tumor_volume = np.sum(pred_mask)
            
            # Additional check: If Dice is 0.0000 and volume is weird, maybe it's the wrong model completely.
            results.append({
                "name": model_name,
                "dice": float(dice),
                "iou": float(iou),
                "volume": float(tumor_volume)
            })
            
        except Exception as e:
            pass # skip

    print("\nComparison Table:")
    print(f"{'Model Name':<35} | {'Dice':<8} | {'IoU':<8} | {'Tumor Volume':<12}")
    print("-" * 75)
    best_model = None
    best_dice = -1

    for res in sorted(results, key=lambda x: x["dice"], reverse=True):
        print(f"{res['name']:<35} | {res['dice']:.4f}   | {res['iou']:.4f}   | {res['volume']:.0f}")
        if res['dice'] > best_dice:
            best_dice = res['dice']
            best_model = res['name']
            
    print(f"\nBEST_MODEL={best_model}")
    print(f"BEST_DICE={best_dice:.4f}")

if __name__ == "__main__":
    main()
