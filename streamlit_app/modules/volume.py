from utils.config import VOXEL_MM3
import numpy as np

def compute_volume(mask: np.ndarray) -> dict:
    """
    Calculates Tumor volume computationally from exact voxel count.
    Divides into sub-regions (Whole Tumor, Tumor Core, Enhancing Tumor)
    for clinical review, supporting authentic multiclass maps.
    """
    unique_labels = set(np.unique(mask).astype(int)) - {0}
    use_model = (3 in unique_labels and 4 not in unique_labels)

    if use_model:
        # Model: 1=Edema, 2=Core, 3=Enhancing
        wt_voxels = (mask > 0).sum()
        tc_voxels = ((mask == 2) | (mask == 3)).sum()
        et_voxels = (mask == 3).sum()
    else:
        # BraTS: 2=Edema, 1=Core, 4=Enhancing
        wt_voxels = (mask > 0).sum()
        tc_voxels = ((mask == 1) | (mask == 4)).sum()
        et_voxels = (mask == 4).sum()

    wt_volume_cm3 = (wt_voxels * VOXEL_MM3) / 1000.0
    tc_volume_cm3 = (tc_voxels * VOXEL_MM3) / 1000.0
    et_volume_cm3 = (et_voxels * VOXEL_MM3) / 1000.0
    
    return {
        "Whole Tumor (WT)": wt_volume_cm3,
        "Tumor Core (TC)": tc_volume_cm3,
        "Enhancing Tumor (ET)": et_volume_cm3
    }
