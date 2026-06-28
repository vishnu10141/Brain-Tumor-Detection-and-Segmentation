"""
kaggle_train.py — One-command Kaggle training script
======================================================
Usage in a Kaggle notebook cell:

    !python brain_tumor_ai/kaggle_train.py

Or from a notebook cell:

    import sys
    sys.path.insert(0, "/kaggle/working")
    from brain_tumor_ai.training.train import main
    main()

Requirements:
  - Attach the BraTS2020 dataset to your Kaggle notebook
  - Enable GPU accelerator (Tesla T4 recommended)

The pipeline automatically:
  - Detects the dataset location in /kaggle/input/
  - Uses memory-safe settings (96³ patches, 16 base filters)
  - Saves models to /kaggle/working/models/
  - Saves training curves to /kaggle/working/outputs/
  - Handles GPU OOM gracefully
"""

import os
import sys

# Ensure brain_tumor_ai package is importable
# Works whether the package is in /kaggle/working/ or the current directory
for candidate in ["/kaggle/working", os.path.dirname(os.path.abspath(__file__))]:
    if os.path.isdir(os.path.join(candidate, "brain_tumor_ai")):
        sys.path.insert(0, candidate)
        break

from brain_tumor_ai.configs.config import CFG, IS_KAGGLE
from brain_tumor_ai.training.train import main

if __name__ == "__main__":
    print(f"Environment: {'Kaggle' if IS_KAGGLE else 'Local'}")
    print(f"Data root  : {CFG.data_root}")
    print(f"Model dir  : {CFG.model_dir}")
    print(f"Patch size : {CFG.target_size}³")
    print(f"Filters    : {CFG.base_filters}")
    print()

    # Start training with all defaults from CFG
    main()
