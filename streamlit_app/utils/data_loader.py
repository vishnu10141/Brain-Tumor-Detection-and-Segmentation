import os

def check_directories():
    """Ensure all required directories exist during app startup."""
    from utils.config import MODELS_DIR, DATA_DIR, ASSETS_DIR
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "validation"), exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
