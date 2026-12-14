"""Configuration for the PAD-UFES-20 multimodal skin-lesion project."""

from pathlib import Path

# ---------------------------------------------------------------- Paths
DATA_ROOT = Path(r"C:/Users/HP/Desktop/projet2000")
METADATA_PATH = DATA_ROOT / "metadata.csv"
IMAGE_ROOT = DATA_ROOT / "images"

# ---------------------------------------------------------------- Classes
CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]
"""Diagnostic classes (sorted) used consistently across all experiments."""

NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# ---------------------------------------------------------------- Images
IMG_SIZE = 224  # MobileNetV3-Small input resolution

# ---------------------------------------------------------------- Hardware / training
BATCH_SIZE = 8          # small batch: GTX 1650 (4 GB VRAM) / CPU fallback
EPOCHS_IMAGE = 12       # image encoder training
EPOCHS_FUSION = 15      # multimodal fusion head training
EPOCHS_TABULAR = 25     # tabular MLP encoder training
EPOCHS_TEXT = 15        # text encoder training
LEARNING_RATE = 1e-3
DROPOUT = 0.25

EMB_IMAGE_DIM = 576        # MobileNetV3-Small final feature dimension
EMB_TAB_DIM = 64        # neural tabular encoder embedding dimension
EMB_TXT_DIM = 64        # text encoder embedding dimension

RANDOM_SEED = 42
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


DEVICE = "cuda" if _cuda_available() else "cpu"


# ---------------------------------------------------------------- Modality subsets
MODALITY_IMAGE = "image"
MODALITY_TABULAR = "tabular"
MODALITY_TEXT = "text"

FUSION_COMBOS = [
    ("image", "tabular"),
    ("image", "text"),
    ("tabular", "text"),
    ("image", "tabular", "text"),
]
"""Ordered modality combinations trained as multimodal fusion experiments."""
