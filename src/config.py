from pathlib import Path

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset
DATA_PATH = PROJECT_ROOT / "data" / "chest_Xray"

TRAIN_PATH = DATA_PATH / "train"
TEST_PATH = DATA_PATH / "test"
VAL_PATH = DATA_PATH / "val"

CLASSES = ["NORMAL", "PNEUMONIA"]

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# paramètres cleaning
MIN_SIDE = 224
MIN_STD = 20.0

# HuggingFace dataset
HF_DATASET_NAME = "keremberke/chest-xray-classification"
HF_SUBSET = "full"
HF_IMG_DIR = PROJECT_ROOT / "data" / "_hf_images"