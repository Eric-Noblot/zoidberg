from pathlib import Path
import numpy as np
from PIL import Image


def load_flat_dataset(dataset_path, img_size=64):
    """
    Charge le dataset sous forme de tableaux numpy aplatis (pour modèles ML).
    Chaque image est redimensionnée en img_size×img_size puis aplatie.

    Retourne : X_train, y_train, X_val, y_val, X_test, y_test
    Labels : 0 = NORMAL, 1 = PNEUMONIA
    """
    dataset_path = Path(dataset_path)
    label_map = {"NORMAL": 0, "PNEUMONIA": 1}

    splits = {}

    for split_name in ["train", "val", "test"]:
        images = []
        labels = []

        for label_name, label_val in label_map.items():
            folder = dataset_path / split_name / label_name

            if not folder.exists():
                print(f"[WARN] {folder} introuvable")
                continue

            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    try:
                        img = Image.open(img_path).convert("L")
                        img = img.resize((img_size, img_size), Image.LANCZOS)
                        arr = np.array(img, dtype=np.float32) / 255.0
                        images.append(arr.flatten())
                        labels.append(label_val)
                    except Exception as e:
                        print(f"[WARN] Erreur {img_path.name}: {e}")

        X = np.array(images)
        y = np.array(labels)
        splits[split_name] = (X, y)

        print(f"  {split_name}: {len(X)} images ({(y==0).sum()} NORMAL, {(y==1).sum()} PNEUMONIA)")

    return (
        splits["train"][0], splits["train"][1],
        splits["val"][0], splits["val"][1],
        splits["test"][0], splits["test"][1],
    )


def load_image_dataset(dataset_path, img_size=224):
    """
    Charge le dataset sous forme de tableaux numpy 2D (pour CNN/DL).
    Chaque image est redimensionnée en img_size×img_size.

    Retourne : X_train, y_train, X_val, y_val, X_test, y_test
    X shape : (N, 1, img_size, img_size) — format channels-first
    Labels : 0 = NORMAL, 1 = PNEUMONIA
    """
    dataset_path = Path(dataset_path)
    label_map = {"NORMAL": 0, "PNEUMONIA": 1}

    splits = {}

    for split_name in ["train", "val", "test"]:
        images = []
        labels = []

        for label_name, label_val in label_map.items():
            folder = dataset_path / split_name / label_name

            if not folder.exists():
                print(f"[WARN] {folder} introuvable")
                continue

            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    try:
                        img = Image.open(img_path).convert("L")
                        img = img.resize((img_size, img_size), Image.LANCZOS)
                        arr = np.array(img, dtype=np.float32) / 255.0
                        images.append(arr)
                        labels.append(label_val)
                    except Exception as e:
                        print(f"[WARN] Erreur {img_path.name}: {e}")

        X = np.array(images).reshape(-1, 1, img_size, img_size)
        y = np.array(labels)
        splits[split_name] = (X, y)

        print(f"  {split_name}: {len(X)} images ({(y==0).sum()} NORMAL, {(y==1).sum()} PNEUMONIA)")

    return (
        splits["train"][0], splits["train"][1],
        splits["val"][0], splits["val"][1],
        splits["test"][0], splits["test"][1],
    )
