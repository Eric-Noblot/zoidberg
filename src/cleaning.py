from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from PIL import Image


# =========================
# BUILD DATASET INDEX
# =========================

def build_image_index(dataset_root,
                      classes=("NORMAL", "PNEUMONIA"),
                      splits=("train", "test", "val"),
                      extensions=(".jpg", ".jpeg", ".png")):

    rows = []
    dataset_root = Path(dataset_root)

    for split in splits:
        for label in classes:
            folder = dataset_root / split / label

            if not folder.exists():
                continue

            for path in folder.iterdir():
                if path.is_file() and path.suffix.lower() in extensions:
                    rows.append({
                        "split": split,
                        "label": label,
                        "path": str(path),
                        "filename": path.name,
                    })

    return pd.DataFrame(rows)


# =========================
# HASH
# =========================

def md5_hash(path, chunk_size=8192):
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def add_md5_column(df):
    df = df.copy()
    df["md5"] = df["path"].apply(md5_hash)
    return df


def remove_duplicates(df):
    return df.drop_duplicates(subset="md5", keep="first").copy()


# =========================
# IMAGE QUALITY VALIDATION
# =========================

def intensity_std(img: Image.Image) -> float:
    arr = np.array(img.convert("L"), dtype=np.float32)
    return float(arr.std())


def validate_image_quality(path,
                           min_side=224,
                           min_std=20.0):

    try:
        with Image.open(path) as img:

            img = img.convert("L")

            w, h = img.size

            if min(w, h) < min_side:
                return False, f"too_small ({w}x{h})"

            arr = np.array(img, dtype=np.float32)
            std = float(arr.std())

            if std < min_std:
                return False, f"low_contrast std={std:.2f}"

            return True, f"ok_gray std={std:.2f}"

    except Exception as e:
        return False, f"corrupted_or_error: {e}"


# =========================
# GLOBAL VALIDATION PIPELINE
# =========================

def validate_dataframe(df,
                       min_side=224,
                       min_std=20.0):

    reports = []

    for _, row in df.iterrows():

        is_valid, reason = validate_image_quality(
            row["path"],
            min_side=min_side,
            min_std=min_std
        )

        status = "ok" if is_valid else "rejected"

        reports.append({
            **row.to_dict(),
            "status": status,
            "reason": reason
        })

    return pd.DataFrame(reports)