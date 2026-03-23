from pathlib import Path
import shutil
import pandas as pd
from PIL import Image
from datasets import load_dataset, concatenate_datasets


def build_hf_index(hf_img_dir,
                   classes=("NORMAL", "PNEUMONIA"),
                   extensions=(".jpg", ".jpeg", ".png")):
    """Construit un DataFrame à partir d'images HF déjà téléchargées."""
    rows = []
    hf_img_dir = Path(hf_img_dir)

    for label in classes:
        folder = hf_img_dir / label
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in extensions:
                rows.append({
                    "split": "hf",
                    "label": label,
                    "path": str(path),
                    "filename": path.name,
                    "source": "huggingface",
                })

    return pd.DataFrame(rows)


def download_hf_dataset(hf_img_dir, dataset_name, subset="full", force=False):
    """
    Télécharge le dataset HuggingFace et sauvegarde les images sur disque.
    Si les images sont déjà présentes, charge simplement l'index.
    Retourne un DataFrame avec colonnes : split, label, path, filename, source
    """
    hf_img_dir = Path(hf_img_dir)

    if hf_img_dir.exists() and any(hf_img_dir.rglob("*.jpeg")) and not force:
        print(f"Dataset HF déjà téléchargé dans {hf_img_dir}, chargement de l'index...")
        return build_hf_index(hf_img_dir)

    if hf_img_dir.exists():
        shutil.rmtree(hf_img_dir)

    label_map = {0: "NORMAL", 1: "PNEUMONIA"}

    print(f"Téléchargement de {dataset_name} (subset={subset})...")

    ds_train = load_dataset(dataset_name, name=subset, split="train")
    ds_val = load_dataset(dataset_name, name=subset, split="validation")
    ds_test = load_dataset(dataset_name, name=subset, split="test")
    ds_full = concatenate_datasets([ds_train, ds_val, ds_test])

    print(f"  Total HuggingFace : {len(ds_full)} images")

    rows = []
    for i, sample in enumerate(ds_full):
        img = sample["image"]
        label = label_map[sample["labels"]]

        fname = f"hf_{i:05d}.jpeg"
        out_path = hf_img_dir / label / fname
        out_path.parent.mkdir(parents=True, exist_ok=True)

        img.convert("L").save(out_path, "JPEG", quality=95)

        rows.append({
            "split": "hf",
            "label": label,
            "path": str(out_path),
            "filename": fname,
            "source": "huggingface",
        })

    df = pd.DataFrame(rows)

    n_normal = len(df[df["label"] == "NORMAL"])
    n_pneumonia = len(df[df["label"] == "PNEUMONIA"])
    print(f"  NORMAL    : {n_normal}")
    print(f"  PNEUMONIA : {n_pneumonia}")

    return df
