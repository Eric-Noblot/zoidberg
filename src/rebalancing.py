from pathlib import Path
import random
from PIL import Image


# ========================
# TRANSFORMATIONS
# ========================

def transform_flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def transform_zoom(img, zoom_range=(0.9, 1.1)):
    img = img.convert("L")
    w, h = img.size

    zoom_factor = random.uniform(*zoom_range)

    new_w = int(w * zoom_factor)
    new_h = int(h * zoom_factor)

    zoomed = img.resize((new_w, new_h), Image.BICUBIC)

    if zoom_factor > 1:
        left = (new_w - w) // 2
        top = (new_h - h) // 2
        zoomed = zoomed.crop((left, top, left + w, top + h))
    else:
        background = Image.new("L", (w, h), color=0)
        paste_x = (w - new_w) // 2
        paste_y = (h - new_h) // 2
        background.paste(zoomed, (paste_x, paste_y))
        zoomed = background

    return zoomed


def transform_rot(img, angle_range=(-10, 10)):
    img = img.convert("L")
    angle = random.uniform(*angle_range)

    rotated = img.rotate(
        angle,
        resample=Image.BICUBIC,
        expand=True,
        fillcolor=0
    )

    w, h = rotated.size
    ow, oh = img.size

    left = (w - ow) // 2
    top = (h - oh) // 2

    return rotated.crop((left, top, left + ow, top + oh))


# ========================
# GENERATION DATASET CIBLE
# ========================

def generate_class_dataset(
    paths,
    target_size,
    seed=42
):
    random.seed(seed)

    records = []

    # originaux
    for p in paths:
        records.append((p, "orig"))

    transforms = ["flip", "zoom", "rot"]

    i = 0
    while len(records) < target_size:
        src = paths[i % len(paths)]
        t = transforms[i % len(transforms)]
        records.append((src, t))
        i += 1

    return records


# ========================
# EXPORT IMAGE
# ========================

def export_dataset(records, label, split_name, output_root):

    for idx, (src_path, transform) in enumerate(records):

        src = Path(src_path)
        name = src.stem
        ext = src.suffix.lower()

        new_name = f"{name}_{transform}_{idx}{ext}"

        dst = output_root / split_name / label / new_name
        dst.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(src) as img:

            img = img.convert("L")

            if transform == "flip":
                img = transform_flip(img)

            elif transform == "zoom":
                img = transform_zoom(img)

            elif transform == "rot":
                img = transform_rot(img)

            img.save(dst)