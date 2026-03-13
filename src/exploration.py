import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt


def add_intensity_features(df):
    means, stds, p5s, p50s, p95s = [], [], [], [], []

    for path in df["path"]:

        with Image.open(path) as img:
            img = img.convert("L")
            arr = np.array(img, dtype=np.float32)

        means.append(arr.mean())
        stds.append(arr.std())
        p5s.append(np.percentile(arr, 5))
        p50s.append(np.percentile(arr, 50))
        p95s.append(np.percentile(arr, 95))

    df = df.copy()

    df["int_mean"] = means
    df["int_std"] = stds
    df["int_p5"] = p5s
    df["int_p50"] = p50s
    df["int_p95"] = p95s
    df["int_contrast"] = df["int_p95"] - df["int_p5"]

    return df


def plot_pixel_hist(path, title="Histogramme de luminance"):
    with Image.open(path) as img:
        arr = np.array(img.convert("L"))

    plt.figure(figsize=(6,4))
    plt.hist(arr.ravel(), bins=256)
    plt.xlabel("Intensité (0=noir, 255=blanc)")
    plt.ylabel("Nombre de pixels")
    plt.title(title)
    plt.show()