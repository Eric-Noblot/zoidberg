# =========================
# IMPORTS
# =========================
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DF_CLEAN_PATH = PROJECT_ROOT / "notebooks" / "df_clean.csv"


# =========================
# LOADING IMAGES
# =========================

def load_images(df, size=(224, 224)):
    X = []
    y = []

    for _, row in df.iterrows():
        img = Image.open(row["path"]).convert("L").resize(size)
        arr = np.array(img, dtype=np.float32).flatten()

        X.append(arr)
        y.append(1 if row["label"] == "PNEUMONIA" else 0)

    return np.array(X), np.array(y)


# =========================
# EVALUATION
# =========================

def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }


def print_results(title, metrics):
    print(f"\n{title}")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


# =========================
# FULL PIPELINE
# =========================

def run_experiment(df_train, df_test):
    print("Loading images...")
    X_train, y_train = load_images(df_train)
    X_test, y_test = load_images(df_test)

    print("Standardization...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Dimensionality reduction with PCA...")
    pca = PCA(n_components=100)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    print("Training Logistic Regression...")
    logreg = LogisticRegression(max_iter=1000)
    logreg_metrics = evaluate_model(logreg, X_train, X_test, y_train, y_test)

    print("Training SVM...")
    svm = SVC()
    svm_metrics = evaluate_model(svm, X_train, X_test, y_train, y_test)

    print("\n===== RESULTS WITHOUT INCREASE =====")
    print_results("Logistic Regression", logreg_metrics)
    print_results("SVM", svm_metrics)


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    if not DF_CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"File not found: {DF_CLEAN_PATH}\n"
            "Check if df_clean.csv is in the folder notebooks/."
        )

    df = pd.read_csv(DF_CLEAN_PATH)

    required_columns = {"path", "label", "split"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns in df_clean.csv : {missing}"
        )

    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")

    run_experiment(train_df, test_df)