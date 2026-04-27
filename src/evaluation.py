import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    Calcule les métriques standard pour la classification binaire.
    Labels : 0 = NORMAL, 1 = PNEUMONIA
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1),
        "Recall (Sensibilité)": recall_score(y_true, y_pred, pos_label=1),
        "Spécificité": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "F1-Score": f1_score(y_true, y_pred, pos_label=1),
    }

    if y_prob is not None:
        metrics["AUC-ROC"] = roc_auc_score(y_true, y_prob)

    return metrics


def display_metrics(metrics, model_name):
    """Affiche les métriques sous forme de tableau formaté."""
    df = pd.DataFrame({
        "Métrique": list(metrics.keys()),
        "Valeur": [f"{v:.4f}" for v in metrics.values()]
    })
    print(f"\n{'='*50}")
    print(f"  RÉSULTATS — {model_name}")
    print(f"{'='*50}")
    print(df.to_string(index=False))
    print(f"{'='*50}\n")
    return df


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Affiche la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["NORMAL", "PNEUMONIA"],
                yticklabels=["NORMAL", "PNEUMONIA"])
    plt.title(f"Matrice de confusion — {model_name}")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_prob, model_name):
    """Affiche la courbe ROC."""
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2,
             label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(f"Courbe ROC — {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
