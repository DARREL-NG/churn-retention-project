"""
Génération du tableau comparatif des modèles et sauvegarde des figures.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.config import FIGURES_DIR


def build_comparison_table(results: list[dict]) -> pd.DataFrame:
    """
    Construit un DataFrame comparatif trié par PR-AUC décroissant.

    Parameters
    ----------
    results : liste de dicts retournés par compute_metrics()

    Returns
    -------
    pd.DataFrame avec index = nom du modèle
    """
    df = pd.DataFrame(results).set_index("model")
    df = df.sort_values("pr_auc", ascending=False)
    return df


def plot_roc_curves(
    model_results: list[dict],
    save_path: Path | None = None,
) -> None:
    """Courbes ROC superposées pour tous les modèles."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for res in model_results:
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_proba"])
        auc_val = float(np.trapz(tpr, fpr))
        ax.plot(fpr, tpr, linewidth=2,
                label=f'{res["name"]} (AUC={auc_val:.3f})')

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aléatoire (AUC=0.5)")
    ax.set_xlabel("Taux de Faux Positifs (FPR)")
    ax.set_ylabel("Taux de Vrais Positifs (Recall)")
    ax.set_title("Courbes ROC — Comparaison des modèles", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()

    path = save_path or FIGURES_DIR / "roc_curves_comparison.png"
    plt.savefig(path)
    plt.close()
    print(f"Sauvegardé : {path.name}")


def plot_pr_curves(
    model_results: list[dict],
    save_path: Path | None = None,
) -> None:
    """Courbes Precision-Recall (plus informatives que ROC sur données déséquilibrées)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for res in model_results:
        precision, recall, _ = precision_recall_curve(res["y_true"], res["y_proba"])
        pr_auc = average_precision_score(res["y_true"], res["y_proba"])
        ax.plot(recall, precision, linewidth=2,
                label=f'{res["name"]} (PR-AUC={pr_auc:.3f})')

    baseline = np.asarray(res["y_true"]).mean()
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1,
               label=f"Baseline aléatoire ({baseline:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Courbes Precision-Recall — Comparaison des modèles",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()

    path = save_path or FIGURES_DIR / "pr_curves_comparison.png"
    plt.savefig(path)
    plt.close()
    print(f"Sauvegardé : {path.name}")


def plot_confusion_matrices(
    model_results: list[dict],
    save_path: Path | None = None,
) -> None:
    """Matrices de confusion côte à côte."""
    n = len(model_results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, model_results):
        threshold = res.get("threshold", 0.5)
        y_pred = (np.asarray(res["y_proba"]) >= threshold).astype(int)
        cm = confusion_matrix(res["y_true"], y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Non-churn", "Churn"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f'{res["name"]}\n(seuil={threshold})', fontsize=10, fontweight="bold")

    plt.suptitle("Matrices de confusion", fontsize=13, fontweight="bold")
    plt.tight_layout()

    path = save_path or FIGURES_DIR / "confusion_matrices.png"
    plt.savefig(path)
    plt.close()
    print(f"Sauvegardé : {path.name}")
