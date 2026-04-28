"""
Calcul et agrégation des métriques d'évaluation.

Toutes les fonctions travaillent à partir de (y_true, y_proba) pour
rester indépendantes du type de modèle (sklearn, Keras, etc.).
"""

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import CV_FOLDS, RANDOM_STATE


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "model",
    fit_time: float = 0.0,
) -> dict[str, Any]:
    """
    Calcule l'ensemble des métriques pour un modèle.

    Le seuil de décision par défaut est 0.5 mais peut être ajusté
    pour optimiser le Recall (recommandé : tester 0.3–0.4 pour le
    churn, car le coût d'un faux-négatif est supérieur à celui d'une
    fausse alarme).

    Parameters
    ----------
    y_true     : labels réels (0/1)
    y_proba    : probabilités de la classe positive (churn=1)
    threshold  : seuil de classification (défaut 0.5)
    model_name : nom affiché dans les résultats
    fit_time   : durée d'entraînement en secondes

    Returns
    -------
    dict avec toutes les métriques
    """
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "model":     model_name,
        "threshold": threshold,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_true, y_proba), 4),
        "pr_auc":    round(average_precision_score(y_true, y_proba), 4),
        "fit_time_s": round(fit_time, 2),
    }


def cross_validate_pipeline(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """
    Cross-validation stratifiée sur le pipeline complet.

    IMPORTANT : le Pipeline sklearn garantit que le preprocessor est
    fitté UNIQUEMENT sur le train de chaque fold (pas de leakage).
    C'est l'argument méthodologique clé pour justifier l'architecture
    Pipeline intégré dans le rapport RNCP.

    Parameters
    ----------
    pipeline     : Pipeline sklearn complet (preprocessor + classifier)
    X_train      : features d'entraînement (non transformées)
    y_train      : labels d'entraînement
    n_folds      : nombre de folds (défaut CV_FOLDS = 5)
    random_state : seed de reproductibilité

    Returns
    -------
    dict : moyennes et écarts-types des métriques CV
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    scoring = {
        "accuracy":        "accuracy",
        "precision":       "precision",
        "recall":          "recall",
        "f1":              "f1",
        "roc_auc":         "roc_auc",
        "average_precision": "average_precision",
    }

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )

    summary: dict[str, float] = {}
    for metric in scoring:
        scores = cv_results[f"test_{metric}"]
        summary[f"cv_{metric}_mean"] = round(float(scores.mean()), 4)
        summary[f"cv_{metric}_std"]  = round(float(scores.std()), 4)

    return summary


def find_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    metric: str = "f1",
) -> tuple[float, float]:
    """
    Cherche le seuil de décision qui maximise la métrique choisie.

    Utile pour optimiser le Recall (coût asymétrique du churn non détecté)
    ou le F1 (équilibre precision/recall).

    Parameters
    ----------
    y_true  : labels réels
    y_proba : probabilités classe positive
    metric  : "f1", "recall", "precision" ou "f1_recall" (produit F1×Recall)

    Returns
    -------
    (optimal_threshold, best_score)
    """
    thresholds  = np.arange(0.1, 0.9, 0.01)
    best_thresh = 0.5
    best_score  = 0.0

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == "f1_recall":
            score = f1_score(y_true, y_pred, zero_division=0) * \
                    recall_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"metric inconnu : {metric}")

        if score > best_score:
            best_score  = score
            best_thresh = t

    return round(float(best_thresh), 2), round(float(best_score), 4)
