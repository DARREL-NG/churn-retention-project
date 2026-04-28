"""
Orchestrateur générique : entraîner un Pipeline sklearn et l'évaluer sur le test set.

La logique de tuning (RandomizedSearchCV) reste dans chaque module de modèle
(baseline.py, etc.). Ce module fournit l'interface commune utilisée dans les
notebooks et l'API.
"""

import time
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR
from src.evaluation.metrics import compute_metrics


def train_and_evaluate(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "model",
    threshold: float = 0.5,
    save_model: bool = True,
) -> dict[str, Any]:
    """
    Entraîne un Pipeline sklearn et l'évalue sur le test set.

    Le pipeline est fitté IN-PLACE : après l'appel, l'objet passé en paramètre
    est utilisable pour predict() et predict_proba().

    Parameters
    ----------
    pipeline   : Pipeline sklearn complet (preprocessor + classifier), non fitté
    X_train    : features d'entraînement (brutes, non transformées)
    y_train    : labels d'entraînement
    X_test     : features de test (brutes)
    y_test     : labels de test
    model_name : identifiant du modèle (nom de fichier .pkl si sauvegarde)
    threshold  : seuil de décision pour les métriques seuil-dépendantes (défaut 0.5)
    save_model : si True, sérialise le pipeline dans models/{model_name}.pkl

    Returns
    -------
    dict contenant : model, threshold, accuracy, precision, recall, f1,
                     roc_auc, pr_auc, fit_time_s, save_path
    """
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    fit_time = time.time() - t0

    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(
        y_true=y_test,
        y_proba=y_proba,
        threshold=threshold,
        model_name=model_name,
        fit_time=fit_time,
    )

    if save_model:
        save_path = MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(pipeline, save_path)
        print(f"[{model_name}] Modèle sauvegardé → {save_path}")
        metrics["save_path"] = str(save_path)
    else:
        metrics["save_path"] = None

    return metrics
