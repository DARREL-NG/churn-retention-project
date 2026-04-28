"""
Fonctions SHAP pour l'interprétabilité globale et locale.

Utilisées dans les notebooks ET dans le dashboard Streamlit (explications individuelles).

Toutes les fonctions travaillent à partir d'un Pipeline sklearn complet :
elles extraient le preprocessor et le classifier, transforment X, puis
calculent les valeurs SHAP via TreeExplainer (LightGBM, RF) ou Explainer
générique.

Note backend : ce module ne fixe PAS matplotlib.use() — c'est à l'appelant
de choisir ('Agg' pour scripts/dashboard, 'inline' pour notebooks).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, RANDOM_STATE


def get_shap_values(
    pipeline: Pipeline,
    X: pd.DataFrame,
    n_samples: int = 500,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Calcule les valeurs SHAP à partir d'un Pipeline sklearn.

    Utilise TreeExplainer pour LightGBM/RF (exact, rapide) et
    KernelExplainer en fallback pour les autres modèles (lent).

    Parameters
    ----------
    pipeline    : Pipeline sklearn fitté (preprocessor + classifier)
    X           : features brutes (non transformées) — DataFrame
    n_samples   : nombre de lignes à échantillonner pour la vitesse
    random_state: seed de reproductibilité

    Returns
    -------
    dict avec les clés :
        explainer     : shap.Explainer fitté
        shap_values   : array (n_samples, n_features) — valeurs classe positive
        feature_names : list[str] — noms après OHE (préfixe num__/cat__ retiré)
        X_transformed : array (n_samples, n_features) — features transformées
        X_sample      : DataFrame (n_samples, ...) — lignes originales
        expected_value: float — valeur de base du modèle (log-odds ou proba)
    """
    # Le classifier est toujours la dernière étape du pipeline
    classifier = pipeline.steps[-1][1]
    # Toutes les étapes sauf la dernière forment le transformateur complet
    # (gère les pipelines 2 étapes : preprocessor → classifier
    #  ET 3 étapes : feature_engineer → preprocessor → classifier)
    transform_pipeline = pipeline[:-1]

    # Étape ColumnTransformer = toujours "preprocessor" (avant ou après FE)
    preprocessor = pipeline.named_steps["preprocessor"]

    # Échantillonnage
    if len(X) > n_samples:
        X_sample = X.sample(n_samples, random_state=random_state).reset_index(drop=True)
    else:
        X_sample = X.reset_index(drop=True)

    X_transformed = transform_pipeline.transform(X_sample)

    raw_names = preprocessor.get_feature_names_out()
    feature_names = [
        str(n).replace("num__", "").replace("cat__", "") for n in raw_names
    ]

    # TreeExplainer pour modèles à base d'arbres (LightGBM, RF, XGBoost)
    try:
        explainer = shap.TreeExplainer(classifier)
        shap_explanation = explainer(X_transformed)
        values = shap_explanation.values
        # Binary classification : shape (n, p) ou (n, p, 2) selon la version SHAP
        if values.ndim == 3:
            values = values[:, :, 1]
        expected_value = (
            explainer.expected_value[1]
            if hasattr(explainer.expected_value, "__len__")
            else float(explainer.expected_value)
        )
    except Exception:
        # Fallback KernelExplainer (plus lent, modèles opaques comme MLP)
        background = shap.sample(X_transformed, 100, random_state=random_state)
        explainer = shap.KernelExplainer(
            lambda x: classifier.predict_proba(x)[:, 1], background
        )
        values = explainer.shap_values(X_transformed[:100], nsamples=100)
        expected_value = float(explainer.expected_value)

    return {
        "explainer":      explainer,
        "shap_values":    np.array(values),
        "feature_names":  feature_names,
        "X_transformed":  X_transformed,
        "X_sample":       X_sample,
        "expected_value": expected_value,
    }


def get_top_features(
    shap_result: dict[str, Any],
    n: int = 20,
) -> pd.DataFrame:
    """
    Retourne un DataFrame classé par importance SHAP (|mean SHAP|).

    Parameters
    ----------
    shap_result : dict retourné par get_shap_values()
    n           : nombre de features à retourner

    Returns
    -------
    pd.DataFrame avec colonnes ['feature', 'mean_abs_shap']
    """
    mean_abs = np.abs(shap_result["shap_values"]).mean(axis=0)
    df = pd.DataFrame({
        "feature":       shap_result["feature_names"],
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)
    return df


def explain_single(
    pipeline: Pipeline,
    X_row: pd.DataFrame,
    shap_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Calcule l'explication SHAP pour une seule observation.

    Utilisé dans le dashboard Streamlit pour les prédictions individuelles.

    Parameters
    ----------
    pipeline    : Pipeline sklearn fitté
    X_row       : DataFrame d'une seule ligne (features brutes)
    shap_result : dict retourné par get_shap_values() (pour réutiliser l'explainer)

    Returns
    -------
    dict avec :
        shap_values_row : array (n_features,)
        feature_names   : list[str]
        feature_values  : array (n_features,) — valeurs transformées
        prediction_proba: float — probabilité de churn
        expected_value  : float
    """
    classifier        = pipeline.steps[-1][1]
    transform_pipeline = pipeline[:-1]
    preprocessor      = pipeline.named_steps["preprocessor"]

    X_transformed_row = transform_pipeline.transform(X_row)
    proba = float(classifier.predict_proba(X_transformed_row)[0, 1])

    try:
        explanation = shap_result["explainer"](X_transformed_row)
        values = explanation.values
        if values.ndim == 3:
            values = values[:, :, 1]
        row_shap = values[0]
    except Exception:
        row_shap = shap_result["explainer"].shap_values(X_transformed_row)[0]

    return {
        "shap_values_row":  np.array(row_shap),
        "feature_names":    shap_result["feature_names"],
        "feature_values":   X_transformed_row[0],
        "prediction_proba": proba,
        "expected_value":   shap_result["expected_value"],
    }
