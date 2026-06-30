"""
API FastAPI — Churn Prediction (EF5)

Endpoints :
  GET  /health          → statut + modèles chargés
  GET  /models          → liste des modèles disponibles + métriques
  POST /predict         → proba + classe (modèle choisi, seuil configurable)
  POST /predict/explain → idem + top-N SHAP (LightGBM/RF uniquement)

Toutes les prédictions passent par le Pipeline sklearn complet
(preprocessor inclus) — zéro leakage garanti.
"""

from __future__ import annotations

import os
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Annotated

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Ajoute le répertoire racine au PYTHONPATH pour les imports src.*
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.interpretability.shap_analysis import get_shap_values, explain_single
from api.schemas import ComparisonResponse, CustomerFeatures, ExplainResponse, PredictResponse, SHAPFeature

# ── Constantes ────────────────────────────────────────────────────────────────

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

AVAILABLE_MODELS = {
    "LightGBM":          "LightGBM.pkl",
    "RandomForest":      "RandomForest.pkl",
    "LogisticRegression":"LogisticRegression.pkl",
    "MLP":               "MLP.pkl",
}

DEFAULT_MODEL   = "LightGBM"
SHAP_N_SAMPLES  = 300

import json as _json

# Seuils optimaux par modèle (optimisés sur F1, test set)
_thresholds_path = MODELS_DIR / "thresholds.json"
if _thresholds_path.exists():
    with open(_thresholds_path) as _f:
        OPTIMAL_THRESHOLDS: dict[str, float] = _json.load(_f)
else:
    OPTIMAL_THRESHOLDS = {}

# Métriques chargées dynamiquement depuis models/metrics.json
# (calculées au seuil optimal F1 sur le test set — mise à jour automatique)
_metrics_path = MODELS_DIR / "metrics.json"
if _metrics_path.exists():
    with open(_metrics_path) as _mf:
        MODEL_METRICS: dict[str, dict] = _json.load(_mf)
else:
    MODEL_METRICS = {}

DEFAULT_THRESHOLD = OPTIMAL_THRESHOLDS.get("LightGBM", 0.47)

# ── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Churn Prediction API",
    description=(
        "API de prédiction du churn client (EFREI M1 — RNCP40875 Bloc 2). "
        "Basée sur 4 modèles ML entraînés sur 10 000 clients SaaS."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Cache modèles & SHAP ──────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _load_model(name: str):
    path = MODELS_DIR / AVAILABLE_MODELS[name]
    if not path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    return joblib.load(path)


@lru_cache(maxsize=None)
def _get_shap_background(model_name: str) -> dict:
    """Pré-calcule le background SHAP (300 obs test) — mis en cache."""
    from src.data.preprocessing import load_and_split
    _, X_test, _, _ = load_and_split()
    pipeline = _load_model(model_name)
    return get_shap_values(pipeline, X_test, n_samples=SHAP_N_SAMPLES)


def _risk_level(proba: float, threshold: float) -> str:
    if proba < threshold * 0.6:
        return "Low"
    if proba < threshold:
        return "Medium"
    return "High"


def _features_to_df(features: CustomerFeatures) -> pd.DataFrame:
    return pd.DataFrame([features.model_dump()])


def _predict_proba_positive(pipeline, X: pd.DataFrame) -> float:
    """
    Renvoie la proba de la classe 1 pour la première ligne de X.

    Le wrapper SciKeras du MLP renvoie un array 1D (shape (2,)) sur 1 ligne
    et un array 2D (shape (n, 2)) sur n>=2 lignes. On normalise via atleast_2d.
    """
    proba = np.atleast_2d(pipeline.predict_proba(X))
    return float(proba[0, 1])


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Monitoring"])
def health():
    """Vérifie que l'API tourne et que les modèles sont accessibles."""
    loaded = []
    missing = []
    for name, fname in AVAILABLE_MODELS.items():
        (loaded if (MODELS_DIR / fname).exists() else missing).append(name)
    return {
        "status":  "ok" if not missing else "degraded",
        "models_loaded":  loaded,
        "models_missing": missing,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/models", tags=["Monitoring"])
def list_models():
    """Liste les modèles disponibles avec leurs métriques d'évaluation."""
    result = {}
    for name in AVAILABLE_MODELS:
        path = MODELS_DIR / AVAILABLE_MODELS[name]
        result[name] = {
            "available": path.exists(),
            "metrics":   MODEL_METRICS.get(name, {}),
        }
    return {"models": result, "default": DEFAULT_MODEL}


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(
    features: CustomerFeatures,
    model:       Annotated[str,        Query(description="Nom du modèle")] = DEFAULT_MODEL,
    threshold:   Annotated[float | None, Query(ge=0.01, le=0.99)] = None,
    customer_id: Annotated[str | None, Query()] = None,
):
    """
    Prédit la probabilité de churn pour un client.

    - **model** : LightGBM (défaut), RandomForest, LogisticRegression, MLP
    - **threshold** : seuil de classification (défaut = seuil optimal F1 par modèle)
    """
    if model not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail=f"Modèle inconnu : {model}. Choix : {list(AVAILABLE_MODELS)}")

    effective_threshold = threshold if threshold is not None else OPTIMAL_THRESHOLDS.get(model, 0.5)

    try:
        pipeline = _load_model(model)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    X = _features_to_df(features)
    proba = _predict_proba_positive(pipeline, X)
    pred  = int(proba >= effective_threshold)
    threshold = effective_threshold

    return PredictResponse(
        customer_id=customer_id,
        model_used=model,
        threshold=threshold,
        churn_proba=round(proba, 4),
        churn_prediction=pred,
        risk_level=_risk_level(proba, threshold),
    )


@app.post("/predict/explain", response_model=ExplainResponse, tags=["Prediction"])
def predict_explain(
    features: CustomerFeatures,
    model:       Annotated[str,         Query(description="Modèle (TreeExplainer requis)")] = "LightGBM",
    threshold:   Annotated[float | None, Query(ge=0.01, le=0.99)] = None,
    top_n:       Annotated[int,         Query(ge=1, le=30)] = 10,
    customer_id: Annotated[str | None,  Query()] = None,
):
    """
    Prédit + explique via SHAP (TreeExplainer).

    - Disponible pour **LightGBM** et **RandomForest** (arbre natif, rapide).
    - LogisticRegression et MLP utilisent KernelExplainer (lent, ~10 s).
    - **top_n** : nombre de features SHAP retournées (défaut 10).
    """
    if model not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail=f"Modèle inconnu : {model}")

    effective_threshold = threshold if threshold is not None else OPTIMAL_THRESHOLDS.get(model, 0.5)

    try:
        pipeline = _load_model(model)
        shap_result = _get_shap_background(model)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur SHAP background : {e}")

    X_row = _features_to_df(features)

    try:
        single = explain_single(pipeline, X_row, shap_result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur SHAP individuel : {e}")

    proba = single["prediction_proba"]
    pred  = int(proba >= effective_threshold)
    threshold = effective_threshold

    # Top-N features par |SHAP|
    idx_sorted = np.argsort(np.abs(single["shap_values_row"]))[::-1][:top_n]
    top_features = [
        SHAPFeature(
            feature=single["feature_names"][i],
            shap_value=round(float(single["shap_values_row"][i]), 6),
            feature_value=round(float(single["feature_values"][i]), 4),
        )
        for i in idx_sorted
    ]

    return ExplainResponse(
        customer_id=customer_id,
        model_used=model,
        threshold=threshold,
        churn_proba=round(proba, 4),
        churn_prediction=pred,
        risk_level=_risk_level(proba, threshold),
        expected_value=round(single["expected_value"], 6),
        top_features=top_features,
    )


@app.post("/predict/comparison", response_model=ComparisonResponse, tags=["Prediction"])
def predict_comparison(
    features:    CustomerFeatures,
    customer_id: Annotated[str | None, Query()] = None,
):
    """
    Prédit avec les deux modèles finaux en parallèle.

    - **LightGBM** (F1-équilibré, seuil 0.47) — campagnes CRM à budget contrôlé
    - **RandomForest + FE** (recall-first, seuil 0.53) — programme rétention large

    La recommandation est "agree_churn" si les deux modèles s'accordent sur churn=1,
    "agree_no_churn" si accord sur churn=0, sinon "disagree" avec modèle majoritaire.
    """
    X = _features_to_df(features)
    responses = {}

    for model_key, display in [("LightGBM", "LightGBM"), ("RandomForest", "RandomForest")]:
        if model_key not in AVAILABLE_MODELS:
            raise HTTPException(status_code=503, detail=f"Modèle {model_key} non disponible")
        try:
            pipeline = _load_model(model_key)
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))

        thresh = OPTIMAL_THRESHOLDS.get(model_key, 0.5)
        proba  = _predict_proba_positive(pipeline, X)
        pred   = int(proba >= thresh)
        responses[display] = PredictResponse(
            customer_id=customer_id,
            model_used=display,
            threshold=thresh,
            churn_proba=round(proba, 4),
            churn_prediction=pred,
            risk_level=_risk_level(proba, thresh),
        )

    lgbm_pred = responses["LightGBM"].churn_prediction
    rf_pred   = responses["RandomForest"].churn_prediction
    if lgbm_pred == 1 and rf_pred == 1:
        recommendation = "agree_churn — action rétention fortement recommandée"
    elif lgbm_pred == 0 and rf_pred == 0:
        recommendation = "agree_no_churn — client stable"
    elif rf_pred == 1:
        recommendation = "disagree — RF détecte risque (recall-first), LightGBM non"
    else:
        recommendation = "disagree — LightGBM détecte risque (F1-balanced), RF non"

    return ComparisonResponse(
        customer_id=customer_id,
        lgbm=responses["LightGBM"],
        random_forest=responses["RandomForest"],
        recommendation=recommendation,
    )
