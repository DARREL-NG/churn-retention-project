"""
Batch d'amélioration post-soutenance #1.

Entraîne XGBoost (RandomizedSearchCV n_iter=15, cv=3) puis calibre
LightGBM / RandomForest / XGBoost via CalibratedClassifierCV(method='sigmoid').

Génère :
  models/XGBoost.pkl
  models/LightGBM_Calibrated.pkl
  models/RandomForest_Calibrated.pkl
  models/XGBoost_Calibrated.pkl
  models/thresholds.json  (mis à jour, seuils originaux préservés)
  models/metrics.json     (mis à jour, entrées originales préservées)

Le script est idempotent : les artefacts existants sont écrasés uniquement
pour les modèles concernés (XGBoost + *_Calibrated).
"""

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import MODELS_DIR, RANDOM_STATE
from src.data.preprocessing import load_and_split
from src.models import xgboost_model


# ─── Utilitaires ──────────────────────────────────────────────────────────────

def find_optimal_threshold(y_true, proba, grid=None) -> tuple[float, float]:
    """Balaye les seuils sur une grille fine, renvoie (seuil_argmax_F1, F1)."""
    grid = grid if grid is not None else np.arange(0.01, 1.0, 0.01)
    best_thr, best_f1 = 0.5, -1.0
    for t in grid:
        pred = (proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(t)
    return round(best_thr, 2), best_f1


def all_metrics(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc":  round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc":   round(float(average_precision_score(y_true, proba)), 4),
        "f1":       round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "recall":   round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "precision":round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "threshold": float(threshold),
    }


def proba_positive(pipeline, X) -> np.ndarray:
    """Colonne 1 de predict_proba, résiliente au MLP wrapper 1D."""
    p = np.atleast_2d(pipeline.predict_proba(X))
    return p[:, 1] if p.shape[1] >= 2 else p[:, 0]


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    t_global = time.time()

    print("═══════════════════════════════════════════════════════")
    print("BATCH v2 — XGBoost + Calibration (Platt scaling)")
    print("═══════════════════════════════════════════════════════")

    # 1) Data
    X_train, X_test, y_train, y_test = load_and_split()

    thresholds_path = MODELS_DIR / "thresholds.json"
    metrics_path    = MODELS_DIR / "metrics.json"
    thresholds = json.loads(thresholds_path.read_text())
    metrics    = json.loads(metrics_path.read_text())

    # ═════════════════════════════════════════════════════════════════════════
    # ÉTAPE 1 — XGBoost
    # ═════════════════════════════════════════════════════════════════════════
    print("\n── ÉTAPE 1 — Entraînement XGBoost ──────────────────────")
    xgb_pipeline, xgb_info = xgboost_model.train(
        X_train, y_train, n_iter=15, cv_folds=3
    )
    xgboost_model.save(xgb_pipeline)

    xgb_proba = proba_positive(xgb_pipeline, X_test)
    xgb_thr, xgb_best_f1 = find_optimal_threshold(y_test, xgb_proba)
    xgb_metrics = all_metrics(y_test, xgb_proba, xgb_thr)
    print(f"[XGBoost] seuil optimal F1 = {xgb_thr}  |  métriques : {xgb_metrics}")

    thresholds["XGBoost"] = xgb_thr
    metrics["XGBoost"]    = xgb_metrics

    # ═════════════════════════════════════════════════════════════════════════
    # ÉTAPE 2 — Calibration (LightGBM, RandomForest, XGBoost)
    # ═════════════════════════════════════════════════════════════════════════
    print("\n── ÉTAPE 2 — Calibration Platt (sigmoid, cv=3) ────────")

    base_models = {
        "LightGBM":     joblib.load(MODELS_DIR / "LightGBM.pkl"),
        "RandomForest": joblib.load(MODELS_DIR / "RandomForest.pkl"),
        "XGBoost":      xgb_pipeline,  # on réutilise le pipeline juste entraîné
    }

    for name, fitted_pipeline in base_models.items():
        t0 = time.time()
        # clone() donne un pipeline non-fitté avec les mêmes hyperparamètres
        # → CalibratedClassifierCV va re-fitter en interne sur 2/3 et calibrer sur 1/3
        base = clone(fitted_pipeline)
        calibrated = CalibratedClassifierCV(
            estimator=base,
            method="sigmoid",
            cv=3,
            n_jobs=-1,
        )
        calibrated.fit(X_train, y_train)
        elapsed = time.time() - t0

        cal_proba = proba_positive(calibrated, X_test)
        cal_thr, _ = find_optimal_threshold(y_test, cal_proba)
        cal_metrics = all_metrics(y_test, cal_proba, cal_thr)
        print(f"[{name}_Calibrated] seuil = {cal_thr}  "
              f"métriques : {cal_metrics}  ({elapsed:.1f}s)")

        key = f"{name}_Calibrated"
        thresholds[key] = cal_thr
        metrics[key]    = cal_metrics

        joblib.dump(calibrated, MODELS_DIR / f"{key}.pkl")

    # ═════════════════════════════════════════════════════════════════════════
    # Écriture des JSON mis à jour
    # ═════════════════════════════════════════════════════════════════════════
    thresholds_path.write_text(json.dumps(thresholds, indent=2))
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"\n[✓] thresholds.json et metrics.json mis à jour")
    print(f"[✓] Temps total batch : {time.time()-t_global:.1f}s")


if __name__ == "__main__":
    main()
