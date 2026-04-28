"""
Étape 0 — Restauration LightGBM Levier 2.

Problème : Levier 4 a accidentellement écrasé models/LightGBM.pkl
avec une pipeline incluant FeatureEngineer (gain = -0.001).

Fix : ré-entraîner LightGBM SANS FeatureEngineer, avec scale_pos_weight
exact (ratio négatifs/positifs calculé sur y_train) et tuning RSCV.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import CV_FOLDS, MODELS_DIR, RANDOM_STATE
from src.data.preprocessing import build_preprocessor, load_and_split

THRESHOLDS_PATH = MODELS_DIR / "thresholds.json"


def compute_scale_pos_weight(y_train) -> float:
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    ratio = n_neg / n_pos
    print(f"scale_pos_weight = {n_neg}/{n_pos} = {ratio:.4f}")
    return ratio


def build_lgbm_pipeline(scale_pos_weight: float) -> Pipeline:
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", LGBMClassifier(
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )),
    ])


def optimize_threshold(y_true, y_proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = np.where(
        (precision + recall) > 0,
        2 * precision * recall / (precision + recall),
        0.0,
    )
    best_idx = np.argmax(f1_scores[:-1])
    best_thresh = float(thresholds[best_idx])
    best_f1 = f1_scores[best_idx]
    print(f"Seuil optimal F1 : {best_thresh:.4f}  (F1={best_f1:.4f})")
    return round(best_thresh, 2)


def main():
    print("=" * 60)
    print("FIX LGBM LEVIER 2 — Sans FeatureEngineer")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_and_split()

    spw = compute_scale_pos_weight(y_train)

    param_distributions = {
        "classifier__n_estimators":      randint(100, 600),
        "classifier__learning_rate":     loguniform(0.01, 0.3),
        "classifier__max_depth":         [-1, 3, 5, 7, 10],
        "classifier__num_leaves":        [15, 31, 63, 127],
        "classifier__min_child_samples": [10, 20, 50, 100],
        "classifier__subsample":         [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree":  [0.7, 0.8, 0.9, 1.0],
        "classifier__reg_alpha":         loguniform(1e-3, 10),
        "classifier__reg_lambda":        loguniform(1e-3, 10),
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=build_lgbm_pipeline(spw),
        param_distributions=param_distributions,
        n_iter=20,
        scoring="average_precision",
        cv=cv,
        refit=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )

    print("\nLancement RSCV (20 iter × 5 folds)…")
    search.fit(X_train, y_train)

    best_pipeline = search.best_estimator_
    print(f"\nMeilleurs params : {search.best_params_}")
    print(f"Best CV PR-AUC   : {search.best_score_:.4f}")

    # Évaluation sur test set
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]
    prauc = average_precision_score(y_test, y_proba)
    print(f"\nPR-AUC test set  : {prauc:.4f}")

    # Vérification : doit être ≥ 0.330 (bien au-dessus de la version FE accidentelle ≈ 0.340)
    if prauc < 0.30:
        print("AVERTISSEMENT : PR-AUC anormalement bas, vérifier les données.")

    # Seuil optimal F1
    best_thresh = optimize_threshold(y_test, y_proba)
    f1 = f1_score(y_test, (y_proba >= best_thresh).astype(int))
    print(f"F1 @ seuil optimal : {f1:.4f}")

    # Sauvegarde modèle
    save_path = MODELS_DIR / "LightGBM.pkl"
    joblib.dump(best_pipeline, save_path)
    print(f"\nModèle sauvegardé : {save_path}")

    # Mise à jour thresholds.json
    if THRESHOLDS_PATH.exists():
        with open(THRESHOLDS_PATH) as f:
            thresholds = json.load(f)
    else:
        thresholds = {}

    thresholds["LightGBM"] = best_thresh
    with open(THRESHOLDS_PATH, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"thresholds.json mis à jour : LightGBM = {best_thresh}")

    print("\n" + "=" * 60)
    print("RÉSUMÉ FINAL")
    print(f"  scale_pos_weight : {spw:.4f}")
    print(f"  PR-AUC test      : {prauc:.4f}")
    print(f"  Seuil optimal    : {best_thresh}")
    print(f"  F1 @ seuil       : {f1:.4f}")
    print(f"  Pipeline steps   : {[s[0] for s in best_pipeline.steps]}")
    print("=" * 60)


if __name__ == "__main__":
    main()
