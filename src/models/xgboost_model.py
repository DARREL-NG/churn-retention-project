"""
Modèle XGBoost (gradient boosting level-wise).

Ajouté post-soutenance v1 (levier d'amélioration #1) :
─────────────────────────────────────────────────────
- Contrepoint level-wise à LightGBM (leaf-wise) : les deux stratégies de
  croissance étant complémentaires, XGBoost peut capturer des interactions
  différentes et servir de vote de validation croisé au diagnostic.
- `scale_pos_weight=8.79` : ratio class_neg / class_pos calculé sur y_train
  (10.21 % de churn → (1 - 0.1021) / 0.1021 ≈ 8.79). Équivalent explicite
  de is_unbalance=True côté LightGBM.
- `eval_metric='aucpr'` : PR-AUC comme référence interne (cohérent avec
  scoring RandomizedSearchCV).
- `tree_method='hist'` : histogrammes rapides, comparable à LGBM.
"""

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE
from src.data.preprocessing import build_preprocessor


MODEL_NAME = "XGBoost"
SCALE_POS_WEIGHT = 8.79  # même équilibre que LightGBM (10.21 % churn)


def build_pipeline(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 5,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
) -> Pipeline:
    """Construit le Pipeline complet : preprocessor + XGBClassifier."""
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier",   XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            scale_pos_weight=SCALE_POS_WEIGHT,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=1,
            random_state=RANDOM_STATE,
            verbosity=0,
        )),
    ])


def get_param_distributions() -> dict:
    """Plages fixes demandées par la mission (rapide, discret)."""
    return {
        "classifier__n_estimators":     [100, 200, 300],
        "classifier__max_depth":        [3, 5, 7],
        "classifier__learning_rate":    [0.01, 0.05, 0.1],
        "classifier__subsample":        [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
        "classifier__reg_alpha":        [0, 0.1, 1.0],
        "classifier__reg_lambda":       [0, 0.1, 1.0],
    }


def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 15,
    cv_folds: int = 3,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    """
    Entraîne XGBoost avec RandomizedSearchCV.

    n_iter=15 et cv=3 pour respecter le time-box post-soutenance
    (spécifié dans le prompt de la mission).
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        estimator=build_pipeline(),
        param_distributions=get_param_distributions(),
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        refit=True,
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    fit_time = time.time() - t0

    print(f"\n[{MODEL_NAME}] Meilleurs params : {search.best_params_}")
    print(f"[{MODEL_NAME}] Best CV PR-AUC   : {search.best_score_:.4f}")
    print(f"[{MODEL_NAME}] Temps total      : {fit_time:.1f}s")

    return search.best_estimator_, {
        "best_params":   search.best_params_,
        "best_cv_score": round(search.best_score_, 4),
        "fit_time_s":    round(fit_time, 2),
    }


def save(pipeline: Pipeline, path: Path | None = None) -> Path:
    save_path = path or MODELS_DIR / f"{MODEL_NAME}.pkl"
    joblib.dump(pipeline, save_path)
    print(f"Modèle sauvegardé : {save_path}")
    return save_path


def load(path: Path | None = None) -> Pipeline:
    load_path = path or MODELS_DIR / f"{MODEL_NAME}.pkl"
    return joblib.load(load_path)
