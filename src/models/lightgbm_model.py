"""
Modèle LightGBM (gradient boosting par feuilles).

Pourquoi LightGBM plutôt que XGBoost dans ce contexte :
─────────────────────────────────────────────────────────
- Croissance par feuilles (leaf-wise) vs niveau (level-wise) : LightGBM
  réduit davantage la perte à chaque itération → meilleure convergence
  sur des données avec signal faible (churn multifactoriel).
- 3-10× plus rapide à entraîner sur CPU, ce qui permet d'explorer
  un espace d'hyperparamètres plus large.
- `is_unbalance=True` : rééquilibrage automatique des classes sans
  nécessiter de calculer manuellement scale_pos_weight.
- `verbose=-1` : supprime les logs internes LightGBM.

Note architecture : `n_jobs=1` dans LGBMClassifier pour éviter
la contention CPU avec `n_jobs=-1` dans RandomizedSearchCV
(qui parallélise les folds, pas les fits individuels).
"""

import time
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, MODELS_DIR, RANDOM_STATE
from src.data.preprocessing import build_preprocessor


MODEL_NAME = "LightGBM"


def build_pipeline(
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = -1,
    num_leaves: int = 31,
    min_child_samples: int = 20,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.1,
    reg_lambda: float = 0.1,
) -> Pipeline:
    """
    Construit le Pipeline complet : preprocessor + LGBMClassifier.

    `is_unbalance=True` : LightGBM ajuste automatiquement les poids
    de classe inversement proportionnellement à leur fréquence.

    Returns
    -------
    Pipeline sklearn non fitté
    """
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier",   LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            is_unbalance=True,
            n_jobs=1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )),
    ])


def get_param_distributions() -> dict:
    """
    Distributions pour RandomizedSearchCV.

    - learning_rate × n_estimators : relation inverse (shrinkage)
    - num_leaves : paramètre clé pour LightGBM (contrôle la complexité)
    - reg_alpha / reg_lambda : L1/L2 — réduit sur-apprentissage sur features
      peu informatives (beaucoup de colonnes OHE)
    """
    return {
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


def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 20,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    """
    Entraîne LightGBM avec RandomizedSearchCV.

    n_jobs=-1 dans RSCV parallélise les folds CV (pas les fits individuels,
    qui utilisent n_jobs=1 dans LGBMClassifier pour éviter la contention).

    Returns
    -------
    (best_pipeline, search_info)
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

    print(f"\n[{MODEL_NAME}] Meilleurs params   : {search.best_params_}")
    print(f"[{MODEL_NAME}] Best CV PR-AUC     : {search.best_score_:.4f}")
    print(f"[{MODEL_NAME}] Temps total        : {fit_time:.1f}s")

    search_info = {
        "best_params":   search.best_params_,
        "best_cv_score": round(search.best_score_, 4),
        "fit_time_s":    round(fit_time, 2),
    }

    return search.best_estimator_, search_info


def save(pipeline: Pipeline, path: Path | None = None) -> Path:
    """Sérialise le Pipeline avec joblib."""
    save_path = path or MODELS_DIR / f"{MODEL_NAME}.pkl"
    joblib.dump(pipeline, save_path)
    print(f"Modèle sauvegardé : {save_path}")
    return save_path


def load(path: Path | None = None) -> Pipeline:
    """Charge un Pipeline sérialisé."""
    load_path = path or MODELS_DIR / f"{MODEL_NAME}.pkl"
    return joblib.load(load_path)
