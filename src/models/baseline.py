"""
Modèle baseline — Régression Logistique.

Rôle dans la comparaison multi-modèles :
─────────────────────────────────────────
La régression logistique sert de référence minimale (baseline).
Tout modèle plus complexe doit la surpasser de façon significative
pour justifier sa complexité (principe de parcimonie).

Choix de conception :
─────────────────────
- solver='lbfgs'     : converge bien sur des données normalisées, supporte L2.
- class_weight='balanced' : corrige automatiquement le déséquilibre 10/90
  en pondérant les erreurs sur la classe minoritaire (churn=1).
- max_iter=1000      : la normalisation StandardScaler accélère la convergence
  mais 1000 itérations garantit la stabilité.
- Pipeline intégré   : le preprocessor est fitté à l'intérieur du Pipeline,
  ce qui garantit l'absence de leakage à chaque fold de cross-validation.
"""

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from scipy.stats import loguniform

from src.config import CV_FOLDS, RANDOM_STATE
from src.data.preprocessing import build_preprocessor


MODEL_NAME = "LogisticRegression"


def build_pipeline(C: float = 1.0) -> Pipeline:
    """
    Construit le Pipeline complet : preprocessor + LogReg.

    Parameters
    ----------
    C : inverse de la force de régularisation (défaut=1.0)

    Returns
    -------
    Pipeline sklearn non fitté
    """
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier",   LogisticRegression(
            C=C,
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])


def get_param_distributions() -> dict:
    """
    Distributions pour RandomizedSearchCV.

    C ~ LogUniform(1e-3, 1e3) : exploration sur 6 ordres de grandeur.
    On ne tune pas le solver (lbfgs est stable sur données normalisées).
    """
    return {
        "classifier__C": loguniform(1e-3, 1e3),
    }


def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    """
    Entraîne la LogReg avec RandomizedSearchCV.

    La CV interne utilise le scoring 'average_precision' (PR-AUC) comme
    critère de sélection — plus adapté que accuracy sur données déséquilibrées.

    Parameters
    ----------
    X_train      : features brutes (non transformées)
    y_train      : labels
    n_iter       : nombre de combinaisons testées (défaut 30)
    cv_folds     : folds de CV interne (défaut 5)
    random_state : seed

    Returns
    -------
    (best_pipeline, search_info)
        best_pipeline : Pipeline fitté avec les meilleurs hyperparamètres
        search_info   : dict avec best_params, best_score et fit_time
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        estimator=build_pipeline(),
        param_distributions=get_param_distributions(),
        n_iter=n_iter,
        scoring="average_precision",   # PR-AUC comme critère de sélection
        cv=cv,
        refit=True,                    # refit sur tout X_train avec les meilleurs params
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    fit_time = time.time() - t0

    print(f"\n[{MODEL_NAME}] Meilleur C : {search.best_params_['classifier__C']:.5f}")
    print(f"[{MODEL_NAME}] Best CV PR-AUC : {search.best_score_:.4f}")
    print(f"[{MODEL_NAME}] Temps total   : {fit_time:.1f}s")

    search_info = {
        "best_params": search.best_params_,
        "best_cv_score": round(search.best_score_, 4),
        "fit_time_s": round(fit_time, 2),
    }

    return search.best_estimator_, search_info


def save(pipeline: Pipeline, path: Path | None = None) -> Path:
    """Sérialise le Pipeline avec joblib."""
    from src.config import MODELS_DIR
    save_path = path or MODELS_DIR / f"{MODEL_NAME}.pkl"
    joblib.dump(pipeline, save_path)
    print(f"Modèle sauvegardé : {save_path}")
    return save_path


def load(path: Path | None = None) -> Pipeline:
    """Charge un Pipeline sérialisé."""
    from src.config import MODELS_DIR
    load_path = path or MODELS_DIR / f"{MODEL_NAME}.pkl"
    return joblib.load(load_path)
