"""
Modèle Random Forest.

Avantages vs baseline LogReg :
─────────────────────────────
- Capture les interactions non-linéaires entre features (frontière non-linéaire justifiée
  par l'EDA : max |r| = 0.158 avec churn → le signal est multifactoriel).
- Insensible à la normalisation (arbres de décision → StandardScaler neutre mais inoffensif).
- Feature importance Gini native → interprétabilité sans SHAP dès cette étape.

Choix class_weight='balanced_subsample' :
  Préférable à 'balanced' pour RF : la pondération est recalculée à chaque bootstrap sample
  (chaque arbre voit un ré-équilibrage local), ce qui réduit la variance et évite
  la sur-représentation du signal minority dans les zones de l'espace peu peuplées.
"""

import time
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, MODELS_DIR, RANDOM_STATE
from src.data.preprocessing import build_preprocessor


MODEL_NAME = "RandomForest"


def build_pipeline(
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: str | float = "sqrt",
    class_weight: str = "balanced_subsample",
) -> Pipeline:
    """
    Construit le Pipeline complet : preprocessor + RandomForest.

    Parameters
    ----------
    n_estimators      : nombre d'arbres (défaut 200)
    max_depth         : profondeur max (None = croissance libre)
    min_samples_split : min échantillons pour splitter un nœud
    min_samples_leaf  : min échantillons dans une feuille
    max_features      : features considérées à chaque split ('sqrt' = √p)
    class_weight      : pondération des classes (défaut 'balanced_subsample')

    Returns
    -------
    Pipeline sklearn non fitté
    """
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier",   RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])


def get_param_distributions() -> dict:
    """
    Distributions pour RandomizedSearchCV.

    Espace de recherche couvrant les hyperparamètres les plus influents :
    - n_estimators   : 100-600 (plus d'arbres = moins de variance, coût linéaire)
    - max_depth      : None (croissance libre) + paliers 5-30 (régularisation)
    - min_samples_* : régularisation fine (évite le sur-apprentissage sur feuilles)
    - max_features   : 'sqrt' (standard classification) + 'log2' + fractions
    - class_weight   : 'balanced' vs 'balanced_subsample' (testé empiriquement)
    """
    return {
        "classifier__n_estimators":      randint(100, 600),
        "classifier__max_depth":         [None, 5, 10, 15, 20, 30],
        "classifier__min_samples_split": randint(2, 20),
        "classifier__min_samples_leaf":  randint(1, 10),
        "classifier__max_features":      ["sqrt", "log2", 0.3, 0.5],
        "classifier__class_weight":      ["balanced", "balanced_subsample"],
    }


def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    """
    Entraîne le RF avec RandomizedSearchCV.

    Critère de sélection : 'average_precision' (PR-AUC) — cohérent avec
    le baseline et adapté au déséquilibre des classes.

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
        "best_params":    search.best_params_,
        "best_cv_score":  round(search.best_score_, 4),
        "fit_time_s":     round(fit_time, 2),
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
