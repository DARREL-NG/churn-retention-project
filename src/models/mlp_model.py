"""
Modèle MLP (Multilayer Perceptron) via SciKeras.

Pourquoi SciKeras :
───────────────────
SciKeras enveloppe Keras dans un estimateur sklearn, ce qui permet d'insérer
le MLP directement dans un Pipeline sklearn — garantie de zéro data leakage
et API identique aux autres modèles (train_and_evaluate, RSCV, etc.).

Architecture :
──────────────
Dense(hidden_units) → BatchNorm → Dropout
Dense(hidden_units//2) → Dropout
Dense(1, sigmoid)

Choix de conception :
─────────────────────
- BatchNormalization : accélère la convergence et réduit la sensibilité
  au learning rate (critique sur données tabulaires hétérogènes).
- class_weight='balanced' : géré nativement par SciKeras → Keras reçoit
  le dict {0: w0, 1: w1} calculé automatiquement sur y_train.
- n_jobs=1 dans RSCV : TF utilise ses propres threads (évite contention).

Reproductibilité :
──────────────────
Les seeds TF/numpy/python sont fixés dans set_seeds(). À appeler avant
tout fit. Le random_state de KerasClassifier fixe le seed TF interne.
"""

import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from scikeras.wrappers import KerasClassifier
from scipy.stats import loguniform
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, MODELS_DIR, RANDOM_STATE
from src.data.preprocessing import build_preprocessor


MODEL_NAME = "MLP"


def set_seeds(seed: int = RANDOM_STATE) -> None:
    """Fixe tous les seeds pour la reproductibilité TF/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_keras_model(
    meta: dict,
    hidden_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Construit le modèle Keras. Appelé par SciKeras à chaque fit.

    Le paramètre `meta` est injecté automatiquement par SciKeras et contient
    notamment `n_features_in_` (nombre de colonnes après preprocessing).

    Parameters
    ----------
    meta          : dict SciKeras (contient n_features_in_, n_classes_, etc.)
    hidden_units  : neurones de la 1re couche cachée (2e = hidden_units // 2)
    dropout_rate  : taux de dropout sur les deux couches cachées
    learning_rate : learning rate Adam

    Returns
    -------
    tf.keras.Model compilé
    """
    n_features = meta["n_features_in_"]

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(
            hidden_units, activation="relu",
            input_shape=(n_features,),
            kernel_initializer="he_normal",
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(
            hidden_units // 2, activation="relu",
            kernel_initializer="he_normal",
        ),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_pipeline(
    hidden_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    epochs: int = 50,
    batch_size: int = 256,
) -> Pipeline:
    """
    Construit le Pipeline complet : preprocessor + KerasClassifier (SciKeras).

    Returns
    -------
    Pipeline sklearn non fitté
    """
    set_seeds()
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier",   KerasClassifier(
            model=build_keras_model,
            model__hidden_units=hidden_units,
            model__dropout_rate=dropout_rate,
            model__learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            class_weight="balanced",
            verbose=0,
            random_state=RANDOM_STATE,
        )),
    ])


def _safe_pr_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """PR-AUC qui retourne 0.0 si le modèle prédit des constantes (NaN sinon)."""
    score = average_precision_score(y_true, y_proba)
    return 0.0 if np.isnan(score) else float(score)


SAFE_PR_AUC_SCORER = make_scorer(
    _safe_pr_auc,
    response_method="predict_proba",
    pos_label=1,
)


def get_param_distributions() -> dict:
    """
    Distributions pour RandomizedSearchCV.

    L'espace est réduit par rapport aux autres modèles car chaque fit
    est plus coûteux (N_epochs × N_batchs × forward+backward pass).
    batch_size limité à [64, 128, 256] : 512 produit trop peu de steps
    par epoch sur de petits folds CV et fait s'effondrer le modèle.
    """
    return {
        "classifier__model__hidden_units":  [32, 64, 128],
        "classifier__model__dropout_rate":  [0.2, 0.3, 0.5],
        "classifier__model__learning_rate": loguniform(1e-4, 1e-2),
        "classifier__epochs":               [30, 50],
        "classifier__batch_size":           [64, 128, 256],
    }


def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 5,
    cv_folds: int = 3,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    """
    Entraîne le MLP avec RandomizedSearchCV.

    n_iter et cv_folds sont réduits par défaut (n=5, cv=3) car chaque fit
    est coûteux (50 epochs × gradient descent). Pour la production,
    utiliser n_iter=15, cv_folds=5.

    Returns
    -------
    (best_pipeline, search_info)
    """
    set_seeds(random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        estimator=build_pipeline(),
        param_distributions=get_param_distributions(),
        n_iter=n_iter,
        scoring=SAFE_PR_AUC_SCORER,  # évite nan quand le modèle s'effondre sur un fold
        cv=cv,
        refit=True,
        n_jobs=1,           # TF gère sa propre parallélisation
        random_state=random_state,
        verbose=1,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    fit_time = time.time() - t0

    best_cv_score = float(search.best_score_)
    if np.isnan(best_cv_score):
        best_cv_score = 0.0

    print(f"\n[{MODEL_NAME}] Meilleurs params : {search.best_params_}")
    print(f"[{MODEL_NAME}] Best CV PR-AUC   : {best_cv_score:.4f}")
    print(f"[{MODEL_NAME}] Temps total      : {fit_time:.1f}s")

    search_info = {
        "best_params":   search.best_params_,
        "best_cv_score": round(best_cv_score, 4),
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
