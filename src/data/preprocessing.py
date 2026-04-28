"""
Pipeline de prétraitement sklearn — ColumnTransformer.

Décisions de conception (traçables pour le rapport RNCP) :
─────────────────────────────────────────────────────────
1. CITY incluse (7 modalités, signal ~2 pts de taux de churn) :
   conservée a priori, retrait possible en itération 2 selon SHAP.

2. COMPLAINT_TYPE : 20.45 % de NA signifient "aucune plainte"
   (MNAR — Missing Not At Random). Stratégie : imputer par la
   constante "no_complaint" plutôt que par la mode, pour préserver
   cette information métier.

3. Imputation NUMÉRIQUE par la médiane (robuste aux outliers),
   pas la moyenne.

4. StandardScaler sur les numériques (centrage-réduction).
   Indispensable pour LogReg et MLP ; neutre pour les arbres.

5. OneHotEncoder avec handle_unknown='ignore' : si un nouveau client
   arrive avec une modalité inconnue en production (API), les colonnes
   OHE correspondantes seront mises à 0 sans lever d'exception.

6. drop=None (pas de drop='first') : les arbres n'ont pas besoin
   d'éviter la colinéarité, et la LogReg est régularisée (L2).

7. Le pipeline est fitté UNIQUEMENT sur X_train pour éviter tout
   data leakage. Le transform() sur X_test utilise les paramètres
   appris sur le train.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """
    Construit et retourne le ColumnTransformer (non fitté).

    Structure :
        numeric_pipeline  → SimpleImputer(median) + StandardScaler
        categorical_pipeline → SimpleImputer(constant) + OneHotEncoder

    Returns
    -------
    ColumnTransformer
        Preprocesseur prêt à être inséré dans un Pipeline sklearn.
    """
    # Pipeline numérique : imputation médiane → normalisation
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    # Pipeline catégoriel : imputation par constante → encodage OHE
    # fill_value="no_complaint" couvre aussi les autres colonnes sans NA
    # (SimpleImputer n'impute que s'il y a effectivement des NA).
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="no_complaint")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",  # production-safe
            drop=None,                # pas de drop='first' (voir docstring)
            sparse_output=False,      # retourne un array dense
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline,  NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",       # customer_id et churn sont ignorés
        verbose_feature_names_out=True,  # préfixe "num__" / "cat__"
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """
    Retourne la liste ordonnée des noms de features après transformation.
    À appeler APRÈS fit() ou fit_transform().

    Parameters
    ----------
    preprocessor : ColumnTransformer fitté

    Returns
    -------
    list[str]
        Noms complets avec préfixe ("num__age", "cat__gender_Male", …).
    """
    return list(preprocessor.get_feature_names_out())


def load_and_split(
    csv_path: str | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Charge le CSV et effectue le split stratifié train/test.

    Le split est STRATIFIÉ sur `churn` pour préserver le ratio 10 %
    dans les deux sous-ensembles, obligatoire avec des classes déséquilibrées.

    Parameters
    ----------
    csv_path     : chemin vers le CSV (défaut : DATA_RAW de config.py)
    test_size    : proportion du test set (défaut 0.20)
    random_state : graine aléatoire (défaut 42)

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    from src.config import DATA_RAW, ID_COL, TARGET

    path = csv_path or str(DATA_RAW)
    df   = pd.read_csv(path)

    X = df.drop(columns=[TARGET, ID_COL])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    print(f"Train : {X_train.shape[0]:,} lignes  |  "
          f"churn train : {y_train.mean()*100:.2f}%")
    print(f"Test  : {X_test.shape[0]:,} lignes  |  "
          f"churn test  : {y_test.mean()*100:.2f}%")

    return X_train, X_test, y_train, y_test
