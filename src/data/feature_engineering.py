"""
Transformer sklearn pour le feature engineering métier.

Ajoute 7 features dérivées à partir des features brutes :
  4 ratios continus + 3 indicateurs binaires.
Fitté sur train uniquement (les seuils is_long_term et low_nps_high_support
sont calculés sur y_train pour éviter tout leakage).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Noms des nouvelles features (numériques → ajoutées au pipeline num)
DERIVED_NUMERIC = [
    "support_ratio",          # support_tickets / (tenure_months + 1)
    "payment_failure_rate",   # payment_failures / (tenure_months + 1)
    "engagement_score",       # monthly_logins * avg_session_time  (normalisé par scaler)
    "resolution_efficiency",  # avg_resolution_time / (support_tickets + 1)
]

DERIVED_BINARY = [
    "has_payment_issues",     # payment_failures > 0
    "is_long_term",           # tenure_months > médiane train
    "low_nps_high_support",   # nps_score < 7 AND support_tickets > médiane train
]

ALL_DERIVED = DERIVED_NUMERIC + DERIVED_BINARY


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Ajoute les features dérivées AVANT le ColumnTransformer.

    Les seuils (médiane tenure, médiane support_tickets) sont appris sur
    X_train via fit() — aucun leakage possible.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.tenure_median_   = float(X["tenure_months"].median())
        self.support_median_  = float(X["support_tickets"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # ── Ratios continus ────────────────────────────────────────────────────
        X["support_ratio"]        = X["support_tickets"]    / (X["tenure_months"] + 1)
        X["payment_failure_rate"] = X["payment_failures"]   / (X["tenure_months"] + 1)
        X["engagement_score"]     = X["monthly_logins"]     * X["avg_session_time"]
        X["resolution_efficiency"]= X["avg_resolution_time"]/ (X["support_tickets"] + 1)

        # ── Indicateurs binaires ───────────────────────────────────────────────
        X["has_payment_issues"]   = (X["payment_failures"] > 0).astype(float)
        X["is_long_term"]         = (X["tenure_months"] > self.tenure_median_).astype(float)
        X["low_nps_high_support"] = (
            (X["nps_score"] < 7) & (X["support_tickets"] > self.support_median_)
        ).astype(float)

        return X
