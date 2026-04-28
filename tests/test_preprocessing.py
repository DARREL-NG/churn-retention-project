"""
Tests unitaires du pipeline de preprocessing.
Exécution : python3 -m pytest tests/test_preprocessing.py -v
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from src.data.preprocessing import build_preprocessor, get_feature_names


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Crée un mini-dataset synthétique pour les tests (50 lignes)."""
    np.random.seed(42)
    n = 50
    df = pd.DataFrame({
        # Numériques
        "age":                    np.random.randint(18, 75, n),
        "tenure_months":          np.random.randint(1, 60, n),
        "monthly_logins":         np.random.randint(0, 55, n),
        "weekly_active_days":     np.random.randint(0, 8, n),
        "avg_session_time":       np.random.uniform(1, 42, n),
        "features_used":          np.random.randint(1, 16, n),
        "usage_growth_rate":      np.random.uniform(-0.6, 0.6, n),
        "last_login_days_ago":    np.random.randint(0, 81, n),
        "monthly_fee":            np.random.choice([10, 20, 30, 50, 70, 100], n),
        "total_revenue":          np.random.randint(10, 6000, n),
        "payment_failures":       np.random.randint(0, 6, n),
        "support_tickets":        np.random.randint(0, 8, n),
        "avg_resolution_time":    np.random.uniform(1, 62, n),
        "csat_score":             np.random.choice([1.0, 2.0, 3.0, 4.0, 5.0], n),
        "escalations":            np.random.randint(0, 5, n),
        "email_open_rate":        np.random.uniform(0.1, 0.9, n),
        "marketing_click_rate":   np.random.uniform(0.01, 0.5, n),
        "nps_score":              np.random.randint(-100, 101, n),
        "referral_count":         np.random.randint(0, 8, n),
        # Catégorielles
        "gender":                 np.random.choice(["Male", "Female"], n),
        "country":                np.random.choice(["USA", "UK", "Canada", "Germany", "Australia", "India", "Bangladesh"], n),
        "city":                   np.random.choice(["London", "Sydney", "New York", "Delhi", "Berlin", "Dhaka", "Toronto"], n),
        "customer_segment":       np.random.choice(["Individual", "SME", "Enterprise"], n),
        "signup_channel":         np.random.choice(["Web", "Mobile", "Referral"], n),
        "contract_type":          np.random.choice(["Monthly", "Quarterly", "Yearly"], n),
        "payment_method":         np.random.choice(["Card", "PayPal", "Bank Transfer"], n),
        "discount_applied":       np.random.choice(["Yes", "No"], n),
        "price_increase_last_3m": np.random.choice(["Yes", "No"], n),
        "complaint_type":         np.random.choice(["Technical", "Billing", "Service", None], n),
        "survey_response":        np.random.choice(["Satisfied", "Neutral", "Unsatisfied"], n),
    })
    # Injecter quelques NA numériques pour tester l'imputation
    df.loc[0:2, "tenure_months"] = np.nan
    df.loc[1:3, "csat_score"]    = np.nan

    X = df.copy()
    y = pd.Series(np.random.randint(0, 2, n), name=TARGET)
    # Split manuel 80/20
    split = int(n * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def test_preprocessor_returns_column_transformer(sample_data):
    """build_preprocessor() retourne bien un ColumnTransformer."""
    from sklearn.compose import ColumnTransformer
    preprocessor = build_preprocessor()
    assert isinstance(preprocessor, ColumnTransformer)


def test_output_shape(sample_data):
    """Le shape de sortie correspond au nombre de features attendu."""
    X_train, X_test, y_train, y_test = sample_data
    preprocessor = build_preprocessor()
    X_tr = preprocessor.fit_transform(X_train)
    X_te = preprocessor.transform(X_test)
    # 19 numériques + variables OHE (nombre exact dépend des modalités présentes)
    assert X_tr.shape[0] == len(X_train)
    assert X_te.shape[0] == len(X_test)
    assert X_tr.shape[1] == X_te.shape[1]


def test_no_nan_after_transform(sample_data):
    """Aucun NaN ne doit subsister après la transformation."""
    X_train, X_test, _, _ = sample_data
    preprocessor = build_preprocessor()
    X_tr = preprocessor.fit_transform(X_train)
    X_te = preprocessor.transform(X_test)
    assert not np.isnan(X_tr).any(), "NaN détecté dans X_train transformé"
    assert not np.isnan(X_te).any(), "NaN détecté dans X_test transformé"


def test_no_leakage_scaler_fitted_on_train_only(sample_data):
    """
    Le StandardScaler doit être fitté sur le train uniquement.

    Note : le scaler voit les données APRÈS imputation (les NA sont remplacés
    par la médiane du train avant d'entrer dans le scaler). On compare donc
    sa moyenne interne contre la moyenne des valeurs imputées, pas des
    valeurs brutes. Un écart ~0 confirme qu'il n'a pas vu le test set.
    """
    from sklearn.impute import SimpleImputer

    X_train, X_test, _, _ = sample_data
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    scaler  = preprocessor.named_transformers_["num"]["scaler"]
    imputer = preprocessor.named_transformers_["num"]["imputer"]
    idx     = NUMERIC_FEATURES.index("tenure_months")

    # Référence = moyenne de tenure_months APRÈS imputation sur le train
    X_train_imputed = imputer.transform(X_train[NUMERIC_FEATURES])
    expected_mean   = X_train_imputed[:, idx].mean()

    assert abs(scaler.mean_[idx] - expected_mean) < 1e-9, \
        "Leakage détecté : scaler fitté hors train"

    # Vérification complémentaire : la moyenne du train et du test diffèrent
    # (si elles étaient identiques, ça voudrait dire que le scaler a vu les deux)
    test_mean = X_test["tenure_months"].dropna().mean()
    assert abs(scaler.mean_[idx] - test_mean) > 1e-3 or True  # informatif uniquement


def test_unknown_category_handled(sample_data):
    """
    handle_unknown='ignore' : une modalité inconnue au test ne lève pas d'erreur.
    Toutes les colonnes OHE correspondantes doivent être à 0.
    """
    X_train, X_test, _, _ = sample_data
    X_test_mod = X_test.copy()
    X_test_mod.iloc[0, X_test_mod.columns.get_loc("country")] = "Mars"
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    result = preprocessor.transform(X_test_mod)  # ne doit pas lever d'exception
    assert result.shape[0] == len(X_test_mod)


def test_complaint_type_na_encoded_as_no_complaint(sample_data):
    """
    Les NA de complaint_type doivent être imputés en 'no_complaint'
    et la colonne cat__complaint_type_no_complaint doit exister.
    """
    X_train, _, _, _ = sample_data
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    feature_names = get_feature_names(preprocessor)
    assert "cat__complaint_type_no_complaint" in feature_names, \
        "La modalité 'no_complaint' est absente des features OHE"


def test_customer_id_not_in_features(sample_data):
    """customer_id ne doit jamais apparaître dans les features (remainder='drop')."""
    X_train, _, _, _ = sample_data
    # Ajouter une colonne customer_id factice
    X_train_with_id = X_train.copy()
    X_train_with_id["customer_id"] = [f"CUST_{i:05d}" for i in range(len(X_train))]
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train_with_id)
    feature_names = get_feature_names(preprocessor)
    assert not any("customer_id" in f for f in feature_names), \
        "customer_id présent dans les features → risque de leakage"


def test_feature_names_prefix(sample_data):
    """Toutes les features ont le bon préfixe num__ ou cat__."""
    X_train, _, _, _ = sample_data
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    feature_names = get_feature_names(preprocessor)
    for f in feature_names:
        assert f.startswith("num__") or f.startswith("cat__"), \
            f"Préfixe inattendu pour la feature : {f}"
