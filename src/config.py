"""
Constantes globales du projet — chemins, seed, colonnes.
Toute modification de feature set doit passer par ce fichier.
"""
from pathlib import Path

# ── Reproductibilité ──────────────────────────────────────────────────────────
RANDOM_STATE: int = 42

# ── Chemins ───────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parent.parent
DATA_RAW      = ROOT_DIR / "data" / "raw" / "customer_churn_business_dataset.csv"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
MODELS_DIR    = ROOT_DIR / "models"
FIGURES_DIR   = ROOT_DIR / "reports" / "figures"

for _dir in (DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ── Colonne cible ─────────────────────────────────────────────────────────────
TARGET: str = "churn"

# ── Colonne identifiant — exclue systématiquement (risque de data leakage) ────
ID_COL: str = "customer_id"

# ── Features numériques continues / ordinales ─────────────────────────────────
# csat_score  : Likert 1-5 encodé float → traité comme numérique (ordre naturel)
# monthly_fee : 6 paliers de prix → numérique (ordre croissant préservé)
NUMERIC_FEATURES: list[str] = [
    "age",
    "tenure_months",
    "monthly_logins",
    "weekly_active_days",
    "avg_session_time",
    "features_used",
    "usage_growth_rate",
    "last_login_days_ago",
    "monthly_fee",
    "total_revenue",
    "payment_failures",
    "support_tickets",
    "avg_resolution_time",
    "csat_score",
    "escalations",
    "email_open_rate",
    "marketing_click_rate",
    "nps_score",
    "referral_count",
]

# ── Features catégorielles ────────────────────────────────────────────────────
# Décision city (2026-04-28) : incluse malgré signal faible (~2 pts d'écart
# de taux de churn entre villes). Justification : on la conserve a priori et
# on tranchera après analyse SHAP/feature importance. Si elle se classe en bas
# de l'importance et n'apporte pas de lisibilité métier, elle sera retirée en
# itération 2. Exclusion par intuition serait moins rigoureuse.
#
# complaint_type : 20.45 % de NA — les NA signifient "aucune plainte"
# (missing not at random → informative). Le SimpleImputer remplacera les NA
# par la constante "no_complaint" AVANT le OneHotEncoder.
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "country",
    "city",           # voir justification ci-dessus
    "customer_segment",
    "signup_channel",
    "contract_type",
    "payment_method",
    "discount_applied",
    "price_increase_last_3m",
    "complaint_type",  # NA → "no_complaint" via SimpleImputer
    "survey_response",
]

# ── Split ─────────────────────────────────────────────────────────────────────
TEST_SIZE: float = 0.20
CV_FOLDS:  int   = 5
