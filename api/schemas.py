"""
Schémas Pydantic v2 pour l'API churn.

CustomerFeatures : toutes les features brutes (30 colonnes),
  valeurs par défaut = médianes/modes du dataset pour faciliter les tests.
PredictResponse  : probabilité, classe prédite, modèle utilisé, seuil appliqué.
ExplainResponse  : PredictResponse + top-N features SHAP.
"""

from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    # ── Numériques (19) ───────────────────────────────────────────────────────
    age:                  float = Field(46.0,  ge=18,    le=100)
    tenure_months:        float = Field(30.0,  ge=1,     le=60)
    monthly_logins:       float = Field(20.0,  ge=0)
    weekly_active_days:   float = Field(3.0,   ge=0,     le=7)
    avg_session_time:     float = Field(15.16, ge=0)
    features_used:        float = Field(5.0,   ge=1,     le=15)
    usage_growth_rate:    float = Field(0.02,  ge=-1.0,  le=1.0)
    last_login_days_ago:  float = Field(6.0,   ge=0)
    monthly_fee:          float = Field(30.0,  ge=10,    le=100)
    total_revenue:        float = Field(720.0, ge=0)
    payment_failures:     float = Field(0.0,   ge=0)
    support_tickets:      float = Field(1.0,   ge=0)
    avg_resolution_time:  float = Field(23.95, ge=0)
    csat_score:           float = Field(4.0,   ge=1.0,   le=5.0)
    escalations:          float = Field(0.0,   ge=0)
    email_open_rate:      float = Field(0.5,   ge=0.0,   le=1.0)
    marketing_click_rate: float = Field(0.25,  ge=0.0,   le=1.0)
    nps_score:            float = Field(19.0,  ge=-100,  le=100)
    referral_count:       float = Field(1.0,   ge=0)
    # ── Catégorielles (11) ────────────────────────────────────────────────────
    gender:                 str = "Male"
    country:                str = "Bangladesh"
    city:                   str = "London"
    customer_segment:       str = "Individual"
    signup_channel:         str = "Web"
    contract_type:          str = "Monthly"
    payment_method:         str = "Card"
    discount_applied:       str = "No"
    price_increase_last_3m: str = "No"
    complaint_type:         str = "no_complaint"
    survey_response:        str = "Satisfied"

    model_config = {"json_schema_extra": {"example": {
        "age": 35, "tenure_months": 14, "monthly_logins": 4,
        "weekly_active_days": 1, "avg_session_time": 8.0,
        "features_used": 2, "usage_growth_rate": -0.1,
        "last_login_days_ago": 45, "monthly_fee": 80.0,
        "total_revenue": 900.0, "payment_failures": 3,
        "support_tickets": 5, "avg_resolution_time": 48.0,
        "csat_score": 2.0, "escalations": 2,
        "email_open_rate": 0.1, "marketing_click_rate": 0.05,
        "nps_score": -30, "referral_count": 0,
        "gender": "Female", "country": "USA", "city": "New York",
        "customer_segment": "Individual", "signup_channel": "Web",
        "contract_type": "Monthly", "payment_method": "Bank Transfer",
        "discount_applied": "No", "price_increase_last_3m": "Yes",
        "complaint_type": "Billing", "survey_response": "Unsatisfied",
    }}}


class PredictResponse(BaseModel):
    customer_id:      str | None = None
    model_used:       str
    threshold:        float
    churn_proba:      float = Field(..., ge=0.0, le=1.0, description="Probabilité de churn")
    churn_prediction: int   = Field(..., description="Classe prédite (0 ou 1)")
    risk_level:       Literal["Low", "Medium", "High"]


class SHAPFeature(BaseModel):
    feature:       str
    shap_value:    float
    feature_value: float


class ExplainResponse(PredictResponse):
    expected_value: float
    top_features:   list[SHAPFeature]


class ComparisonResponse(BaseModel):
    """Réponse de /predict/comparison — deux modèles finaux en parallèle."""
    customer_id:     str | None = None
    lgbm:            PredictResponse
    random_forest:   PredictResponse
    recommendation:  str  # "LightGBM" ou "RandomForest" selon accord des modèles
