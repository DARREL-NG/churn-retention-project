"""
Churn Intelligence — Dashboard Premium v2
EFREI M1 — RNCP40875 Bloc 2
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json

from src.config import DATA_RAW, MODELS_DIR, RANDOM_STATE
from src.evaluation.metrics import compute_metrics
from src.interpretability.shap_analysis import explain_single, get_shap_values, get_top_features

_thresh_file = MODELS_DIR / "thresholds.json"
OPTIMAL_THRESHOLDS: dict[str, float] = (
    json.loads(_thresh_file.read_text()) if _thresh_file.exists()
    else {"LogisticRegression": 0.62, "RandomForest": 0.43, "LightGBM": 0.47, "MLP": 0.50}
)
_THRESH_KEY = {
    "LightGBM":          "LightGBM",
    "Random Forest":     "RandomForest",
    "LogReg (baseline)": "LogisticRegression",
    "MLP":               "MLP",
}

# Métriques chargées dynamiquement depuis models/metrics.json
# Utilisées pour générer les labels MODEL_INFO et STRATEGIES sans drift.
_metrics_file = MODELS_DIR / "metrics.json"
MODEL_METRICS: dict[str, dict] = (
    json.loads(_metrics_file.read_text()) if _metrics_file.exists() else {}
)
_LGBM_M = MODEL_METRICS.get("LightGBM", {})
_RF_M   = MODEL_METRICS.get("RandomForest", {})

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence · AI Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── PREMIUM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ══════════════════════════════════════════════════════════
   FONTS
══════════════════════════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ══════════════════════════════════════════════════════════
   RESET & BASE
══════════════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
}

/* ── App background ── */
.stApp {
    background: #FAFBFC;
    color: #0F172A;
}

/* Hide Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.stDeployButton { display: none; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #FAFBFC; }
::-webkit-scrollbar-thumb { background: #E5E7EB; border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: #6366F144; }

/* ══════════════════════════════════════════════════════════
   SIDEBAR — PREMIUM NAVIGATION
══════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #F0F2F5 !important;
    padding: 0 !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 0 !important;
}
[data-testid="stSidebar"] * {
    color: #64748B !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #0F172A !important;
}

/* ── Sidebar radio as nav pills ── */
[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 2px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    display: flex !important;
    align-items: center !important;
    padding: 10px 16px !important;
    border-radius: 8px !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    color: #64748B !important;
    border: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #FFFFFF !important;
    color: #0F172A !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] + label,
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(135deg, #6366F111, #6366F122) !important;
    color: #6366F1 !important;
    border-left: 2px solid #6366F1 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [data-baseweb="radio"] {
    display: none !important;
}

/* ── Sidebar slider ── */
[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {
    background: #6366F1 !important;
    border: 2px solid #6366F1 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stSliderTrackFill"] {
    background: #6366F1 !important;
}

/* ══════════════════════════════════════════════════════════
   MAIN CONTENT PADDING
══════════════════════════════════════════════════════════ */
.main .block-container {
    padding: 0 2rem 2rem 2rem !important;
    max-width: 100% !important;
}

/* ══════════════════════════════════════════════════════════
   KPI CARDS — PREMIUM
══════════════════════════════════════════════════════════ */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 24px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    transition: transform 0.2s cubic-bezier(.16,1,.3,1),
                box-shadow 0.2s cubic-bezier(.16,1,.3,1),
                border-color 0.2s ease;
    cursor: default;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--accent, #6366F1);
    opacity: 0;
    transition: opacity 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 28px rgba(15,23,42,0.08), 0 0 0 1px #E5E7EB;
    border-color: #6366F1;
}
.kpi-card:hover::before { opacity: 1; }
.kpi-icon {
    font-size: 1.3rem;
    margin-bottom: 10px;
    display: block;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #64748B;
    margin-bottom: 10px;
}
.kpi-value {
    font-size: 2.35rem;
    font-weight: 700;
    line-height: 1;
    letter-spacing: -0.03em;
    margin-bottom: 8px;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
}
.kpi-value.is-danger  { color: #EF4444; }
.kpi-value.is-success { color: #10B981; }
.kpi-value.is-warning { color: #F59E0B; }
.kpi-value.is-accent  { color: #6366F1; }
.kpi-sub {
    font-size: 0.75rem;
    font-weight: 400;
    color: #64748B;
    display: flex;
    align-items: center;
    gap: 4px;
}
.kpi-trend-up   { color: #10B981; }
.kpi-trend-down { color: #EF4444; }
.kpi-trend-flat { color: #F59E0B; }

/* ══════════════════════════════════════════════════════════
   RISK BADGES
══════════════════════════════════════════════════════════ */
.risk-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.risk-low    { background: #ECFDF5; color: #10B981; border: 1px solid #D1FAE5; }
.risk-medium { background: #FFFBEB; color: #F59E0B; border: 1px solid #FFEDD5; }
.risk-high   { background: #FEF2F2; color: #EF4444; border: 1px solid #FEE2E2; }

/* ══════════════════════════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════════════════════════ */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 16px 0;
    padding-bottom: 12px;
    border-bottom: 1px solid #F0F2F5;
}
.section-header-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #6366F1;
    box-shadow: 0 0 8px #6366F188;
    flex-shrink: 0;
}
.section-header-text {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #64748B;
}

/* ══════════════════════════════════════════════════════════
   TABS — PREMIUM PILL STYLE
══════════════════════════════════════════════════════════ */
[data-testid="stTabs"] {
    background: transparent !important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 2px !important;
    margin-bottom: 24px !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    color: #64748B !important;
    border: none !important;
    transition: all 0.15s ease !important;
}
[data-testid="stTabs"] [data-baseweb="tab"]:hover {
    background: #F0F2F5 !important;
    color: #64748B !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, #6366F118, #6366F128) !important;
    color: #6366F1 !important;
    font-weight: 600 !important;
    box-shadow: inset 0 0 0 1px #6366F144 !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none !important;
}
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
}

/* ══════════════════════════════════════════════════════════
   INPUTS & FORMS
══════════════════════════════════════════════════════════ */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #6366F1 !important;
    border: 2px solid #FAFBFC !important;
    box-shadow: 0 0 0 3px #6366F144 !important;
    width: 18px !important; height: 18px !important;
}
[data-testid="stSlider"] [data-testid="stSliderTrackFill"] {
    background: linear-gradient(90deg, #6366F188, #6366F1) !important;
}
[data-testid="stSlider"] [data-testid="stSliderTrack"] {
    background: #E5E7EB !important;
}

.stSelectbox [data-baseweb="select"] {
    background: #FFFFFF !important;
    border-color: #E5E7EB !important;
    border-radius: 8px !important;
}
.stSelectbox [data-baseweb="select"]:hover {
    border-color: #6366F144 !important;
}
.stSelectbox [data-baseweb="select"] * {
    background: #FFFFFF !important;
    color: #0F172A !important;
}

[data-testid="stForm"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 16px !important;
    padding: 24px !important;
}

/* ── Submit button ── */
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #6366F1, #4F46E5) !important;
    color: #FAFBFC !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 32px !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px #6366F144 !important;
}
[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 30px #6366F166 !important;
}

/* ══════════════════════════════════════════════════════════
   INFO / WARNING / SUCCESS BOXES
══════════════════════════════════════════════════════════ */
[data-testid="stInfo"] {
    background: #EEF2FF !important;
    border-left: 3px solid #6366F1 !important;
    border-radius: 0 10px 10px 0 !important;
    color: #64748B !important;
}
[data-testid="stSuccess"] {
    background: #ECFDF5 !important;
    border-left: 3px solid #10B981 !important;
    border-radius: 0 10px 10px 0 !important;
}
[data-testid="stWarning"] {
    background: #FFFBEB !important;
    border-left: 3px solid #F59E0B !important;
    border-radius: 0 10px 10px 0 !important;
}

/* ══════════════════════════════════════════════════════════
   DATAFRAME / TABLE
══════════════════════════════════════════════════════════ */
[data-testid="stDataFrame"] {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid #E5E7EB !important;
}
[data-testid="stDataFrame"] iframe {
    border-radius: 12px !important;
}

/* ══════════════════════════════════════════════════════════
   EXPANDER
══════════════════════════════════════════════════════════ */
[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary {
    color: #64748B !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
}

/* ══════════════════════════════════════════════════════════
   METRIC WIDGET OVERRIDE
══════════════════════════════════════════════════════════ */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="stMetricValue"] {
    color: #0F172A !important;
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
}
[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}

/* ══════════════════════════════════════════════════════════
   CUSTOM COMPONENTS
══════════════════════════════════════════════════════════ */

/* ── Hero strip ── */
.hero {
    background: linear-gradient(135deg,
        #F4F6F8 0%, #F4F6F8 30%, #FFFFFF 60%, #FAFBFC 100%);
    border-bottom: 1px solid #F0F2F5;
    padding: 28px 2rem 24px;
    margin: 0 -2rem 28px;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, #6366F10A 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #6366F1;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.hero-eyebrow::before {
    content: '';
    display: inline-block;
    width: 16px; height: 1px;
    background: #6366F1;
}
.hero-title {
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    color: #0F172A;
    line-height: 1.1;
    margin: 0 0 8px;
}
.hero-title span { color: #6366F1; }
.hero-sub {
    font-size: 0.85rem;
    color: #64748B;
    font-weight: 400;
    line-height: 1.5;
}
.hero-badges {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 16px;
    flex-wrap: wrap;
}
.hero-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid;
    letter-spacing: 0.04em;
}

/* ── Model selector card ── */
.model-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 14px 16px;
    cursor: pointer;
    transition: all 0.15s ease;
    position: relative;
}
.model-card.active {
    border-color: #6366F1;
    background: #EEF2FF;
    box-shadow: 0 0 0 1px #6366F122, 0 4px 20px #0F172A1A;
}
.model-card.active::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: #6366F1;
    border-radius: 12px 12px 0 0;
}
.model-card-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 2px;
}
.model-card-sub {
    font-size: 0.72rem;
    color: #64748B;
    line-height: 1.4;
}
.model-card-metric {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #6366F1;
    font-weight: 500;
    margin-top: 8px;
}

/* ── Stat pill ── */
.stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #F0F2F5;
    border: 1px solid #E5E7EB;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.75rem;
    font-weight: 500;
    color: #64748B;
    font-variant-numeric: tabular-nums;
}
.stat-pill strong { color: #0F172A; }

/* ── Prediction result card ── */
.pred-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
}
.pred-proba {
    font-size: 3.5rem;
    font-weight: 900;
    letter-spacing: -0.05em;
    line-height: 1;
    font-variant-numeric: tabular-nums;
}
.pred-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #64748B;
    margin-top: 4px;
}

/* ── Comparison card ── */
.compare-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 20px;
    height: 100%;
}
.compare-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 1px solid #F0F2F5;
}
.compare-card-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: #0F172A;
}
.compare-metric-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #FFFFFF;
    font-size: 0.78rem;
}
.compare-metric-row:last-child { border-bottom: none; }
.compare-metric-label { color: #64748B; }
.compare-metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: #0F172A;
}

/* ── Sidebar nav label ── */
.nav-section {
    font-size: 0.62rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #94A3B8 !important;
    padding: 16px 16px 6px;
}

/* ── Progress bar ── */
.prog-bar-track {
    background: #F0F2F5;
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
    margin-top: 4px;
}
.prog-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s cubic-bezier(.16,1,.3,1);
}

/* ── Divider ── */
hr { border: none; border-top: 1px solid #F0F2F5 !important; margin: 24px 0 !important; }

/* ── Caption ── */
.stCaption { color: #94A3B8 !important; font-size: 0.73rem !important; }

/* ── Plotly dark override ── */
.js-plotly-plot .plotly { border-radius: 12px; }

/* ── Number animation ── */
@keyframes countUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.kpi-value { animation: countUp 0.4s cubic-bezier(.16,1,.3,1) both; }

/* ── Glow pulse on active model badge ── */
@keyframes glow {
    0%, 100% { box-shadow: 0 0 8px #6366F144; }
    50%       { box-shadow: 0 0 20px #6366F188; }
}
.glow-pulse { animation: glow 2.5s ease-in-out infinite; }
</style>
""", unsafe_allow_html=True)

# ── Plotly template ────────────────────────────────────────────────────────────
PLOTLY = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter", color="#334155", size=12),
    margin=dict(l=12, r=12, t=36, b=12),
)
GRID_COLOR = "#E5E7EB"
ACCENT     = "#6366F1"
SUCCESS    = "#10B981"
WARNING    = "#F59E0B"
DANGER     = "#EF4444"

def hex_alpha(hex6: str, alpha_hex: str) -> str:
    """Convert '#RRGGBB' + '2-digit hex alpha' to 'rgba(r,g,b,a)' for Plotly."""
    r = int(hex6[1:3], 16)
    g = int(hex6[3:5], 16)
    b = int(hex6[5:7], 16)
    a = round(int(alpha_hex, 16) / 255, 3)
    return f"rgba({r},{g},{b},{a})"

MODEL_COLORS = {
    "XGBoost":           ACCENT,                # nouveau champion Precision/PR-AUC
    "Random Forest":     SUCCESS,
    "LightGBM":          "#06B6D4",
    "LogReg (baseline)": "#8B5CF6",
    "MLP":               "#EC4899",
    "RF Calibrated":     "#10B981",             # variante verte
    "LightGBM Cal.":     "#0EA5E9",             # variante bleue
    "XGBoost Cal.":      "#38BDF8",             # variante cyan clair
}

# 8 modèles = 4 originaux + XGBoost + 3 calibrés
ALL_MODELS = [
    "XGBoost", "Random Forest", "LightGBM", "LogReg (baseline)", "MLP",
    "RF Calibrated", "LightGBM Cal.", "XGBoost Cal.",
]

# Clé pour OPTIMAL_THRESHOLDS / metrics.json (JSON sans espace)
MODEL_THRESH_KEY = {
    "XGBoost":           "XGBoost",
    "LightGBM":          "LightGBM",
    "Random Forest":     "RandomForest",
    "LogReg (baseline)": "LogisticRegression",
    "MLP":               "MLP",
    "RF Calibrated":     "RandomForest_Calibrated",
    "LightGBM Cal.":     "LightGBM_Calibrated",
    "XGBoost Cal.":      "XGBoost_Calibrated",
}

# Champions du portefeuille (calculés à partir de metrics.json)
_XGB_M  = MODEL_METRICS.get("XGBoost", {})
_RFC_M  = MODEL_METRICS.get("RandomForest_Calibrated", {})

MODEL_INFO = {
    "XGBoost": {
        "tag":  "🏆 Champion Precision · Level-wise Boosting",
        "desc": f"Nouveau champion (v2). Precision {_XGB_M.get('precision', 0):.3f}, ROC-AUC {_XGB_M.get('roc_auc', 0):.3f}. Idéal campagnes premium ciblées à forte valeur unitaire.",
        "icon": "🏆",
    },
    "LightGBM": {
        "tag":  "🏆 Champion Recall · Gradient Boosting",
        "desc": f"Meilleur recall ({_LGBM_M.get('recall', 0)*100:.0f}%). Mass-market retention — chaque alerte compte, faible tolérance aux faux négatifs.",
        "icon": "⚡",
    },
    "Random Forest": {
        "tag":  "Ensemble + Feature Engineering",
        "desc": f"F1 {_RF_M.get('f1', 0):.3f} avec 7 features dérivées. Programme rétention large — capture {_RF_M.get('recall', 0)*100:.0f}% des churners.",
        "icon": "🎯",
    },
    "LogReg (baseline)": {
        "tag":  "Régression Logistique",
        "desc": "Baseline linéaire interprétable. class_weight=balanced. Référence de comparaison.",
        "icon": "📐",
    },
    "MLP": {
        "tag":  "Deep Learning (Keras)",
        "desc": "Réseau de neurones via SciKeras. Sous-performe sur données tabulaires < 100K.",
        "icon": "🧠",
    },
    "RF Calibrated": {
        "tag":  "🏆 Champion F1 · Platt Sigmoid",
        "desc": f"RandomForest calibré Platt (sigmoid, cv=3). F1 {_RFC_M.get('f1', 0):.3f}. Probabilités fiables pour reporting métier.",
        "icon": "🎖️",
    },
    "LightGBM Cal.": {
        "tag":  "LightGBM · Platt Sigmoid",
        "desc": "Calibration Platt sur LightGBM. Améliore la fiabilité des probas au prix du recall brut.",
        "icon": "🎖️",
    },
    "XGBoost Cal.": {
        "tag":  "XGBoost · Platt Sigmoid",
        "desc": "Calibration Platt sur XGBoost. Dégradation légère — XGBoost sort déjà des probabilités bien calibrées nativement.",
        "icon": "🎖️",
    },
}

# ── Strategy config ────────────────────────────────────────────────────────────
STRATEGIES = {
    "🏆  XGBoost — Precision Champion": {
        "model_key": "XGBoost",
        "headline":  "Premium precision",
        "desc":      "Nouveau champion v2. Campagnes CRM premium — meilleure précision + PR-AUC.",
        "metrics":   f"PR-AUC {_XGB_M.get('pr_auc', 0):.3f} · Precision {_XGB_M.get('precision', 0):.3f} · ROC-AUC {_XGB_M.get('roc_auc', 0):.3f}",
        "badge_color": ACCENT,
    },
    "🎖️  RF Calibrated — F1 Champion": {
        "model_key": "RF Calibrated",
        "headline":  "F1 balanced with reliable probabilities",
        "desc":      "Random Forest calibré Platt. Champion F1 v2. Probabilités fiables pour reporting métier.",
        "metrics":   f"PR-AUC {_RFC_M.get('pr_auc', 0):.3f} · F1 {_RFC_M.get('f1', 0):.3f} · Recall {_RFC_M.get('recall', 0):.3f}",
        "badge_color": SUCCESS,
    },
    "⚡  LightGBM — Recall Champion": {
        "model_key": "LightGBM",
        "headline":  "Maximum churn detection",
        "desc":      f"Catches {_LGBM_M.get('recall', 0)*100:.0f}% of churners. Best for broad retention programs.",
        "metrics":   f"PR-AUC {_LGBM_M.get('pr_auc', 0):.3f} · F1 {_LGBM_M.get('f1', 0):.3f} · Recall {_LGBM_M.get('recall', 0):.3f}",
        "badge_color": WARNING,
    },
}

FEATURE_RANGES = {
    "age":                  (18,    74,    46),
    "tenure_months":        (1,     59,    30),
    "monthly_logins":       (0,     54,    20),
    "weekly_active_days":   (0,     7,     3),
    "avg_session_time":     (1.0,   42.0,  15.0),
    "features_used":        (1,     15,    5),
    "usage_growth_rate":    (-0.6,  0.5,   0.0),
    "last_login_days_ago":  (0,     80,    6),
    "monthly_fee":          (10,    100,   30),
    "total_revenue":        (10,    5900,  720),
    "payment_failures":     (0,     5,     0),
    "support_tickets":      (0,     7,     1),
    "avg_resolution_time":  (1.0,   62.0,  24.0),
    "csat_score":           (1.0,   5.0,   4.0),
    "escalations":          (0,     4,     0),
    "email_open_rate":      (0.1,   0.9,   0.5),
    "marketing_click_rate": (0.0,   0.5,   0.2),
    "nps_score":            (-100,  100,   19),
    "referral_count":       (0,     7,     1),
}
CAT_OPTS = {
    "gender":               ["Female", "Male"],
    "country":              ["Australia", "Bangladesh", "Canada", "Germany", "India", "UK", "USA"],
    "city":                 ["Berlin", "Delhi", "Dhaka", "London", "New York", "Sydney", "Toronto"],
    "customer_segment":     ["Enterprise", "Individual", "SME"],
    "signup_channel":       ["Mobile", "Referral", "Web"],
    "contract_type":        ["Monthly", "Quarterly", "Yearly"],
    "payment_method":       ["Bank Transfer", "Card", "PayPal"],
    "discount_applied":     ["No", "Yes"],
    "price_increase_last_3m": ["No", "Yes"],
    "complaint_type":       ["no_complaint", "Billing", "Service", "Technical"],
    "survey_response":      ["Neutral", "Satisfied", "Unsatisfied"],
}

# ── Cached loaders ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models() -> dict:
    """Charge dynamiquement tous les modèles présents sur disque (originaux + calibrés)."""
    models = {}
    for name, fname in [
        ("XGBoost",           "XGBoost.pkl"),
        ("Random Forest",     "RandomForest.pkl"),
        ("LightGBM",          "LightGBM.pkl"),
        ("LogReg (baseline)", "LogisticRegression.pkl"),
        ("MLP",               "MLP.pkl"),
        ("RF Calibrated",     "RandomForest_Calibrated.pkl"),
        ("LightGBM Cal.",     "LightGBM_Calibrated.pkl"),
        ("XGBoost Cal.",      "XGBoost_Calibrated.pkl"),
    ]:
        p = MODELS_DIR / fname
        if p.exists():
            try:
                models[name] = joblib.load(p)
            except Exception:
                pass
    return models

@st.cache_data
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW)

@st.cache_resource
def get_test_split():
    from src.data.preprocessing import load_and_split
    return load_and_split()

@st.cache_resource
def get_model_shap(model_name: str):
    models = load_models()
    if model_name not in models:
        return None
    _, X_test, _, _ = get_test_split()
    n = 300 if model_name == "Random Forest" else 400
    try:
        return get_shap_values(models[model_name], X_test, n_samples=n)
    except Exception:
        return None

@st.cache_data
def compute_all_metrics() -> pd.DataFrame:
    models = load_models()
    _, X_test, _, y_test = get_test_split()
    rows = []
    for name, pipe in models.items():
        try:
            y_proba = predict_proba_positive(pipe, X_test)
            m = compute_metrics(y_test, y_proba, model_name=name)
            rows.append(m)
        except Exception:
            pass
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()

# ── Helpers ───────────────────────────────────────────────────────────────────
def predict_proba_positive(pipe, X) -> np.ndarray:
    out = pipe.predict_proba(X)
    return out if out.ndim == 1 else out[:, 1]

def build_default_row() -> dict:
    row = {feat: med for feat, (_, _, med) in FEATURE_RANGES.items()}
    for feat, opts in CAT_OPTS.items():
        row[feat] = opts[0]
    return row

def kpi(icon: str, label: str, value: str, sub: str = "",
        color: str = ACCENT, trend: str = "") -> str:
    trend_html = ""
    if trend:
        cls = "kpi-trend-up" if trend.startswith("▲") else "kpi-trend-down"
        trend_html = f'<span class="{cls}">{trend}</span>'
    return f"""
    <div class="kpi-card" style="--accent:{color}">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color}">{value}</div>
        <div class="kpi-sub">{trend_html}{sub}</div>
    </div>"""

def section(title: str) -> None:
    st.markdown(
        f'<div class="section-header">'
        f'<div class="section-header-dot"></div>'
        f'<div class="section-header-text">{title}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

def risk_badge(proba: float, threshold: float) -> str:
    if proba < threshold * 0.6:
        return '<span class="risk-badge risk-low">● Low Risk</span>'
    if proba < threshold:
        return '<span class="risk-badge risk-medium">● Medium Risk</span>'
    return '<span class="risk-badge risk-high">● High Risk</span>'

def shap_waterfall(shap_row, feat_names, proba, base_val, color: str = ACCENT) -> go.Figure:
    idx = np.argsort(np.abs(shap_row))[::-1][:12]
    names = [feat_names[i] for i in idx][::-1]
    vals  = shap_row[idx][::-1]
    colors = [DANGER if v > 0 else "#8B5CF6" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.4f}" for v in vals],
        textposition="outside",
        textfont=dict(size=10, family="JetBrains Mono", color="#64748B"),
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY,
        title=dict(
            text=(
                f"<b>SHAP Explanation</b> — "
                f"Churn probability: <b style='color:{DANGER}'>{proba:.1%}</b>"
                f"  ·  Base rate: {base_val:.3f}"
            ),
            font=dict(size=13, color="#0F172A"), x=0,
        ),
        xaxis=dict(title="SHAP value", gridcolor=GRID_COLOR, zeroline=True,
                   zerolinecolor="#E5E7EB", zerolinewidth=1),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        height=400,
        showlegend=False,
        bargap=0.3,
    )
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # ── Brand ────────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="padding:20px 16px 16px;border-bottom:1px solid #F0F2F5;margin-bottom:8px">'
        '<div style="font-size:1rem;font-weight:800;color:#0F172A !important">◈ Churn Intelligence</div>'
        '<div style="font-size:0.65rem;color:#64748B !important;margin-top:2px">AI Platform · EFREI M1 · RNCP40875</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Stratégie business ────────────────────────────────────────────────────
    st.markdown(
        '<p style="font-size:0.7rem;font-weight:700;text-transform:uppercase;'
        'letter-spacing:0.1em;color:#64748B !important;margin:12px 0 4px 0">Stratégie</p>',
        unsafe_allow_html=True,
    )
    strategy_key = st.radio(
        "Stratégie",
        options=list(STRATEGIES.keys()),
        index=0,
        label_visibility="collapsed",
    )
    cfg = STRATEGIES[strategy_key]

    st.markdown(
        f'<div style="margin:6px 0 12px;padding:10px 12px;background:#EEF2FF;'
        f'border-left:3px solid {cfg["badge_color"]};border-radius:0 8px 8px 0">'
        f'<div style="font-size:0.68rem;font-weight:700;color:{cfg["badge_color"]} !important;'
        f'text-transform:uppercase;margin-bottom:3px">{cfg["headline"]}</div>'
        f'<div style="font-size:0.71rem;color:#64748B !important;line-height:1.5">{cfg["desc"]}</div>'
        f'<div style="font-size:0.62rem;color:{cfg["badge_color"]} !important;margin-top:6px;opacity:0.8">{cfg["metrics"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Sélection modèle (4 modèles) ─────────────────────────────────────────
    st.markdown(
        '<p style="font-size:0.7rem;font-weight:700;text-transform:uppercase;'
        'letter-spacing:0.1em;color:#64748B !important;margin:0 0 4px 0">Modèle actif</p>',
        unsafe_allow_html=True,
    )

    _strat_default_model = cfg["model_key"]
    _default_idx = ALL_MODELS.index(_strat_default_model) if _strat_default_model in ALL_MODELS else 0
    selected_model = st.selectbox(
        "Modèle actif",
        options=ALL_MODELS,
        index=_default_idx,
        label_visibility="collapsed",
        key=f"model__{strategy_key}",
    )

    _mc = MODEL_INFO[selected_model]
    _mc_color = MODEL_COLORS[selected_model]
    st.markdown(
        f'<div style="margin:6px 0 0;padding:10px 12px;background:#F4F6F8;'
        f'border:1px solid {hex_alpha(_mc_color,"44")};border-radius:8px">'
        f'<div style="font-size:0.75rem;font-weight:700;color:{_mc_color} !important;margin-bottom:4px">'
        f'{_mc["icon"]} {_mc["tag"]}</div>'
        f'<div style="font-size:0.71rem;color:#64748B !important;line-height:1.5">{_mc["desc"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Seuil de décision ─────────────────────────────────────────────────────
    st.markdown(
        '<p style="font-size:0.7rem;font-weight:700;text-transform:uppercase;'
        'letter-spacing:0.1em;color:#64748B !important;margin:0 0 4px 0">Seuil de décision</p>',
        unsafe_allow_html=True,
    )
    _thresh_key = MODEL_THRESH_KEY.get(selected_model, selected_model)
    _default_t  = OPTIMAL_THRESHOLDS.get(_thresh_key, 0.50)
    threshold = st.slider(
        "Seuil",
        min_value=0.10, max_value=0.90,
        value=_default_t, step=0.01,
        help=f"Seuil optimal F1 pour {selected_model} : {_default_t:.2f}",
        label_visibility="collapsed",
        key=f"thresh__{selected_model}",
    )
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;font-size:0.72rem;margin-top:-8px">'
        f'<span style="color:{_mc_color} !important;font-weight:700">cut-off = {threshold:.2f}</span>'
        f'<span style="color:#94A3B8 !important">optimal F1 = {_default_t:.2f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Infos projet ──────────────────────────────────────────────────────────
    st.caption("EFREI M1 Data Engineering")
    st.caption("RNCP40875 — Bloc 2 · Projet 2")
    st.caption("10 000 clients SaaS · 8 modèles ML")
    st.caption("SHAP TreeExplainer · PR-AUC optimisé")

    st.markdown(
        f'<div style="margin-top:18px;padding:8px 12px;background:#F4F6F8;'
        f'border-radius:6px;text-align:center">'
        f'<span style="color:{ACCENT};font-size:0.7rem;font-weight:700;letter-spacing:0.08em">'
        f'v2.0 · POST-SOUTENANCE</span></div>',
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
df_raw = load_raw()
churn_rate = df_raw["churn"].mean()
rev_risk   = df_raw[df_raw["churn"] == 1]["total_revenue"].sum()
n_churners = int(df_raw["churn"].sum())
color_active = MODEL_COLORS.get(selected_model, cfg["badge_color"])

st.markdown(f"""
<div class="hero">
    <div class="hero-eyebrow">Churn Intelligence Platform</div>
    <div class="hero-title">Customer Retention <span>Intelligence</span></div>
    <div class="hero-sub">
        AI-powered churn prediction · 10,000 SaaS customers · Real-time scoring
    </div>
    <div class="hero-badges" style="margin-top:14px">
        <span class="hero-badge glow-pulse"
              style="color:{color_active};border-color:{color_active}33;
                     background:{color_active}11">
            {MODEL_INFO[selected_model]['icon']} {selected_model}
        </span>
        <span class="hero-badge" style="color:#64748B;border-color:#E5E7EB;background:#FFFFFF">
            threshold = {threshold:.2f}
        </span>
        <span class="hero-badge" style="color:#64748B;border-color:#E5E7EB;background:#FFFFFF">
            {churn_rate:.1%} churn rate
        </span>
        <span class="hero-badge" style="color:#64748B;border-color:#E5E7EB;background:#FFFFFF">
            ${rev_risk:,.0f} at risk
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_overview, tab_predict, tab_compare, tab_simulate, tab_bi = st.tabs([
    "  Overview  ",
    "  Score Client  ",
    "  Model Comparison  ",
    "  Simulation  ",
    "  💼 Business Intelligence  ",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:

    # ── KPI row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    non_churners = df_raw[df_raw["churn"] == 0]
    churners     = df_raw[df_raw["churn"] == 1]

    k1.markdown(kpi("◈", "Total Clients",
                    f"{len(df_raw):,}", "active accounts"), unsafe_allow_html=True)
    k2.markdown(kpi("⚡", "Churn Rate",
                    f"{churn_rate:.1%}", "class imbalance 10:1",
                    color=DANGER, trend="▲ minority class"),
                unsafe_allow_html=True)
    k3.markdown(kpi("$", "Revenue at Risk",
                    f"${rev_risk/1e3:,.0f}K", f"{n_churners:,} accounts churned",
                    color=WARNING), unsafe_allow_html=True)
    k4.markdown(kpi("✓", "Revenue Secured",
                    f"${non_churners['total_revenue'].sum()/1e3:,.0f}K",
                    "stable accounts",
                    color=SUCCESS), unsafe_allow_html=True)
    k5.markdown(kpi("⊘", "Churners Detected",
                    f"{n_churners:,}", f"of {len(df_raw):,} total",
                    color="#8B5CF6"), unsafe_allow_html=True)
    # Nouveau KPI v2 — ROI Pilote (Scénario C, top 10% expected loss)
    k6.markdown(kpi("▲", "ROI Pilote (Scén. C)",
                    "938%", "Top 10% expected loss · 3-mo pilot",
                    color=SUCCESS, trend="▲ vs 548% Scén. A"),
                unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Charts row 1 ──────────────────────────────────────────────────────────
    section("CHURN DISTRIBUTION ANALYSIS")
    col_a, col_b = st.columns(2)

    with col_a:
        # Churn by segment — sleek horizontal bars
        seg = (df_raw.groupby("customer_segment")["churn"]
               .agg(["mean", "count"])
               .rename(columns={"mean": "rate", "count": "n"})
               .reset_index()
               .sort_values("rate", ascending=True))

        fig = go.Figure()
        for i, row in seg.iterrows():
            color = DANGER if row.rate > 0.12 else (WARNING if row.rate > 0.08 else SUCCESS)
            fig.add_trace(go.Bar(
                x=[row.rate], y=[row.customer_segment],
                orientation="h",
                marker=dict(
                    color=color,
                    opacity=0.85,
                    line=dict(width=0),
                ),
                text=f"{row.rate:.1%}",
                textposition="outside",
                textfont=dict(color=color, size=11, family="JetBrains Mono"),
                customdata=[[row.n]],
                hovertemplate=f"<b>{row.customer_segment}</b><br>"
                              f"Churn rate: {row.rate:.1%}<br>"
                              f"Count: {row.n:,}<extra></extra>",
                name=row.customer_segment,
                showlegend=False,
            ))

        fig.add_vline(x=churn_rate, line_dash="dot", line_color="#E5E7EB",
                      annotation_text=f"avg {churn_rate:.1%}",
                      annotation_font_size=10, annotation_font_color="#64748B")
        fig.update_layout(
            **PLOTLY,
            title=dict(text="Churn Rate by Segment", font=dict(size=13, color="#0F172A"), x=0),
            xaxis=dict(tickformat=".0%", gridcolor=GRID_COLOR, title=""),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", title=""),
            height=240, barmode="overlay", bargap=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        # Churn by contract type — donut
        ct = df_raw.groupby("contract_type")["churn"].mean().reset_index()
        ct.columns = ["contract", "rate"]

        fig = go.Figure(go.Pie(
            labels=ct.contract, values=ct.rate,
            hole=0.65,
            marker=dict(colors=[DANGER, WARNING, SUCCESS],
                        line=dict(color="#FAFBFC", width=3)),
            textinfo="label+percent",
            textfont=dict(size=11, family="Inter"),
            hovertemplate="<b>%{label}</b><br>Churn rate: %{value:.1%}<extra></extra>",
        ))
        fig.add_annotation(
            text=f"<b>{ct['rate'].max():.0%}</b><br><span style='font-size:10'>max</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#0F172A", family="Inter"),
        )
        fig.update_layout(
            **PLOTLY,
            title=dict(text="Churn by Contract Type", font=dict(size=13, color="#0F172A"), x=0),
            height=240, showlegend=True,
            legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center",
                        font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Charts row 2 ──────────────────────────────────────────────────────────
    section("KEY SIGNALS")
    col_c, col_d, col_e = st.columns([1.2, 1.2, 0.8])

    with col_c:
        # CSAT distribution — violin/strip
        fig = go.Figure()
        for churn_val, label, color in [(0, "Retained", SUCCESS), (1, "Churned", DANGER)]:
            sub = df_raw[df_raw["churn"] == churn_val]["csat_score"]
            fig.add_trace(go.Violin(
                y=sub, name=label,
                fillcolor=hex_alpha(color, "22"),
                line_color=color,
                meanline=dict(visible=True, color=color),
                points=False,
                box=dict(visible=True, fillcolor=hex_alpha(color, "33"), line_color=color),
                hovertemplate=f"<b>{label}</b><br>CSAT: %{{y:.1f}}<extra></extra>",
            ))
        fig.update_layout(
            **PLOTLY,
            title=dict(text="CSAT Score Distribution", font=dict(size=13, color="#0F172A"), x=0),
            yaxis=dict(title="CSAT", gridcolor=GRID_COLOR),
            height=260, violingap=0.3, legend=dict(x=0.7, y=0.98, font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        # Monthly logins vs tenure — scatter density
        sample = df_raw.sample(min(600, len(df_raw)), random_state=42)
        fig = px.scatter(
            sample, x="tenure_months", y="monthly_logins",
            color=sample["churn"].map({0: "Retained", 1: "Churned"}),
            color_discrete_map={"Retained": hex_alpha(SUCCESS, "88"), "Churned": hex_alpha(DANGER, "AA")},
            opacity=0.7, size_max=6,
        )
        fig.update_traces(marker=dict(size=5, line=dict(width=0)))
        fig.update_layout(
            **PLOTLY,
            title=dict(text="Tenure vs Logins · Churn pattern",
                       font=dict(size=13, color="#0F172A"), x=0),
            xaxis=dict(title="Tenure (months)", gridcolor=GRID_COLOR),
            yaxis=dict(title="Monthly logins", gridcolor=GRID_COLOR),
            height=260, legend=dict(title="", x=0.6, y=0.98, font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_e:
        # Revenue at risk by segment — clean bars
        rev_seg = (churners.groupby("customer_segment")["total_revenue"]
                   .sum().reset_index().sort_values("total_revenue", ascending=True))
        fig = go.Figure(go.Bar(
            x=rev_seg.total_revenue / 1e3,
            y=rev_seg.customer_segment,
            orientation="h",
            marker=dict(
                color=[hex_alpha(ACCENT, "99"), hex_alpha(ACCENT, "BB"), ACCENT],
                line=dict(width=0),
            ),
            text=[f"${v/1e3:.0f}K" for v in rev_seg.total_revenue],
            textposition="outside",
            textfont=dict(color=ACCENT, size=10, family="JetBrains Mono"),
        ))
        fig.update_layout(
            **PLOTLY,
            title=dict(text="Revenue at Risk ($K)", font=dict(size=13, color="#0F172A"), x=0),
            xaxis=dict(title="", gridcolor=GRID_COLOR),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            height=260, showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Model performance strip ────────────────────────────────────────────────
    section(f"ACTIVE MODEL — {selected_model.upper()}")
    metrics_df = compute_all_metrics()
    if not metrics_df.empty and selected_model in metrics_df.index:
        m = metrics_df.loc[selected_model]
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        for col, metric, label, icon, color in [
            (m1, "pr_auc",    "PR-AUC",    "◎", ACCENT),
            (m2, "roc_auc",   "ROC-AUC",   "◎", "#8B5CF6"),
            (m3, "recall",    "Recall",    "◎", SUCCESS),
            (m4, "f1",        "F1 Score",  "◎", WARNING),
            (m5, "precision", "Precision", "◎", "#EC4899"),
            (m6, "accuracy",  "Accuracy",  "◎", hex_alpha(ACCENT, "99")),
        ]:
            col.markdown(
                kpi(icon, label, f"{m.get(metric, 0):.3f}", "test set · 2,000 obs", color),
                unsafe_allow_html=True,
            )

    # ── Top 5 clients critiques (XGBoost sur test set) ────────────────────────
    section("TOP 5 CRITICAL CUSTOMERS — XGBOOST SCORING")
    _models_cache = load_models()
    if "XGBoost" in _models_cache:
        _, X_test_ov, _, _ = get_test_split()
        _xgb_proba = predict_proba_positive(_models_cache["XGBoost"], X_test_ov)

        top5 = pd.DataFrame({
            "customer_id":       df_raw.loc[X_test_ov.index, "customer_id"].values,
            "csat_score":        X_test_ov["csat_score"].values,
            "payment_failures":  X_test_ov["payment_failures"].values,
            "tenure_months":     X_test_ov["tenure_months"].values,
            "total_revenue":     X_test_ov["total_revenue"].values,
            "churn_proba":       _xgb_proba,
        })
        top5["revenue_at_risk"] = top5["total_revenue"] * top5["churn_proba"]
        top5 = top5.nlargest(5, "churn_proba").reset_index(drop=True)

        def _color_proba(v):
            if v > 0.75:
                return f"background-color:{DANGER}22;color:{DANGER};font-weight:700"
            if v > 0.50:
                return f"background-color:{WARNING}22;color:{WARNING};font-weight:600"
            return ""

        styled = (
            top5.style
                .format({
                    "csat_score":      "{:.1f}",
                    "payment_failures":"{:.0f}",
                    "tenure_months":   "{:.0f}",
                    "total_revenue":   "${:,.0f}",
                    "churn_proba":     "{:.1%}",
                    "revenue_at_risk": "${:,.0f}",
                })
                .map(_color_proba, subset=["churn_proba"])
                .set_table_styles([
                    {"selector": "th", "props": [("background-color", "#FFFFFF"),
                                                 ("color", "#0F172A"),
                                                 ("font-family", "Inter"),
                                                 ("font-size", "0.75rem"),
                                                 ("text-transform", "uppercase"),
                                                 ("letter-spacing", "0.05em")]},
                    {"selector": "td", "props": [("background-color", "#F4F6F8"),
                                                 ("color", "#E5E7EB"),
                                                 ("font-family", "JetBrains Mono"),
                                                 ("font-size", "0.82rem")]},
                ])
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)
        st.caption(
            "🔴 Rouge : proba > 0.75 (segment CRITIQUE) · 🟠 Orange : 0.50–0.75 (HAUT). "
            "Ces clients sont candidats prioritaires au Scénario C (top 10% expected loss)."
        )
    else:
        st.info("XGBoost.pkl introuvable — relancer `scripts/train_xgb_and_calibrate.py`.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SCORE CLIENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    section("CLIENT RISK ASSESSMENT")

    with st.form("score_form"):
        st.markdown(
            '<div style="margin-bottom:20px">'
            '<div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;'
            'letter-spacing:0.1em;color:#64748B;margin-bottom:4px">Customer Profile</div>'
            '<div style="font-size:0.8rem;color:#94A3B8">'
            'Adjust the signals below to score a customer\'s churn risk in real-time.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # ── Top signals (SHAP-informed) ──
        st.markdown(
            f'<div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;'
            f'letter-spacing:0.1em;color:{ACCENT};margin-bottom:12px;'
            f'padding:8px 12px;background:#EEF2FF;border-radius:8px;'
            f'border-left:2px solid {ACCENT}">⚡ Top SHAP signals — highest churn impact</div>',
            unsafe_allow_html=True,
        )

        sig1, sig2, sig3, sig4 = st.columns(4)
        csat     = sig1.slider("★ CSAT Score",         1.0, 5.0,  4.0, 0.5)
        pay_fail = sig2.slider("✕ Payment Failures",    0,   5,    0)
        tenure   = sig3.slider("⌛ Tenure (months)",    1,   59,   30)
        logins   = sig4.slider("⇋ Monthly Logins",     0,   54,   20)

        sig5, sig6, sig7, sig8 = st.columns(4)
        total_rev_v  = sig5.slider("$ Total Revenue",       10,   5900, 720)
        nps          = sig6.slider("↑ NPS Score",           -100, 100,  19)
        active_days  = sig7.slider("◷ Active Days/week",    0,    7,    3)
        last_login   = sig8.slider("⊳ Days since login",    0,    80,   6)

        with st.expander("+ Additional features"):
            u1, u2, u3, u4 = st.columns(4)
            session_time = u1.slider("avg_session_time",     1.0,  42.0, 15.0)
            feat_used    = u2.slider("features_used",        1,    15,   5)
            growth_rate  = u3.slider("usage_growth_rate",   -0.6,  0.5,  0.0, 0.05)
            email_rate   = u4.slider("email_open_rate",      0.1,  0.9,  0.5, 0.05)

            u5, u6, u7, u8 = st.columns(4)
            click_rate   = u5.slider("marketing_click_rate", 0.0,  0.5,  0.2, 0.05)
            tickets      = u6.slider("support_tickets",      0,    7,    1)
            res_time     = u7.slider("avg_resolution_time",  1.0,  62.0, 24.0)
            esc_v        = u8.slider("escalations",          0,    4,    0)

            u9, u10, u11 = st.columns(3)
            monthly_fee_v = u9.slider("monthly_fee",         10,   100,  30)
            age_v         = u10.slider("age",                18,   74,   46)
            ref_v         = u11.slider("referral_count",     0,    7,    1)

            c1, c2, c3, c4 = st.columns(4)
            gender_v   = c1.selectbox("gender",           CAT_OPTS["gender"])
            country_v  = c2.selectbox("country",          CAT_OPTS["country"])
            city_v     = c3.selectbox("city",             CAT_OPTS["city"])
            segment_v  = c4.selectbox("customer_segment", CAT_OPTS["customer_segment"])

            c5, c6, c7, c8 = st.columns(4)
            signup_v   = c5.selectbox("signup_channel",   CAT_OPTS["signup_channel"])
            contract_v = c6.selectbox("contract_type",    CAT_OPTS["contract_type"])
            payment_v  = c7.selectbox("payment_method",   CAT_OPTS["payment_method"])
            discount_v = c8.selectbox("discount_applied", CAT_OPTS["discount_applied"])

            c9, c10, c11 = st.columns(3)
            price_inc_v = c9.selectbox("price_increase_last_3m", CAT_OPTS["price_increase_last_3m"])
            complaint_v = c10.selectbox("complaint_type",        CAT_OPTS["complaint_type"])
            survey_v    = c11.selectbox("survey_response",       CAT_OPTS["survey_response"])

        submitted = st.form_submit_button(
            f"  ◈  Score with {selected_model}  →  ",
            use_container_width=True, type="primary",
        )

    if submitted:
        client_row = pd.DataFrame([{
            "age": age_v, "gender": gender_v, "country": country_v, "city": city_v,
            "customer_segment": segment_v, "tenure_months": tenure,
            "signup_channel": signup_v, "contract_type": contract_v,
            "monthly_logins": logins, "weekly_active_days": active_days,
            "avg_session_time": session_time, "features_used": feat_used,
            "usage_growth_rate": growth_rate, "last_login_days_ago": last_login,
            "monthly_fee": monthly_fee_v, "total_revenue": total_rev_v,
            "payment_method": payment_v, "payment_failures": pay_fail,
            "discount_applied": discount_v, "price_increase_last_3m": price_inc_v,
            "support_tickets": tickets, "avg_resolution_time": res_time,
            "complaint_type": complaint_v, "csat_score": csat, "escalations": esc_v,
            "email_open_rate": email_rate, "marketing_click_rate": click_rate,
            "nps_score": nps, "survey_response": survey_v, "referral_count": ref_v,
        }])

        models = load_models()
        pipe = models.get(selected_model)

        if pipe:
            proba = float(predict_proba_positive(pipe, client_row)[0])
            pred  = int(proba >= threshold)
            color_result = DANGER if pred == 1 else SUCCESS

            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            section("SCORING RESULT")

            # Result cards
            r1, r2, r3, r4 = st.columns([1, 1, 1, 1.8])

            cls_label = "CHURN" if pred == 1 else "SAFE"
            r1.markdown(
                f'<div class="pred-card">'
                f'<div class="pred-label">Churn Probability</div>'
                f'<div class="pred-proba" style="color:{color_result}">{proba:.1%}</div>'
                f'<div style="margin-top:10px">{risk_badge(proba, threshold)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            r2.markdown(
                f'<div class="pred-card">'
                f'<div class="pred-label">Classification</div>'
                f'<div class="pred-proba" style="color:{color_result}">{cls_label}</div>'
                f'<div style="margin-top:10px;font-size:0.72rem;color:#64748B">threshold = {threshold:.2f}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            r3.markdown(
                f'<div class="pred-card">'
                f'<div class="pred-label">Model</div>'
                f'<div style="font-size:1.1rem;font-weight:800;color:#0F172A;margin:10px 0;line-height:1.2">{selected_model}</div>'
                f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.65rem;color:{cfg["badge_color"]}">{cfg["metrics"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            with r4:
                bar_pct = proba * 100
                bar_color = DANGER if pred else SUCCESS
                fig_g = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={"suffix": "%", "font": {"size": 30, "color": "#0F172A",
                                                    "family": "Inter"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#E5E7EB",
                                 "tickfont": {"size": 9, "color": "#64748B"}},
                        "bar":  {"color": bar_color, "thickness": 0.18},
                        "bgcolor": "#F0F2F5",
                        "steps": [
                            {"range": [0,  threshold * 60], "color": "#ECFDF5"},
                            {"range": [threshold * 60, threshold * 100], "color": "#FFFBEB"},
                            {"range": [threshold * 100, 100], "color": "#FEF2F2"},
                        ],
                        "threshold": {
                            "line": {"color": WARNING, "width": 2},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                ))
                fig_g.update_layout(**PLOTLY, height=200)
                st.plotly_chart(fig_g, use_container_width=True)

            # SHAP waterfall
            shap_data = get_model_shap(selected_model)
            if shap_data is not None:
                try:
                    expl = explain_single(pipe, client_row, shap_data)
                    fig = shap_waterfall(
                        expl["shap_values_row"], expl["feature_names"],
                        proba, expl["expected_value"],
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(
                        '<div style="font-size:0.72rem;color:#94A3B8;text-align:center;'
                        'margin-top:-8px">'
                        '🔴 Pushes toward churn  ·  🔵 Protects from churn  ·  '
                        'Width = magnitude of impact</div>',
                        unsafe_allow_html=True,
                    )
                except Exception as e:
                    st.warning(f"SHAP unavailable: {e}")

            # Action recommendation
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if pred == 1:
                st.markdown(
                    f'<div style="background:#FEF2F2;border:1px solid #FEE2E2;border-radius:12px;padding:16px 20px">'
                    f'<div style="color:{DANGER};font-weight:700;font-size:0.85rem;margin-bottom:8px">⚠ High Churn Risk — Recommended Actions</div>'
                    f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;font-size:0.78rem;color:#64748B">'
                    f'<div>① Trigger CS call within 48h if CSAT ≤ 2</div>'
                    f'<div>② Offer retention discount if payment_failures ≥ 1</div>'
                    f'<div>③ Send re-engagement email if logins &lt; 3/month</div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="background:#ECFDF5;border:1px solid #D1FAE5;border-radius:12px;padding:16px 20px">'
                    f'<div style="color:{SUCCESS};font-weight:700;font-size:0.85rem">✓ Low Risk — Customer is stable</div>'
                    f'<div style="font-size:0.78rem;color:#64748B;margin-top:4px">Monitor CSAT and login frequency for early signals.</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    models     = load_models()
    _, X_test, _, y_test = get_test_split()
    metrics_df = compute_all_metrics()
    from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, auc

    # ── 🎯 Sélection contextuelle (v2) ────────────────────────────────────────
    section("🎯 SÉLECTION CONTEXTUELLE — 3 CHAMPIONS, 3 USAGES")
    st.markdown(
        '<div style="font-size:0.78rem;color:#64748B;margin-bottom:16px">'
        'Chaque champion couvre un cas d\'usage distinct. Choisissez selon la contrainte : '
        'budget CRM, taille de campagne, ou fiabilité des probabilités.</div>',
        unsafe_allow_html=True,
    )

    # Strategy comparison cards (3 colonnes v2)
    sc1, sc2, sc3 = st.columns(3)

    for col, (strat_name, strat_cfg) in zip([sc1, sc2, sc3], STRATEGIES.items()):
        m_key = strat_cfg["model_key"]
        m = metrics_df.loc[m_key] if (not metrics_df.empty and m_key in metrics_df.index) else {}
        is_active = (m_key == selected_model)
        badge_color = strat_cfg["badge_color"]
        border = badge_color if is_active else "#E5E7EB"
        # Border-left 4px coloré par champion (indigo / vert / orange)
        left_stripe = f"border-left:4px solid {badge_color};padding-left:16px;"
        card_style = (
            f"{left_stripe}background:#FFFFFF;box-shadow:0 4px 16px {hex_alpha(badge_color,'22')}"
            if is_active
            else left_stripe
        )
        active_badge = (
            f'<span style="font-size:0.65rem;color:{badge_color};font-weight:700;'
            f'background:{hex_alpha(badge_color,"22")};padding:3px 8px;border-radius:999px">ACTIVE</span>'
            if is_active else ""
        )
        thresh = OPTIMAL_THRESHOLDS.get(MODEL_THRESH_KEY.get(m_key, m_key), 0.5)
        html = (
            f'<div class="compare-card" style="border-color:{border};{card_style}">'
            f'<div class="compare-card-header"><div>'
            f'<div class="compare-card-title">{strat_name}</div>'
            f'<div style="font-size:0.72rem;color:#64748B;margin-top:2px">{strat_cfg["headline"]}</div>'
            f'</div>{active_badge}</div>'
            f'<div class="compare-metric-row">'
            f'<span class="compare-metric-label">PR-AUC</span>'
            f'<span class="compare-metric-value" style="color:{badge_color}">{m.get("pr_auc", 0):.4f}</span>'
            f'</div>'
            f'<div class="compare-metric-row">'
            f'<span class="compare-metric-label">ROC-AUC</span>'
            f'<span class="compare-metric-value">{m.get("roc_auc", 0):.4f}</span>'
            f'</div>'
            f'<div class="compare-metric-row">'
            f'<span class="compare-metric-label">Recall</span>'
            f'<span class="compare-metric-value" style="color:{SUCCESS}">{m.get("recall", 0):.4f}</span>'
            f'</div>'
            f'<div class="compare-metric-row">'
            f'<span class="compare-metric-label">F1 Score</span>'
            f'<span class="compare-metric-value">{m.get("f1", 0):.4f}</span>'
            f'</div>'
            f'<div class="compare-metric-row">'
            f'<span class="compare-metric-label">Precision</span>'
            f'<span class="compare-metric-value">{m.get("precision", 0):.4f}</span>'
            f'</div>'
            f'<div class="compare-metric-row">'
            f'<span class="compare-metric-label">Optimal Threshold</span>'
            f'<span class="compare-metric-value" style="color:{WARNING}">{thresh:.2f}</span>'
            f'</div>'
            f'<div style="margin-top:12px;padding-top:12px;border-top:1px solid #F0F2F5;'
            f'font-size:0.72rem;color:#64748B">{strat_cfg["desc"]}</div>'
            f'</div>'
        )
        col.markdown(html, unsafe_allow_html=True)

    # ── ROC + PR curves ───────────────────────────────────────────────────────
    section("PERFORMANCE CURVES")
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("ROC Curve — Discriminative power",
                        "Precision-Recall — Minority class performance"),
    )
    fig.update_annotations(font_size=11, font_color="#64748B")

    for name, pipe in models.items():
        try:
            y_proba = predict_proba_positive(pipe, X_test)
            color   = MODEL_COLORS.get(name, "#888")
            width   = 2.5 if name == selected_model else 1.5
            opacity = 1.0 if name == selected_model else 0.5

            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_val = auc(fpr, tpr)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{name} · AUC={roc_val:.3f}",
                line=dict(color=color, width=width),
                opacity=opacity,
                hovertemplate=f"<b>{name}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            ), row=1, col=1)

            prec, rec, _ = precision_recall_curve(y_test, y_proba)
            pr_val = average_precision_score(y_test, y_proba)
            fig.add_trace(go.Scatter(
                x=rec, y=prec, mode="lines",
                name=f"{name} · AP={pr_val:.3f}",
                line=dict(color=color, width=width),
                opacity=opacity, showlegend=False,
                hovertemplate=f"<b>{name}</b><br>Recall: %{{x:.3f}}<br>Prec: %{{y:.3f}}<extra></extra>",
            ), row=1, col=2)
        except Exception:
            pass

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random",
        line=dict(color="#E5E7EB", dash="dot", width=1), showlegend=False,
    ), row=1, col=1)
    fig.add_hline(y=y_test.mean(), line_dash="dot", line_color="#E5E7EB",
                  row=1, col=2)

    fig.update_xaxes(gridcolor=GRID_COLOR, row=1, col=1, title_text="False Positive Rate",
                     title_font_size=10)
    fig.update_yaxes(gridcolor=GRID_COLOR, row=1, col=1, title_text="True Positive Rate",
                     title_font_size=10)
    fig.update_xaxes(gridcolor=GRID_COLOR, row=1, col=2, title_text="Recall",
                     title_font_size=10)
    fig.update_yaxes(gridcolor=GRID_COLOR, row=1, col=2, title_text="Precision",
                     title_font_size=10)
    fig.update_layout(
        **PLOTLY,
        height=380,
        legend=dict(x=0.35, y=0.05, font=dict(size=10), bgcolor="#FFFFFF",
                    bordercolor="#E5E7EB", borderwidth=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── 8-MODEL COMPARISON TABLE (v2) ─────────────────────────────────────────
    section("📊 8 MODELS · SIDE-BY-SIDE COMPARISON")

    CHAMPION_BADGES = {
        "XGBoost":       ("🏆 Precision", ACCENT),
        "RF Calibrated": ("🏆 F1",        SUCCESS),
        "LightGBM":      ("🏆 Recall",    WARNING),
    }

    def _fmt_row(name, row):
        badge_txt, badge_col = CHAMPION_BADGES.get(name, ("", ""))
        badge_html = (
            f'<span style="background:{hex_alpha(badge_col,"22")};color:{badge_col};'
            f'padding:2px 8px;border-radius:999px;font-size:0.65rem;font-weight:700;'
            f'margin-left:8px">{badge_txt}</span>' if badge_txt else ""
        )
        row_bg = "#EEF2FF" if name in CHAMPION_BADGES else "#F4F6F8"
        cells = "".join(
            f'<td style="padding:8px 12px;text-align:right;font-family:JetBrains Mono;'
            f'font-size:0.78rem;color:#E5E7EB">{row.get(k, 0):.4f}</td>'
            for k in ("roc_auc", "pr_auc", "f1", "recall", "precision", "accuracy")
        )
        return (
            f'<tr style="background:{row_bg}">'
            f'<td style="padding:8px 12px;color:#0F172A;font-weight:600">{name}{badge_html}</td>'
            f'{cells}</tr>'
        )

    if not metrics_df.empty:
        header = (
            '<thead><tr>'
            '<th style="padding:10px 12px;text-align:left;color:#64748B;font-size:0.7rem;'
            'text-transform:uppercase;letter-spacing:0.08em">Model</th>'
            + "".join(
                f'<th style="padding:10px 12px;text-align:right;color:#64748B;font-size:0.7rem;'
                f'text-transform:uppercase;letter-spacing:0.08em">{lbl}</th>'
                for lbl in ("ROC-AUC", "PR-AUC", "F1", "Recall", "Precision", "Accuracy")
            )
            + '</tr></thead>'
        )
        display_order = [n for n in ALL_MODELS if n in metrics_df.index]
        rows = "".join(_fmt_row(n, metrics_df.loc[n]) for n in display_order)
        st.markdown(
            f'<div style="border:1px solid #E5E7EB;border-radius:12px;overflow:hidden">'
            f'<table style="width:100%;border-collapse:collapse">{header}<tbody>{rows}</tbody></table>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div style="margin-top:14px;padding:12px 16px;background:#FFFFFF;'
            f'border-left:2px solid {ACCENT};border-radius:0 8px 8px 0;font-size:0.78rem;color:#64748B">'
            f'ℹ️ La calibration Platt améliore F1 sur LightGBM et RF (+1 à 2 points) '
            f'mais dégrade XGBoost — preuve empirique que ce dernier sort des probabilités '
            f'déjà bien calibrées nativement.'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── RADAR CHART · 8 MODELS × 5 AXES ───────────────────────────────────────
    section("🕸️  RADAR — 8 MODELS × 5 METRICS")
    if not metrics_df.empty:
        radar_axes = ["pr_auc", "roc_auc", "recall", "f1", "precision"]
        radar_labels = ["PR-AUC", "ROC-AUC", "Recall", "F1", "Precision"]
        fig_radar = go.Figure()
        for name in [n for n in ALL_MODELS if n in metrics_df.index]:
            row = metrics_df.loc[name]
            color = MODEL_COLORS.get(name, "#888")
            is_champ = name in CHAMPION_BADGES
            fig_radar.add_trace(go.Scatterpolar(
                r=[row.get(k, 0) for k in radar_axes] + [row.get(radar_axes[0], 0)],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                fillcolor=hex_alpha(color, "18" if is_champ else "08"),
                line=dict(color=color, width=2.5 if is_champ else 1.2),
                name=name,
                opacity=1.0 if is_champ else 0.55,
            ))
        fig_radar.update_layout(
            **PLOTLY,
            polar=dict(
                bgcolor="#FFFFFF",
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="#F0F2F5",
                                tickfont=dict(size=8, color="#64748B")),
                angularaxis=dict(gridcolor="#F0F2F5",
                                 tickfont=dict(size=10, color="#64748B")),
            ),
            height=460,
            legend=dict(x=1.05, y=0.5, font=dict(size=10)),
            title=dict(text="Radar comparatif · Champions en trait épais",
                       font=dict(size=13, color="#0F172A"), x=0),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── SHAP global importance ────────────────────────────────────────────────
    section(f"SHAP FEATURE IMPORTANCE — {selected_model.upper()}")
    shap_data = get_model_shap(selected_model)
    if shap_data is not None:
        top_f = get_top_features(shap_data, n=15)
        fig = go.Figure()
        max_val = top_f.mean_abs_shap.max()
        for _, row in top_f.sort_values("mean_abs_shap").iterrows():
            intensity = row.mean_abs_shap / max_val
            color = f"rgba(99, 102, 241, {0.35 + 0.65 * intensity})"
            fig.add_trace(go.Bar(
                x=[row.mean_abs_shap], y=[row.feature],
                orientation="h",
                marker=dict(color=color, line=dict(width=0)),
                text=f"{row.mean_abs_shap:.4f}",
                textposition="outside",
                textfont=dict(size=9, family="JetBrains Mono", color="#64748B"),
                hovertemplate=f"<b>{row.feature}</b><br>|mean SHAP|: {row.mean_abs_shap:.5f}<extra></extra>",
                name="",
                showlegend=False,
            ))
        fig.update_layout(
            **PLOTLY,
            title=dict(text=f"Global Feature Impact · {selected_model}",
                       font=dict(size=13, color="#0F172A"), x=0),
            xaxis=dict(title="|mean SHAP|", gridcolor=GRID_COLOR),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            height=480, bargap=0.25,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Methodology note ──────────────────────────────────────────────────────
    section("PIPELINE ARCHITECTURE")
    pc1, pc2 = st.columns(2)
    pc1.markdown(
        '<div class="compare-card">'
        '<div class="compare-card-header"><div class="compare-card-title">⚖️ LightGBM · F1 Balanced</div></div>'
        '<div class="compare-metric-row"><span class="compare-metric-label">Step 1</span>'
        '<span class="compare-metric-value" style="font-size:0.7rem">ColumnTransformer</span></div>'
        '<div class="compare-metric-row"><span class="compare-metric-label">Step 2</span>'
        '<span class="compare-metric-value" style="font-size:0.7rem">LGBMClassifier</span></div>'
        f'<div class="compare-metric-row"><span class="compare-metric-label">Imbalance</span>'
        f'<span class="compare-metric-value" style="font-size:0.7rem;color:{ACCENT}">scale_pos_weight = 8.79</span></div>'
        '<div class="compare-metric-row"><span class="compare-metric-label">Tuning</span>'
        '<span class="compare-metric-value" style="font-size:0.7rem">RSCV 20 iter · PR-AUC</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    pc2.markdown(
        '<div class="compare-card">'
        '<div class="compare-card-header"><div class="compare-card-title">🎯 Random Forest + Feature Engineering</div></div>'
        f'<div class="compare-metric-row"><span class="compare-metric-label">Step 1</span>'
        f'<span class="compare-metric-value" style="font-size:0.7rem;color:{SUCCESS}">FeatureEngineer (7 features)</span></div>'
        '<div class="compare-metric-row"><span class="compare-metric-label">Step 2</span>'
        '<span class="compare-metric-value" style="font-size:0.7rem">ColumnTransformer</span></div>'
        '<div class="compare-metric-row"><span class="compare-metric-label">Step 3</span>'
        '<span class="compare-metric-value" style="font-size:0.7rem">RandomForestClassifier</span></div>'
        f'<div class="compare-metric-row"><span class="compare-metric-label">Derived features</span>'
        f'<span class="compare-metric-value" style="font-size:0.65rem;color:{SUCCESS}">engagement_score · payment_failure_rate · support_ratio · …</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
with tab_simulate:
    section("WHAT-IF ANALYSIS — CHURN LEVERS")

    st.markdown(
        f'<div style="font-size:0.8rem;color:#64748B;margin-bottom:20px;'
        f'padding:12px 16px;background:#FFFFFF;border-radius:10px;'
        f'border-left:2px solid {ACCENT}">Tune the 5 SHAP-identified churn levers to see real-time probability shifts. '
        f'All other features stay at dataset medians.</div>',
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns([1, 1, 1])
    with s1:
        sim_csat     = st.slider("★ CSAT Score",          1.0, 5.0, 4.0, 0.5)
        sim_tenure   = st.slider("⌛ Tenure (months)",     1,   59,  30)
    with s2:
        sim_payments = st.slider("✕ Payment Failures",     0,   5,   0)
        sim_logins   = st.slider("⇋ Monthly Logins",      0,   54,  20)
    with s3:
        sim_revenue  = st.slider("$ Total Revenue",        10,  5900, 720)

    default_row = build_default_row()
    sim_row = pd.DataFrame([{**default_row,
        "csat_score": sim_csat, "tenure_months": sim_tenure,
        "payment_failures": sim_payments, "monthly_logins": sim_logins,
        "total_revenue": sim_revenue,
    }])

    models = load_models()
    pipe = models.get(selected_model)

    if pipe:
        proba_sim = float(predict_proba_positive(pipe, sim_row)[0])
        pred_sim  = int(proba_sim >= threshold)
        bar_color_sim = DANGER if pred_sim else SUCCESS

        col_g, col_s = st.columns([1, 2])

        with col_g:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=proba_sim * 100,
                delta={"reference": threshold * 100, "relative": False,
                       "increasing": {"color": DANGER},
                       "decreasing": {"color": SUCCESS},
                       "font": {"size": 14}},
                number={"suffix": "%", "font": {"size": 38, "color": "#0F172A",
                                                "family": "Inter"}},
                title={"text": "Churn Probability",
                       "font": {"color": "#64748B", "size": 11}},
                gauge={
                    "axis": {"range": [0, 100], "tickfont": {"size": 8}},
                    "bar":  {"color": bar_color_sim, "thickness": 0.2},
                    "bgcolor": "#F0F2F5",
                    "steps": [
                        {"range": [0, threshold * 60],  "color": "#ECFDF5"},
                        {"range": [threshold * 60, threshold * 100], "color": "#FFFBEB"},
                        {"range": [threshold * 100, 100], "color": "#FEF2F2"},
                    ],
                    "threshold": {"line": {"color": WARNING, "width": 2},
                                  "thickness": 0.8, "value": threshold * 100},
                },
            ))
            fig_g.update_layout(**PLOTLY, height=260)
            st.plotly_chart(fig_g, use_container_width=True)
            st.markdown(
                f'<div style="text-align:center;margin-top:-8px">{risk_badge(proba_sim, threshold)}</div>',
                unsafe_allow_html=True,
            )

        with col_s:
            # Sensitivity curve — CSAT
            csat_range = np.arange(1.0, 5.25, 0.25)
            proba_csat = []
            for v in csat_range:
                r = pd.DataFrame([{**default_row,
                    "csat_score": v, "tenure_months": sim_tenure,
                    "payment_failures": sim_payments, "monthly_logins": sim_logins,
                    "total_revenue": sim_revenue,
                }])
                proba_csat.append(float(predict_proba_positive(pipe, r)[0]) * 100)

            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(
                x=csat_range, y=proba_csat,
                mode="lines",
                fill="tozeroy",
                fillcolor=hex_alpha(DANGER, "10"),
                line=dict(color=DANGER, width=2.5, shape="spline"),
                name="Churn probability",
                hovertemplate="CSAT %{x:.2f} → %{y:.1f}%<extra></extra>",
            ))
            fig_s.add_hline(y=threshold * 100, line_dash="dot", line_color=WARNING,
                            annotation_text=f"Decision threshold {threshold:.0%}",
                            annotation_font_size=10, annotation_font_color=WARNING)
            fig_s.add_vline(x=sim_csat, line_dash="dot", line_color=ACCENT, line_width=1.5)
            fig_s.add_trace(go.Scatter(
                x=[sim_csat], y=[proba_sim * 100],
                mode="markers",
                marker=dict(size=10, color=bar_color_sim, symbol="circle",
                            line=dict(color="#FAFBFC", width=2)),
                name="Current value",
                hovertemplate=f"CSAT={sim_csat:.1f} → {proba_sim:.1%}<extra></extra>",
            ))
            fig_s.update_layout(
                **PLOTLY,
                title=dict(text=f"Sensitivity to CSAT Score · {selected_model}",
                           font=dict(size=13, color="#0F172A"), x=0),
                xaxis=dict(title="CSAT Score", gridcolor=GRID_COLOR,
                           tickvals=[1, 2, 3, 4, 5]),
                yaxis=dict(title="Churn probability (%)", gridcolor=GRID_COLOR),
                height=260, legend=dict(font=dict(size=10), x=0.65, y=0.98),
            )
            st.plotly_chart(fig_s, use_container_width=True)

        # Levers radar
        section("CLIENT PROFILE vs DATASET MEDIAN")
        levers  = ["csat_score", "tenure_months", "payment_failures",
                   "monthly_logins", "total_revenue"]
        medians = [FEATURE_RANGES[l][2] for l in levers]
        maxs    = [FEATURE_RANGES[l][1] for l in levers]
        sim_v   = [sim_csat, sim_tenure, sim_payments, sim_logins, sim_revenue]
        n_med   = [v / m for v, m in zip(medians, maxs)]
        n_sim   = [v / m for v, m in zip(sim_v, maxs)]

        labels = ["CSAT", "Tenure", "Pmt Failures", "Logins", "Revenue"]

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(
            r=n_med + [n_med[0]], theta=labels + [labels[0]],
            fill="toself",
            fillcolor=hex_alpha(ACCENT, "10"),
            line=dict(color=hex_alpha(ACCENT, "66"), width=1.5),
            name="Dataset median",
        ))
        fig_r.add_trace(go.Scatterpolar(
            r=n_sim + [n_sim[0]], theta=labels + [labels[0]],
            fill="toself",
            fillcolor=hex_alpha(bar_color_sim, "18"),
            line=dict(color=bar_color_sim, width=2.5),
            name="Simulated client",
        ))
        fig_r.update_layout(
            **PLOTLY,
            height=320,
            polar=dict(
                bgcolor="#FFFFFF",
                radialaxis=dict(visible=True, range=[0, 1],
                                gridcolor="#F0F2F5", tickfont=dict(size=8)),
                angularaxis=dict(gridcolor="#F0F2F5",
                                 tickfont=dict(size=10, color="#64748B")),
            ),
            legend=dict(x=0.78, y=1.12, font=dict(size=10)),
        )
        st.plotly_chart(fig_r, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — BUSINESS INTELLIGENCE (v2 — Vision COMEX)
# ══════════════════════════════════════════════════════════════════════════════
with tab_bi:
    # ── Section 1 · Header Executive ─────────────────────────────────────────
    st.markdown(
        f'<div style="margin-top:12px;margin-bottom:24px">'
        f'<div style="font-size:0.72rem;color:{ACCENT};font-weight:700;letter-spacing:0.15em;'
        f'text-transform:uppercase;margin-bottom:6px">Vision COMEX</div>'
        f'<div style="font-size:1.85rem;font-weight:800;color:#0F172A;margin-bottom:4px">'
        f'Priorisation des actions CRM</div>'
        f'<div style="font-size:0.9rem;color:#64748B">'
        f'Segmentation prédictive du portefeuille et ROI par scénario · XGBoost champion</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Prédictions XGBoost sur les 10k clients
    _models_bi = load_models()
    _has_xgb = "XGBoost" in _models_bi
    if _has_xgb:
        _X_all = df_raw.drop(columns=["churn", "customer_id"], errors="ignore")
        _proba_all = predict_proba_positive(_models_bi["XGBoost"], _X_all)
        _df_bi = df_raw.copy()
        _df_bi["churn_proba"]     = _proba_all
        _df_bi["expected_loss"]   = _df_bi["total_revenue"] * _df_bi["churn_proba"]
        _df_bi["segment"] = pd.cut(
            _proba_all,
            bins=[-0.001, 0.25, 0.50, 0.75, 1.0],
            labels=["FAIBLE", "MOYEN", "HAUT", "CRITIQUE"],
        ).astype(str)
    else:
        _df_bi = None

    n_critique  = int((_df_bi["segment"] == "CRITIQUE").sum()) if _has_xgb else 486
    rev_at_risk = _df_bi["expected_loss"].sum() if _has_xgb else 3_738_000
    xgb_prec    = _XGB_M.get("precision", 0.372)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("⚠", "Clients CRITIQUE",
                    f"{n_critique:,}", "proba > 0.75",
                    color=DANGER), unsafe_allow_html=True)
    k2.markdown(kpi("$", "Revenu à risque total",
                    f"{rev_at_risk/1e6:.2f} M€", "expected loss (proba × valeur)",
                    color=WARNING), unsafe_allow_html=True)
    k3.markdown(kpi("▲", "ROI Pilote (Scén. C)",
                    "938%", "top 10% expected loss",
                    color=SUCCESS, trend="✓ recommandé COMEX"),
                unsafe_allow_html=True)
    k4.markdown(kpi("◎", "Précision XGBoost",
                    f"{xgb_prec:.1%}", "champion Precision v2",
                    color=ACCENT), unsafe_allow_html=True)

    if not _has_xgb:
        st.info("Modèle XGBoost.pkl introuvable — les chiffres affichés sont les valeurs de référence du notebook 08.")

    # ── Section 2 · Segmentation 4 zones ─────────────────────────────────────
    section("🎯 SEGMENTATION PRÉDICTIVE DU PORTEFEUILLE")

    SEG_COLORS = {
        "CRITIQUE": DANGER, "HAUT": WARNING,
        "MOYEN":    "#F59E0B", "FAIBLE": SUCCESS,
    }
    seg_order = ["CRITIQUE", "HAUT", "MOYEN", "FAIBLE"]

    if _has_xgb:
        gb = _df_bi.groupby("segment", observed=True)
        agg_bi = pd.DataFrame({
            "n_clients":       gb.size(),
            "revenu_a_risque": gb["expected_loss"].sum(),
            "revenu_moyen":    gb["total_revenue"].mean(),
            "proba_moyenne":   gb["churn_proba"].mean(),
        }).reindex(seg_order)
    else:
        agg_bi = pd.DataFrame({
            "n_clients":       [486, 2960, 675, 5879],
            "revenu_a_risque": [221983, 1808791, 202738, 1504837],
            "revenu_moyen":    [561.83, 946.29, 942.43, 1166.86],
            "proba_moyenne":   [0.810, 0.650, 0.310, 0.220],
        }, index=seg_order)

    # ROI segment-level : hypothèse uniforme (30% succès, 50€/client) — cohérente notebook Section 1
    _UNIFORM_COST    = 50
    _UNIFORM_SUCCESS = 0.30
    agg_bi["cout"]         = agg_bi["n_clients"] * _UNIFORM_COST
    agg_bi["revenu_sauve"] = agg_bi["revenu_a_risque"] * _UNIFORM_SUCCESS
    agg_bi["roi_pct"]      = (agg_bi["revenu_sauve"] - agg_bi["cout"]) / agg_bi["cout"] * 100

    # Playbook différencié par segment (utilisé dans Section 4 scénarios)
    COST_MAP = {"CRITIQUE": 50, "HAUT": 20, "MOYEN": 5, "FAIBLE": 1}
    SUCC_MAP = {"CRITIQUE": 0.40, "HAUT": 0.25, "MOYEN": 0.10, "FAIBLE": 0.05}

    col_bar, col_tbl = st.columns([1.4, 1])

    with col_bar:
        fig_seg = make_subplots(rows=1, cols=2, subplot_titles=(
            "Clients par segment", "Revenu à risque (k€)"
        ))
        fig_seg.update_annotations(font_size=11, font_color="#64748B")

        fig_seg.add_trace(go.Bar(
            x=agg_bi.index, y=agg_bi["n_clients"],
            marker_color=[SEG_COLORS[s] for s in agg_bi.index],
            text=agg_bi["n_clients"].astype(int),
            textposition="outside",
            textfont=dict(color="#0F172A", family="JetBrains Mono", size=11),
            showlegend=False,
        ), row=1, col=1)
        fig_seg.add_trace(go.Bar(
            x=agg_bi.index, y=agg_bi["revenu_a_risque"] / 1000,
            marker_color=[SEG_COLORS[s] for s in agg_bi.index],
            text=[f"{v/1000:.0f}k€" for v in agg_bi["revenu_a_risque"]],
            textposition="outside",
            textfont=dict(color="#0F172A", family="JetBrains Mono", size=11),
            showlegend=False,
        ), row=1, col=2)
        fig_seg.update_xaxes(gridcolor=GRID_COLOR)
        fig_seg.update_yaxes(gridcolor=GRID_COLOR)
        fig_seg.update_layout(**PLOTLY, height=380, bargap=0.35)
        st.plotly_chart(fig_seg, use_container_width=True)

    with col_tbl:
        for seg in seg_order:
            row = agg_bi.loc[seg]
            col = SEG_COLORS[seg]
            st.markdown(
                f'<div style="background:#F4F6F8;border-left:3px solid {col};'
                f'border-radius:0 10px 10px 0;padding:10px 14px;margin-bottom:8px">'
                f'<div style="display:flex;justify-content:space-between;align-items:center">'
                f'<span style="color:{col};font-weight:700;font-size:0.85rem">{seg}</span>'
                f'<span style="color:#64748B;font-size:0.72rem;font-family:JetBrains Mono">'
                f'{int(row["n_clients"]):,} clients</span></div>'
                f'<div style="display:flex;justify-content:space-between;margin-top:4px">'
                f'<span style="color:#64748B;font-size:0.72rem">Revenu à risque</span>'
                f'<span style="color:#E5E7EB;font-size:0.78rem;font-family:JetBrains Mono">'
                f'{row["revenu_a_risque"]/1000:.0f} k€</span></div>'
                f'<div style="display:flex;justify-content:space-between">'
                f'<span style="color:#64748B;font-size:0.72rem">ROI campagne</span>'
                f'<span style="color:{col};font-size:0.78rem;font-family:JetBrains Mono;font-weight:600">'
                f'{row["roi_pct"]:.0f}%</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Section 3 · Portrait-robot ────────────────────────────────────────────
    section("🔍 ANATOMIE D'UN CLIENT À HAUT RISQUE")

    if _has_xgb:
        _cols_prof = ["csat_score", "payment_failures", "tenure_months",
                      "monthly_logins", "avg_session_time", "total_revenue"]
        _crit_row = _df_bi[_df_bi["segment"] == "CRITIQUE"][_cols_prof].mean()
        _faib_row = _df_bi[_df_bi["segment"] == "FAIBLE"][_cols_prof].mean()
    else:
        _crit_row = pd.Series({
            "csat_score": 2.70, "payment_failures": 1.09, "tenure_months": 16.71,
            "monthly_logins": 13.0, "avg_session_time": 15.56, "total_revenue": 561.83,
        })
        _faib_row = pd.Series({
            "csat_score": 3.81, "payment_failures": 0.33, "tenure_months": 33.26,
            "monthly_logins": 21.7, "avg_session_time": 15.26, "total_revenue": 1166.86,
        })

    col_rad, col_ins = st.columns([1.1, 1])

    with col_rad:
        radar_labels_bi = ["CSAT", "Pmt Failures", "Tenure",
                           "Logins", "Session time", "Revenue"]
        _max = pd.concat([_crit_row, _faib_row], axis=1).max(axis=1).replace(0, 1)
        _crit_norm = (_crit_row / _max).tolist()
        _faib_norm = (_faib_row / _max).tolist()

        fig_rob = go.Figure()
        fig_rob.add_trace(go.Scatterpolar(
            r=_faib_norm + [_faib_norm[0]],
            theta=radar_labels_bi + [radar_labels_bi[0]],
            fill="toself",
            fillcolor=hex_alpha(SUCCESS, "18"),
            line=dict(color=SUCCESS, width=2),
            name="FAIBLE (moy.)",
        ))
        fig_rob.add_trace(go.Scatterpolar(
            r=_crit_norm + [_crit_norm[0]],
            theta=radar_labels_bi + [radar_labels_bi[0]],
            fill="toself",
            fillcolor=hex_alpha(DANGER, "22"),
            line=dict(color=DANGER, width=2.5),
            name="CRITIQUE (moy.)",
        ))
        fig_rob.update_layout(
            **PLOTLY, height=420,
            polar=dict(
                bgcolor="#FFFFFF",
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="#F0F2F5",
                                tickfont=dict(size=8, color="#64748B")),
                angularaxis=dict(gridcolor="#F0F2F5",
                                 tickfont=dict(size=10, color="#64748B")),
            ),
            legend=dict(x=0.75, y=1.10, font=dict(size=10)),
            title=dict(text="Profil moyen normalisé", font=dict(size=13, color="#0F172A"), x=0),
        )
        st.plotly_chart(fig_rob, use_container_width=True)

    with col_ins:
        insights = [
            ("🎂", "Jeune", f"{_crit_row['tenure_months']:.0f} mois vs {_faib_row['tenure_months']:.0f} mois", DANGER),
            ("😞", "Insatisfait", f"CSAT {_crit_row['csat_score']:.1f}/5 vs {_faib_row['csat_score']:.1f}/5", WARNING),
            ("💳", "Payment failures",
             f"+{(_crit_row['payment_failures']/max(_faib_row['payment_failures'], 0.01)-1)*100:.0f}% vs FAIBLE", DANGER),
            ("🎯", "Profil produit/facturation",
             "Pas grand-compte — 562 € revenu moyen unitaire", ACCENT),
        ]
        for icon, title, val, col in insights:
            st.markdown(
                f'<div style="background:#F4F6F8;border:1px solid #E5E7EB;border-radius:12px;'
                f'padding:14px 18px;margin-bottom:10px;border-left:3px solid {col}">'
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">'
                f'<span style="font-size:1.3rem">{icon}</span>'
                f'<span style="color:#0F172A;font-weight:700;font-size:0.9rem">{title}</span></div>'
                f'<div style="color:#64748B;font-size:0.82rem;padding-left:34px">{val}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Section 4 · Simulateur ROI ────────────────────────────────────────────
    section("💰 3 SCÉNARIOS STRATÉGIQUES QUANTIFIÉS")

    if _has_xgb:
        _agg = agg_bi
        # Scénarios A et B : coûts et succès différenciés (playbook segment)
        _diff_cost    = _agg["n_clients"] * pd.Series(COST_MAP)
        _diff_saved   = _agg["revenu_a_risque"] * pd.Series(SUCC_MAP)

        A_clients = int(_agg.loc[["CRITIQUE", "HAUT"], "n_clients"].sum())
        A_cout    = int(_diff_cost.loc[["CRITIQUE", "HAUT"]].sum())
        A_rev     = int(_diff_saved.loc[["CRITIQUE", "HAUT"]].sum())
        A_roi     = round((A_rev - A_cout) / max(A_cout, 1) * 100, 0)

        B_clients = int(_agg.loc["CRITIQUE", "n_clients"])
        B_cout    = int(_diff_cost.loc["CRITIQUE"])
        B_rev     = int(_diff_saved.loc["CRITIQUE"])
        B_roi     = round((B_rev - B_cout) / max(B_cout, 1) * 100, 0)

        top10 = _df_bi.nlargest(int(len(_df_bi) * 0.10), "expected_loss")
        C_clients = len(top10)
        C_cout    = C_clients * 50
        C_rev     = int((top10["expected_loss"] * 0.35).sum())
        C_roi     = round((C_rev - C_cout) / max(C_cout, 1) * 100, 0)
    else:
        A_clients, A_cout, A_rev, A_roi = 3446, 83500, 540991, 548
        B_clients, B_cout, B_rev, B_roi = 486, 24300, 88793, 265
        C_clients, C_cout, C_rev, C_roi = 1000, 50000, 519005, 938

    scenarios = [
        ("A", "Rétention agressive", "CRITIQUE + HAUT",
         A_clients, A_cout, A_rev, A_roi, "⭐⭐⭐ Post-pilote", WARNING, False),
        ("B", "Rétention équilibrée", "CRITIQUE uniquement",
         B_clients, B_cout, B_rev, B_roi, "⭐⭐ Complémentaire", DANGER, False),
        ("C", "Rétention chirurgicale", "Top 10 % expected loss",
         C_clients, C_cout, C_rev, C_roi, "⭐⭐⭐⭐⭐ Pilote 3 mois", SUCCESS, True),
    ]

    cA, cB, cC = st.columns(3)
    for col, (letter, name, scope, n, cost, rev, roi, reco, badge_col, highlight) in zip(
        [cA, cB, cC], scenarios
    ):
        if highlight:
            card_border = f"2px solid {ACCENT}"
            card_bg     = "#FFFFFF"
            card_shadow = f"box-shadow:0 8px 24px {hex_alpha(ACCENT, '2A')}, 0 0 0 4px {hex_alpha(ACCENT, '11')};"
        else:
            card_border = "1px solid #E5E7EB"
            card_bg     = "#FFFFFF"
            card_shadow = "box-shadow:0 1px 2px rgba(15,23,42,0.04);"
        badge_html = (
            f'<span style="background:{hex_alpha(ACCENT, "18")};color:{ACCENT};'
            f'padding:4px 10px;border-radius:999px;font-size:0.68rem;font-weight:700;'
            f'letter-spacing:0.06em">⭐ RECOMMANDÉ</span>'
            if highlight else ""
        )
        col.markdown(
            f'<div style="border:{card_border};background:{card_bg};border-radius:12px;'
            f'padding:22px 24px;{card_shadow}">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px">'
            f'<div><span style="color:{badge_col};font-weight:800;font-size:1.4rem">Scénario {letter}</span>'
            f'<div style="color:#0F172A;font-size:0.95rem;font-weight:600;margin-top:2px">{name}</div>'
            f'<div style="color:#64748B;font-size:0.72rem;margin-top:2px">{scope}</div></div>'
            f'{badge_html}'
            f'</div>'
            f'<div style="margin-top:14px;padding-top:12px;border-top:1px solid #F0F2F5">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#64748B;margin-bottom:6px">'
            f'<span>Clients ciblés</span><span style="color:#0F172A;font-family:JetBrains Mono;font-weight:600">{n:,}</span></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#64748B;margin-bottom:6px">'
            f'<span>Coût campagne</span><span style="color:#0F172A;font-family:JetBrains Mono;font-weight:600">{cost/1000:.0f} k€</span></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#64748B;margin-bottom:6px">'
            f'<span>Revenu sauvé</span><span style="color:{SUCCESS};font-family:JetBrains Mono;font-weight:600">{rev/1000:.0f} k€</span></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.95rem;padding-top:8px;border-top:1px solid #F0F2F5">'
            f'<span style="color:#0F172A;font-weight:600">ROI net</span>'
            f'<span style="color:{ACCENT if highlight else badge_col};font-family:JetBrains Mono;font-weight:800;font-size:1.15rem">{roi:.0f}%</span></div>'
            f'</div>'
            f'<div style="margin-top:12px;padding-top:12px;border-top:1px solid #F0F2F5;color:#64748B;font-size:0.72rem">'
            f'{reco}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Section 5 · Playbook & Export ────────────────────────────────────────
    section("📋 PLAYBOOK OPÉRATIONNEL — ACTIONS PAR SEGMENT")

    playbook = pd.DataFrame([
        {"Priorité": "P1", "Segment": "CRITIQUE",
         "Action": "Appel commercial + offre personnalisée",
         "Coût/client": "50 €", "Taux succès": "40 %", "Timing": "48 h"},
        {"Priorité": "P2", "Segment": "HAUT",
         "Action": "Email personnalisé + suivi CSAT hebdo",
         "Coût/client": "20 €", "Taux succès": "25 %", "Timing": "1 semaine"},
        {"Priorité": "P3", "Segment": "MOYEN",
         "Action": "Contenu à valeur ajoutée + check-in mensuel",
         "Coût/client": "5 €",  "Taux succès": "10 %", "Timing": "1 mois"},
        {"Priorité": "P4", "Segment": "FAIBLE",
         "Action": "Newsletter + programme fidélité",
         "Coût/client": "1 €",  "Taux succès": "5 %",  "Timing": "Trimestriel"},
    ])

    _prio_colors = {"P1": DANGER, "P2": WARNING, "P3": "#F59E0B", "P4": SUCCESS}

    def _color_prio(v):
        return f"background-color:{_prio_colors.get(v, '#F4F6F8')}22;color:{_prio_colors.get(v, '#0F172A')};font-weight:700"

    styled_pb = (
        playbook.style
            .map(_color_prio, subset=["Priorité"])
            .set_table_styles([
                {"selector": "th", "props": [("background-color", "#FFFFFF"),
                                             ("color", "#0F172A"),
                                             ("font-family", "Inter"),
                                             ("font-size", "0.75rem"),
                                             ("text-transform", "uppercase"),
                                             ("letter-spacing", "0.05em")]},
                {"selector": "td", "props": [("background-color", "#F4F6F8"),
                                             ("color", "#E5E7EB"),
                                             ("font-family", "Inter"),
                                             ("font-size", "0.85rem")]},
            ])
    )
    st.dataframe(styled_pb, use_container_width=True, hide_index=True)

    # Export CSV
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    _csv_path = ROOT / "reports" / "segmentation_clients_v2.csv"
    if _has_xgb:
        _export_df = _df_bi[["customer_id", "customer_segment", "total_revenue",
                             "churn_proba", "segment", "expected_loss"]].copy()
        _export_df = _export_df.rename(columns={"segment": "risk_segment"})
        _export_df = _export_df.sort_values("expected_loss", ascending=False)
        _csv_bytes = _export_df.to_csv(index=False).encode("utf-8")
    elif _csv_path.exists():
        _csv_bytes = _csv_path.read_bytes()
    else:
        _csv_bytes = b"customer_id,risk_segment,expected_loss\n"

    st.download_button(
        label="📥  Exporter la segmentation complète (CSV · 10 000 clients)",
        data=_csv_bytes,
        file_name="segmentation_clients_v2.csv",
        mime="text/csv",
        use_container_width=True,
    )
