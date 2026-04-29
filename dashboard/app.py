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
    background: #0E1117;
    color: #F1F5F9;
}

/* Hide Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.stDeployButton { display: none; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #0E1117; }
::-webkit-scrollbar-thumb { background: #2D3139; border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: #00D9FF44; }

/* ══════════════════════════════════════════════════════════
   SIDEBAR — PREMIUM NAVIGATION
══════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: #0A0D12 !important;
    border-right: 1px solid #1E2330 !important;
    padding: 0 !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 0 !important;
}
[data-testid="stSidebar"] * {
    color: #9CA3AF !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F1F5F9 !important;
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
    color: #9CA3AF !important;
    border: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1A1D23 !important;
    color: #F1F5F9 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] + label,
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(135deg, #00D9FF11, #00D9FF22) !important;
    color: #00D9FF !important;
    border-left: 2px solid #00D9FF !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [data-baseweb="radio"] {
    display: none !important;
}

/* ── Sidebar slider ── */
[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {
    background: #00D9FF !important;
    border: 2px solid #00D9FF !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stSliderTrackFill"] {
    background: #00D9FF !important;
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
    background: #1A1D23;
    border: 1px solid #2D3139;
    border-radius: 16px;
    padding: 22px 20px;
    position: relative;
    overflow: hidden;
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
    background: var(--accent, #00D9FF);
    opacity: 0;
    transition: opacity 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 40px rgba(0,0,0,0.4), 0 0 0 1px #2D3139;
    border-color: #3D4149;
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
    color: #6B7280;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.03em;
    margin-bottom: 6px;
    font-variant-numeric: tabular-nums;
}
.kpi-sub {
    font-size: 0.75rem;
    font-weight: 400;
    color: #6B7280;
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
.risk-low    { background: #022C22; color: #10B981; border: 1px solid #064E3B; }
.risk-medium { background: #1C1407; color: #F59E0B; border: 1px solid #78350F; }
.risk-high   { background: #1F0808; color: #EF4444; border: 1px solid #7F1D1D; }

/* ══════════════════════════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════════════════════════ */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 16px 0;
    padding-bottom: 12px;
    border-bottom: 1px solid #1E2330;
}
.section-header-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #00D9FF;
    box-shadow: 0 0 8px #00D9FF88;
    flex-shrink: 0;
}
.section-header-text {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #9CA3AF;
}

/* ══════════════════════════════════════════════════════════
   TABS — PREMIUM PILL STYLE
══════════════════════════════════════════════════════════ */
[data-testid="stTabs"] {
    background: transparent !important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #1A1D23 !important;
    border: 1px solid #2D3139 !important;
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
    color: #6B7280 !important;
    border: none !important;
    transition: all 0.15s ease !important;
}
[data-testid="stTabs"] [data-baseweb="tab"]:hover {
    background: #252830 !important;
    color: #9CA3AF !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, #00D9FF18, #00D9FF28) !important;
    color: #00D9FF !important;
    font-weight: 600 !important;
    box-shadow: inset 0 0 0 1px #00D9FF44 !important;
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
    background: #00D9FF !important;
    border: 2px solid #0E1117 !important;
    box-shadow: 0 0 0 3px #00D9FF44 !important;
    width: 18px !important; height: 18px !important;
}
[data-testid="stSlider"] [data-testid="stSliderTrackFill"] {
    background: linear-gradient(90deg, #00D9FF88, #00D9FF) !important;
}
[data-testid="stSlider"] [data-testid="stSliderTrack"] {
    background: #2D3139 !important;
}

.stSelectbox [data-baseweb="select"] {
    background: #1A1D23 !important;
    border-color: #2D3139 !important;
    border-radius: 8px !important;
}
.stSelectbox [data-baseweb="select"]:hover {
    border-color: #00D9FF44 !important;
}
.stSelectbox [data-baseweb="select"] * {
    background: #1A1D23 !important;
    color: #F1F5F9 !important;
}

[data-testid="stForm"] {
    background: #1A1D23 !important;
    border: 1px solid #2D3139 !important;
    border-radius: 16px !important;
    padding: 24px !important;
}

/* ── Submit button ── */
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #00D9FF, #0099BB) !important;
    color: #0E1117 !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 32px !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px #00D9FF44 !important;
}
[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 30px #00D9FF66 !important;
}

/* ══════════════════════════════════════════════════════════
   INFO / WARNING / SUCCESS BOXES
══════════════════════════════════════════════════════════ */
[data-testid="stInfo"] {
    background: #0D1F2B !important;
    border-left: 3px solid #00D9FF !important;
    border-radius: 0 10px 10px 0 !important;
    color: #9CA3AF !important;
}
[data-testid="stSuccess"] {
    background: #022C22 !important;
    border-left: 3px solid #10B981 !important;
    border-radius: 0 10px 10px 0 !important;
}
[data-testid="stWarning"] {
    background: #1C1407 !important;
    border-left: 3px solid #F59E0B !important;
    border-radius: 0 10px 10px 0 !important;
}

/* ══════════════════════════════════════════════════════════
   DATAFRAME / TABLE
══════════════════════════════════════════════════════════ */
[data-testid="stDataFrame"] {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid #2D3139 !important;
}
[data-testid="stDataFrame"] iframe {
    border-radius: 12px !important;
}

/* ══════════════════════════════════════════════════════════
   EXPANDER
══════════════════════════════════════════════════════════ */
[data-testid="stExpander"] {
    background: #1A1D23 !important;
    border: 1px solid #2D3139 !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary {
    color: #9CA3AF !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
}

/* ══════════════════════════════════════════════════════════
   METRIC WIDGET OVERRIDE
══════════════════════════════════════════════════════════ */
[data-testid="stMetric"] {
    background: #1A1D23 !important;
    border: 1px solid #2D3139 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="stMetricValue"] {
    color: #F1F5F9 !important;
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
}
[data-testid="stMetricLabel"] {
    color: #6B7280 !important;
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
        #0A1628 0%, #0E1A2E 30%, #121825 60%, #0E1117 100%);
    border-bottom: 1px solid #1E2330;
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
    background: radial-gradient(circle, #00D9FF0A 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #00D9FF;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.hero-eyebrow::before {
    content: '';
    display: inline-block;
    width: 16px; height: 1px;
    background: #00D9FF;
}
.hero-title {
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    color: #F1F5F9;
    line-height: 1.1;
    margin: 0 0 8px;
}
.hero-title span { color: #00D9FF; }
.hero-sub {
    font-size: 0.85rem;
    color: #6B7280;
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
    background: #1A1D23;
    border: 1px solid #2D3139;
    border-radius: 12px;
    padding: 14px 16px;
    cursor: pointer;
    transition: all 0.15s ease;
    position: relative;
}
.model-card.active {
    border-color: #00D9FF;
    background: #0D1F2B;
    box-shadow: 0 0 0 1px #00D9FF22, 0 4px 20px #00000040;
}
.model-card.active::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: #00D9FF;
    border-radius: 12px 12px 0 0;
}
.model-card-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 2px;
}
.model-card-sub {
    font-size: 0.72rem;
    color: #6B7280;
    line-height: 1.4;
}
.model-card-metric {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #00D9FF;
    font-weight: 500;
    margin-top: 8px;
}

/* ── Stat pill ── */
.stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #252830;
    border: 1px solid #2D3139;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.75rem;
    font-weight: 500;
    color: #9CA3AF;
    font-variant-numeric: tabular-nums;
}
.stat-pill strong { color: #F1F5F9; }

/* ── Prediction result card ── */
.pred-card {
    background: #1A1D23;
    border: 1px solid #2D3139;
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
    color: #6B7280;
    margin-top: 4px;
}

/* ── Comparison card ── */
.compare-card {
    background: #1A1D23;
    border: 1px solid #2D3139;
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
    border-bottom: 1px solid #252830;
}
.compare-card-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: #F1F5F9;
}
.compare-metric-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #1A1D23;
    font-size: 0.78rem;
}
.compare-metric-row:last-child { border-bottom: none; }
.compare-metric-label { color: #6B7280; }
.compare-metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: #F1F5F9;
}

/* ── Sidebar nav label ── */
.nav-section {
    font-size: 0.62rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #374151 !important;
    padding: 16px 16px 6px;
}

/* ── Progress bar ── */
.prog-bar-track {
    background: #252830;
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
hr { border: none; border-top: 1px solid #1E2330 !important; margin: 24px 0 !important; }

/* ── Caption ── */
.stCaption { color: #4B5563 !important; font-size: 0.73rem !important; }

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
    0%, 100% { box-shadow: 0 0 8px #00D9FF44; }
    50%       { box-shadow: 0 0 20px #00D9FF88; }
}
.glow-pulse { animation: glow 2.5s ease-in-out infinite; }
</style>
""", unsafe_allow_html=True)

# ── Plotly template ────────────────────────────────────────────────────────────
PLOTLY = dict(
    template="plotly_dark",
    paper_bgcolor="#1A1D23",
    plot_bgcolor="#1A1D23",
    font=dict(family="Inter", color="#9CA3AF", size=12),
    margin=dict(l=12, r=12, t=36, b=12),
)
GRID_COLOR = "#1E2330"
ACCENT     = "#00D9FF"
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
    "LightGBM":          ACCENT,
    "Random Forest":     SUCCESS,
    "LogReg (baseline)": "#818CF8",
    "MLP":               "#F472B6",
}

ALL_MODELS = ["LightGBM", "Random Forest", "LogReg (baseline)", "MLP"]

# Clé pour OPTIMAL_THRESHOLDS (JSON sans espace)
MODEL_THRESH_KEY = {
    "LightGBM":          "LightGBM",
    "Random Forest":     "RandomForest",
    "LogReg (baseline)": "LogisticRegression",
    "MLP":               "MLP",
}

MODEL_INFO = {
    "LightGBM": {
        "tag":  "Gradient Boosting",
        "desc": "Meilleur recall (77%). Idéal pour les campagnes CRM à budget limité — chaque alerte est justifiée.",
        "icon": "⚡",
    },
    "Random Forest": {
        "tag":  "Ensemble + Feature Engineering",
        "desc": "Meilleur F1 (0.405) avec 7 features dérivées. Programme rétention large — capture 59% des churners.",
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
}

# ── Strategy config ────────────────────────────────────────────────────────────
STRATEGIES = {
    "⚖️  LightGBM — F1 Balanced": {
        "model_key": "LightGBM",
        "headline":  "Precision-Recall equilibrium",
        "desc":      "Best for budget-constrained CRM campaigns. Every alert is justified.",
        "metrics":   "PR-AUC 0.306 · F1 0.381 · Recall 0.775",
        "badge_color": ACCENT,
    },
    "🎯  Random Forest — Recall First": {
        "model_key": "Random Forest",
        "headline":  "Maximum churn detection",
        "desc":      "Catches 59% of churners. Best for broad retention programs.",
        "metrics":   "PR-AUC 0.331 · F1 0.405 · Recall 0.593",
        "badge_color": SUCCESS,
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
    models = {}
    for name, fname in [
        ("LightGBM",          "LightGBM.pkl"),
        ("Random Forest",     "RandomForest.pkl"),
        ("LogReg (baseline)", "LogisticRegression.pkl"),
        ("MLP",               "MLP.pkl"),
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
    colors = [DANGER if v > 0 else "#818CF8" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.4f}" for v in vals],
        textposition="outside",
        textfont=dict(size=10, family="JetBrains Mono", color="#6B7280"),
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
            font=dict(size=13, color="#F1F5F9"), x=0,
        ),
        xaxis=dict(title="SHAP value", gridcolor=GRID_COLOR, zeroline=True,
                   zerolinecolor="#3D4149", zerolinewidth=1),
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
        '<div style="padding:20px 16px 16px;border-bottom:1px solid #1E2330">'
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:2px">'
        '<div style="width:28px;height:28px;background:linear-gradient(135deg,#00D9FF,#0099BB);'
        'border-radius:8px;display:flex;align-items:center;justify-content:center;'
        'font-size:14px;font-weight:900;color:#0E1117">◈</div>'
        '<div>'
        '<div style="font-size:0.9rem;font-weight:700;color:#F1F5F9">Churn Intelligence</div>'
        '<div style="font-size:0.62rem;color:#374151;font-weight:500;letter-spacing:0.06em">AI PLATFORM · EFREI M1</div>'
        '</div></div></div>',
        unsafe_allow_html=True,
    )

    # ── Stratégie business ────────────────────────────────────────────────────
    st.markdown('<div class="nav-section">Stratégie</div>', unsafe_allow_html=True)
    strategy_key = st.radio(
        "strategy",
        options=list(STRATEGIES.keys()),
        index=0,
        label_visibility="collapsed",
    )
    cfg = STRATEGIES[strategy_key]

    st.markdown(
        f'<div style="margin:6px 0 0;padding:10px 12px;background:#0D1F2B;'
        f'border-left:3px solid {cfg["badge_color"]};border-radius:0 8px 8px 0">'
        f'<div style="font-size:0.68rem;font-weight:700;color:{cfg["badge_color"]};'
        f'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:3px">{cfg["headline"]}</div>'
        f'<div style="font-size:0.71rem;color:#6B7280;line-height:1.5">{cfg["desc"]}</div>'
        f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.62rem;'
        f'color:{cfg["badge_color"]};margin-top:6px;opacity:0.75">{cfg["metrics"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Sélection modèle (4 modèles) ─────────────────────────────────────────
    st.markdown('<div class="nav-section" style="margin-top:14px">Modèle actif</div>',
                unsafe_allow_html=True)

    # Défaut basé sur la stratégie, se réinitialise si la stratégie change
    _strat_default_model = cfg["model_key"]
    _default_idx = ALL_MODELS.index(_strat_default_model) if _strat_default_model in ALL_MODELS else 0
    selected_model = st.selectbox(
        "model_select",
        options=ALL_MODELS,
        index=_default_idx,
        label_visibility="collapsed",
        key=f"model__{strategy_key}",   # reset quand stratégie change
    )

    # Contexte du modèle sélectionné
    _mc = MODEL_INFO[selected_model]
    _mc_color = MODEL_COLORS[selected_model]
    st.markdown(
        f'<div style="margin:6px 0 0;padding:10px 12px;background:#131720;'
        f'border:1px solid {hex_alpha(_mc_color,"30")};border-radius:8px">'
        f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px">'
        f'<span style="font-size:0.85rem">{_mc["icon"]}</span>'
        f'<span style="font-size:0.68rem;font-weight:700;color:{_mc_color}">{_mc["tag"]}</span>'
        f'</div>'
        f'<div style="font-size:0.71rem;color:#6B7280;line-height:1.5">{_mc["desc"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Seuil de décision ─────────────────────────────────────────────────────
    st.markdown('<div class="nav-section" style="margin-top:14px">Seuil de décision</div>',
                unsafe_allow_html=True)
    _thresh_key = MODEL_THRESH_KEY.get(selected_model, selected_model)
    _default_t  = OPTIMAL_THRESHOLDS.get(_thresh_key, 0.50)
    threshold = st.slider(
        "Threshold", 0.10, 0.90, _default_t, 0.01,
        help=f"Seuil optimal F1 pour {selected_model} : {_default_t:.2f}",
        label_visibility="collapsed",
        key=f"thresh__{selected_model}",   # reset quand modèle change
    )
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;'
        f'font-family:JetBrains Mono,monospace;font-size:0.7rem;'
        f'color:{_mc_color};margin-top:-6px;padding:0 2px">'
        f'<span>cut-off = {threshold:.2f}</span>'
        f'<span style="color:#374151">optimal = {_default_t:.2f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Infos projet ──────────────────────────────────────────────────────────
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown(
        '<div style="padding:0 4px;font-size:0.69rem;color:#374151;line-height:1.9">'
        '<div style="display:grid;grid-template-columns:auto 1fr;gap:2px 10px">'
        '<span style="color:#4B5563">◦</span><span>EFREI M1 Data Engineering</span>'
        '<span style="color:#4B5563">◦</span><span>RNCP40875 — Bloc 2</span>'
        '<span style="color:#4B5563">◦</span><span>10 000 clients SaaS (Kaggle)</span>'
        '<span style="color:#4B5563">◦</span><span>LogReg · RF+FE · LGBM · MLP</span>'
        '<span style="color:#4B5563">◦</span><span>SHAP TreeExplainer · PR-AUC</span>'
        '</div></div>',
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
        <span class="hero-badge" style="color:#6B7280;border-color:#2D3139;background:#1A1D23">
            threshold = {threshold:.2f}
        </span>
        <span class="hero-badge" style="color:#6B7280;border-color:#2D3139;background:#1A1D23">
            {churn_rate:.1%} churn rate
        </span>
        <span class="hero-badge" style="color:#6B7280;border-color:#2D3139;background:#1A1D23">
            ${rev_risk:,.0f} at risk
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_overview, tab_predict, tab_compare, tab_simulate = st.tabs([
    "  Overview  ",
    "  Score Client  ",
    "  Model Comparison  ",
    "  Simulation  ",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:

    # ── KPI row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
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
                    color="#818CF8"), unsafe_allow_html=True)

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

        fig.add_vline(x=churn_rate, line_dash="dot", line_color="#3D4149",
                      annotation_text=f"avg {churn_rate:.1%}",
                      annotation_font_size=10, annotation_font_color="#6B7280")
        fig.update_layout(
            **PLOTLY,
            title=dict(text="Churn Rate by Segment", font=dict(size=13, color="#F1F5F9"), x=0),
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
                        line=dict(color="#0E1117", width=3)),
            textinfo="label+percent",
            textfont=dict(size=11, family="Inter"),
            hovertemplate="<b>%{label}</b><br>Churn rate: %{value:.1%}<extra></extra>",
        ))
        fig.add_annotation(
            text=f"<b>{ct['rate'].max():.0%}</b><br><span style='font-size:10'>max</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#F1F5F9", family="Inter"),
        )
        fig.update_layout(
            **PLOTLY,
            title=dict(text="Churn by Contract Type", font=dict(size=13, color="#F1F5F9"), x=0),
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
            title=dict(text="CSAT Score Distribution", font=dict(size=13, color="#F1F5F9"), x=0),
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
                       font=dict(size=13, color="#F1F5F9"), x=0),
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
            title=dict(text="Revenue at Risk ($K)", font=dict(size=13, color="#F1F5F9"), x=0),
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
            (m2, "roc_auc",   "ROC-AUC",   "◎", "#818CF8"),
            (m3, "recall",    "Recall",    "◎", SUCCESS),
            (m4, "f1",        "F1 Score",  "◎", WARNING),
            (m5, "precision", "Precision", "◎", "#F472B6"),
            (m6, "accuracy",  "Accuracy",  "◎", hex_alpha(ACCENT, "99")),
        ]:
            col.markdown(
                kpi(icon, label, f"{m.get(metric, 0):.3f}", "test set · 2,000 obs", color),
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SCORE CLIENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    section("CLIENT RISK ASSESSMENT")

    with st.form("score_form"):
        st.markdown(
            '<div style="margin-bottom:20px">'
            '<div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;'
            'letter-spacing:0.1em;color:#6B7280;margin-bottom:4px">Customer Profile</div>'
            '<div style="font-size:0.8rem;color:#4B5563">'
            'Adjust the signals below to score a customer\'s churn risk in real-time.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # ── Top signals (SHAP-informed) ──
        st.markdown(
            f'<div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;'
            f'letter-spacing:0.1em;color:{ACCENT};margin-bottom:12px;'
            f'padding:8px 12px;background:#0D1F2B;border-radius:8px;'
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
                f'<div style="margin-top:10px;font-size:0.72rem;color:#6B7280">threshold = {threshold:.2f}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            r3.markdown(
                f'<div class="pred-card">'
                f'<div class="pred-label">Model</div>'
                f'<div style="font-size:1.1rem;font-weight:800;color:#F1F5F9;margin:10px 0;line-height:1.2">{selected_model}</div>'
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
                    number={"suffix": "%", "font": {"size": 30, "color": "#F1F5F9",
                                                    "family": "Inter"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#3D4149",
                                 "tickfont": {"size": 9, "color": "#6B7280"}},
                        "bar":  {"color": bar_color, "thickness": 0.18},
                        "bgcolor": "#252830",
                        "steps": [
                            {"range": [0,  threshold * 60], "color": "#022C22"},
                            {"range": [threshold * 60, threshold * 100], "color": "#1C1407"},
                            {"range": [threshold * 100, 100], "color": "#1F0808"},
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
                        '<div style="font-size:0.72rem;color:#4B5563;text-align:center;'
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
                    f'<div style="background:#1F0808;border:1px solid #7F1D1D;border-radius:12px;padding:16px 20px">'
                    f'<div style="color:{DANGER};font-weight:700;font-size:0.85rem;margin-bottom:8px">⚠ High Churn Risk — Recommended Actions</div>'
                    f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;font-size:0.78rem;color:#9CA3AF">'
                    f'<div>① Trigger CS call within 48h if CSAT ≤ 2</div>'
                    f'<div>② Offer retention discount if payment_failures ≥ 1</div>'
                    f'<div>③ Send re-engagement email if logins &lt; 3/month</div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="background:#022C22;border:1px solid #064E3B;border-radius:12px;padding:16px 20px">'
                    f'<div style="color:{SUCCESS};font-weight:700;font-size:0.85rem">✓ Low Risk — Customer is stable</div>'
                    f'<div style="font-size:0.78rem;color:#6B7280;margin-top:4px">Monitor CSAT and login frequency for early signals.</div>'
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

    # ── Strategy comparison cards ─────────────────────────────────────────────
    section("STRATEGIC MODEL SELECTION")
    sc1, sc2 = st.columns(2)

    for col, (strat_name, strat_cfg) in zip([sc1, sc2], STRATEGIES.items()):
        m_key = strat_cfg["model_key"]
        m = metrics_df.loc[m_key] if (not metrics_df.empty and m_key in metrics_df.index) else {}
        is_active = (m_key == selected_model)
        badge_color = strat_cfg["badge_color"]
        border = badge_color if is_active else "#2D3139"
        card_style = f"background:#0D1F2B;box-shadow:0 0 30px {hex_alpha(badge_color,'18')}" if is_active else ""
        active_badge = (
            f'<span style="font-size:0.65rem;color:{badge_color};font-weight:700;'
            f'background:{hex_alpha(badge_color,"22")};padding:3px 8px;border-radius:999px">ACTIVE</span>'
            if is_active else ""
        )
        thresh = OPTIMAL_THRESHOLDS.get(m_key, OPTIMAL_THRESHOLDS.get(m_key.replace(" ", ""), 0.5))
        html = (
            f'<div class="compare-card" style="border-color:{border};{card_style}">'
            f'<div class="compare-card-header"><div>'
            f'<div class="compare-card-title">{strat_name}</div>'
            f'<div style="font-size:0.72rem;color:#6B7280;margin-top:2px">{strat_cfg["headline"]}</div>'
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
            f'<div style="margin-top:12px;padding-top:12px;border-top:1px solid #252830;'
            f'font-size:0.72rem;color:#6B7280">{strat_cfg["desc"]}</div>'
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
    fig.update_annotations(font_size=11, font_color="#9CA3AF")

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
        line=dict(color="#3D4149", dash="dot", width=1), showlegend=False,
    ), row=1, col=1)
    fig.add_hline(y=y_test.mean(), line_dash="dot", line_color="#3D4149",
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
        legend=dict(x=0.35, y=0.05, font=dict(size=10), bgcolor="#1A1D23",
                    bordercolor="#2D3139", borderwidth=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── SHAP global importance ────────────────────────────────────────────────
    section(f"SHAP FEATURE IMPORTANCE — {selected_model.upper()}")
    shap_data = get_model_shap(selected_model)
    if shap_data is not None:
        top_f = get_top_features(shap_data, n=15)
        fig = go.Figure()
        max_val = top_f.mean_abs_shap.max()
        for _, row in top_f.sort_values("mean_abs_shap").iterrows():
            intensity = row.mean_abs_shap / max_val
            color = f"rgba(0, {int(217 * intensity)}, {int(255 * intensity)}, {0.5 + 0.5 * intensity})"
            fig.add_trace(go.Bar(
                x=[row.mean_abs_shap], y=[row.feature],
                orientation="h",
                marker=dict(color=color, line=dict(width=0)),
                text=f"{row.mean_abs_shap:.4f}",
                textposition="outside",
                textfont=dict(size=9, family="JetBrains Mono", color="#6B7280"),
                hovertemplate=f"<b>{row.feature}</b><br>|mean SHAP|: {row.mean_abs_shap:.5f}<extra></extra>",
                name="",
                showlegend=False,
            ))
        fig.update_layout(
            **PLOTLY,
            title=dict(text=f"Global Feature Impact · {selected_model}",
                       font=dict(size=13, color="#F1F5F9"), x=0),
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
        f'<div style="font-size:0.8rem;color:#6B7280;margin-bottom:20px;'
        f'padding:12px 16px;background:#1A1D23;border-radius:10px;'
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
                number={"suffix": "%", "font": {"size": 38, "color": "#F1F5F9",
                                                "family": "Inter"}},
                title={"text": "Churn Probability",
                       "font": {"color": "#6B7280", "size": 11}},
                gauge={
                    "axis": {"range": [0, 100], "tickfont": {"size": 8}},
                    "bar":  {"color": bar_color_sim, "thickness": 0.2},
                    "bgcolor": "#252830",
                    "steps": [
                        {"range": [0, threshold * 60],  "color": "#022C22"},
                        {"range": [threshold * 60, threshold * 100], "color": "#1C1407"},
                        {"range": [threshold * 100, 100], "color": "#1F0808"},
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
                            line=dict(color="#0E1117", width=2)),
                name="Current value",
                hovertemplate=f"CSAT={sim_csat:.1f} → {proba_sim:.1%}<extra></extra>",
            ))
            fig_s.update_layout(
                **PLOTLY,
                title=dict(text=f"Sensitivity to CSAT Score · {selected_model}",
                           font=dict(size=13, color="#F1F5F9"), x=0),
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
                bgcolor="#1A1D23",
                radialaxis=dict(visible=True, range=[0, 1],
                                gridcolor="#252830", tickfont=dict(size=8)),
                angularaxis=dict(gridcolor="#252830",
                                 tickfont=dict(size=10, color="#9CA3AF")),
            ),
            legend=dict(x=0.78, y=1.12, font=dict(size=10)),
        )
        st.plotly_chart(fig_r, use_container_width=True)
