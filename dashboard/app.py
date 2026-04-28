"""
Dashboard Streamlit — Churn Intelligence
Projet EFREI M1 — RNCP40875 Bloc 2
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

# Seuils optimaux par modèle (F1-optimal, calculés sur le test set)
_thresh_file = MODELS_DIR / "thresholds.json"
OPTIMAL_THRESHOLDS: dict[str, float] = (
    json.loads(_thresh_file.read_text()) if _thresh_file.exists()
    else {"LogisticRegression": 0.62, "RandomForest": 0.43, "LightGBM": 0.47, "MLP": 0.50}
)
# Mapping nom affiché → clé JSON
_THRESH_KEY = {
    "LightGBM":          "LightGBM",
    "Random Forest":     "RandomForest",
    "LogReg (baseline)": "LogisticRegression",
    "MLP":               "MLP",
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Background ── */
.stApp { background: #0F1117; color: #E2E8F0; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1A1F2E 0%, #141824 100%);
    border-right: 1px solid #2D3748;
}
[data-testid="stSidebar"] * { color: #CBD5E0 !important; }

/* ── KPI Cards ── */
.kpi-card {
    background: linear-gradient(135deg, #1E2130 0%, #252A3A 100%);
    border: 1px solid #2D3748;
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}
.kpi-value {
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1.1;
    margin: 6px 0;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #718096;
}
.kpi-delta {
    font-size: 0.8rem;
    margin-top: 4px;
    font-weight: 500;
}

/* ── Risk Badge ── */
.risk-low    { background:#0D2B1F; color:#34D399; border:1px solid #065F46;
               border-radius:999px; padding:6px 16px; font-weight:600; }
.risk-medium { background:#2D1F00; color:#FBBF24; border:1px solid #92400E;
               border-radius:999px; padding:6px 16px; font-weight:600; }
.risk-high   { background:#2D0F0F; color:#F87171; border:1px solid #7F1D1D;
               border-radius:999px; padding:6px 16px; font-weight:600; }

/* ── Section header ── */
.section-title {
    font-size: 1.1rem; font-weight: 600; color: #A0AEC0;
    text-transform: uppercase; letter-spacing: 0.1em;
    margin: 24px 0 12px 0; padding-bottom: 8px;
    border-bottom: 1px solid #2D3748;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-weight: 500; font-size: 0.9rem; color: #718096;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #818CF8 !important;
    border-bottom-color: #818CF8 !important;
}

/* ── Form / Inputs ── */
[data-testid="stSlider"] > div > div { color: #818CF8; }
.stSelectbox > div { border-color: #2D3748 !important; background: #1A1F2E; }

/* ── Plotly charts dark override ── */
.js-plotly-plot .plotly { border-radius: 12px; }

/* ── Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #312E81 0%, #1E3A5F 50%, #1A202C 100%);
    border-radius: 20px;
    padding: 32px 40px;
    margin-bottom: 28px;
    border: 1px solid #3730A3;
}
.hero-title {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(90deg, #818CF8, #38BDF8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: #94A3B8; font-size: 0.95rem; margin-top: 6px; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* ── Divider ── */
hr { border-color: #2D3748 !important; }
</style>
""", unsafe_allow_html=True)

# ── Plotly dark template ───────────────────────────────────────────────────────
PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#1E2130",
    plot_bgcolor="#1E2130",
    font=dict(family="Inter", color="#CBD5E0"),
    margin=dict(l=16, r=16, t=40, b=16),
)

PALETTE = {
    "LightGBM":         "#818CF8",   # indigo
    "Random Forest":    "#34D399",   # emerald
    "LogReg (baseline)":"#38BDF8",   # sky
    "MLP":              "#F472B6",   # pink
}

# ── Feature metadata ──────────────────────────────────────────────────────────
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

CATEGORICAL_OPTIONS = {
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
def get_lgbm_shap():
    models = load_models()
    if "LightGBM" not in models:
        return None
    _, X_test, _, _ = get_test_split()
    try:
        return get_shap_values(models["LightGBM"], X_test, n_samples=300)
    except Exception:
        return None

@st.cache_resource
def get_rf_shap():
    models = load_models()
    if "Random Forest" not in models:
        return None
    _, X_test, _, _ = get_test_split()
    try:
        return get_shap_values(models["Random Forest"], X_test, n_samples=200)
    except Exception:
        return None

@st.cache_data
def compute_all_metrics() -> pd.DataFrame:
    models = load_models()
    _, X_test, _, y_test = get_test_split()
    results = []
    for name, pipe in models.items():
        try:
            y_proba = predict_proba_positive(pipe, X_test)
            m = compute_metrics(y_test, y_proba, model_name=name)
            results.append(m)
        except Exception:
            pass
    return pd.DataFrame(results).set_index("model") if results else pd.DataFrame()

# ── Helpers ───────────────────────────────────────────────────────────────────
def predict_proba_positive(pipe, X) -> np.ndarray:
    """Retourne les probas classe positive — gère array 1D (MLP/SciKeras) et 2D (sklearn)."""
    out = pipe.predict_proba(X)
    if out.ndim == 1:
        return out
    return out[:, 1]


def build_default_row() -> dict:
    row = {feat: med for feat, (_, _, med) in FEATURE_RANGES.items()}
    for feat, opts in CATEGORICAL_OPTIONS.items():
        row[feat] = opts[0]
    return row

def kpi_card(value: str, label: str, color: str = "#818CF8", delta: str = "") -> str:
    delta_html = f'<div class="kpi-delta" style="color:{color}">{delta}</div>' if delta else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color}">{value}</div>
        {delta_html}
    </div>"""

def risk_html(proba: float) -> str:
    if proba < 0.30:
        return '<span class="risk-low">● Risque faible</span>'
    if proba < 0.60:
        return '<span class="risk-medium">● Risque modéré</span>'
    return '<span class="risk-high">● Risque élevé</span>'

def shap_bar_plotly(shap_row, feat_names, proba, base_val) -> go.Figure:
    idx = np.argsort(np.abs(shap_row))[::-1][:12]
    names = [feat_names[i] for i in idx][::-1]
    vals  = shap_row[idx][::-1]
    colors = ["#EF4444" if v > 0 else "#38BDF8" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in vals],
        textposition="outside",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        **PLOTLY_THEME,
        title=dict(
            text=f"Explication SHAP  ·  Proba churn = <b>{proba:.1%}</b>  ·  Base = {base_val:.3f}",
            font=dict(size=14), x=0,
        ),
        xaxis_title="Valeur SHAP",
        height=420,
        showlegend=False,
    )
    fig.add_vline(x=0, line_color="#4A5568", line_width=1)
    return fig

# ── Métadonnées stratégie modèle ──────────────────────────────────────────────
STRATEGY_OPTIONS = [
    "LightGBM — F1 équilibré (défaut)",
    "Random Forest — Détection maximale (recall)",
]
STRATEGY_TO_MODEL = {
    STRATEGY_OPTIONS[0]: "LightGBM",
    STRATEGY_OPTIONS[1]: "Random Forest",
}
MODEL_CONTEXT = {
    "LightGBM": {
        "icon": "⚖️",
        "title": "LightGBM — F1 équilibré",
        "desc": (
            "Optimisé pour l'équilibre précision/recall. "
            "Idéal pour les campagnes CRM à budget contrôlé : chaque alerte envoyée est fondée. "
            "Pipeline : StandardScaler → OHE → LGBMClassifier (scale_pos_weight=8.79)."
        ),
        "seuil_msg": "Seuil F1-optimal = 0.47",
        "color": "#818CF8",
    },
    "Random Forest": {
        "icon": "🎯",
        "title": "Random Forest + Feature Engineering",
        "desc": (
            "Optimisé pour le recall : détecte le maximum de churners, "
            "au prix de plus de faux positifs. Idéal pour les programmes de rétention larges. "
            "7 features dérivées calculées automatiquement : "
            "engagement_score, payment_failure_rate, support_ratio, resolution_efficiency, "
            "has_payment_issues, is_long_term, low_nps_high_support."
        ),
        "seuil_msg": "Seuil recall-first = 0.53",
        "color": "#34D399",
    },
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ Churn Intelligence")
    st.markdown('<hr style="margin:8px 0 16px">', unsafe_allow_html=True)

    # Sélection stratégique principale
    st.markdown(
        '<div style="font-size:0.72rem;font-weight:600;text-transform:uppercase;'
        'letter-spacing:0.08em;color:#718096;margin-bottom:6px">Stratégie modèle</div>',
        unsafe_allow_html=True,
    )
    strategy = st.radio(
        label="Stratégie",
        options=STRATEGY_OPTIONS,
        index=0,
        label_visibility="collapsed",
    )
    selected_model = STRATEGY_TO_MODEL[strategy]

    # Contexte business du modèle sélectionné
    ctx = MODEL_CONTEXT[selected_model]
    st.markdown(
        f'<div style="background:#1A1F2E;border-left:3px solid {ctx["color"]};'
        f'border-radius:0 8px 8px 0;padding:10px 12px;margin:10px 0;font-size:0.78rem;'
        f'color:#A0AEC0;line-height:1.6">{ctx["desc"]}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<hr style="margin:14px 0 10px">', unsafe_allow_html=True)

    # Séparateur — sélecteur modèle complet pour onglet Comparaison
    st.markdown(
        '<div style="font-size:0.72rem;font-weight:600;text-transform:uppercase;'
        'letter-spacing:0.08em;color:#718096;margin-bottom:6px">Seuil de décision</div>',
        unsafe_allow_html=True,
    )
    _default_thresh = OPTIMAL_THRESHOLDS.get(_THRESH_KEY.get(selected_model, ""), 0.50)
    threshold = st.slider(
        "Seuil", 0.10, 0.90, _default_thresh, 0.05,
        help="Seuil optimal F1 pré-chargé selon le modèle sélectionné",
        label_visibility="collapsed",
    )

    st.markdown('<hr style="margin:14px 0 12px">', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.78rem;color:#4A5568;line-height:1.8">
        <b style="color:#718096">Projet</b> EFREI M1<br>
        <b style="color:#718096">RNCP</b> 40875 — Bloc 2<br>
        <b style="color:#718096">Dataset</b> 10 000 clients SaaS<br>
        <b style="color:#718096">Modèles</b> LogReg · RF+FE · LGBM · MLP
    </div>
    """, unsafe_allow_html=True)

# ── Hero banner ───────────────────────────────────────────────────────────────
ctx = MODEL_CONTEXT[selected_model]
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-title">⚡ Churn Intelligence Dashboard</div>
    <div class="hero-sub">Système multi-modèles de prédiction du risque client — EFREI M1 Data Engineering</div>
    <div style="margin-top:12px;display:flex;align-items:center;gap:10px">
        <span style="background:rgba(255,255,255,0.08);border:1px solid {ctx['color']};
                     border-radius:999px;padding:4px 14px;font-size:0.82rem;
                     color:{ctx['color']};font-weight:600">
            {ctx['icon']} {ctx['title']}
        </span>
        <span style="color:#64748B;font-size:0.8rem">{ctx['seuil_msg']} · seuil actif : {threshold:.0%}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Vue d'ensemble",
    "🔍  Prédiction client",
    "📈  Comparaison modèles",
    "🎛️  Simulation",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Vue d'ensemble
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    df = load_raw()
    churners     = df[df["churn"] == 1]
    non_churners = df[df["churn"] == 0]
    rev_risk     = churners["total_revenue"].sum()
    rev_safe     = non_churners["total_revenue"].sum()
    churn_rate   = df["churn"].mean()

    # ── KPIs ──────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi_card(f"{len(df):,}", "Total clients", "#818CF8"), unsafe_allow_html=True)
    c2.markdown(kpi_card(f"{churn_rate:.1%}", "Taux de churn", "#F87171", "↑ classe minoritaire"), unsafe_allow_html=True)
    c3.markdown(kpi_card(f"${rev_risk:,.0f}", "Revenu à risque", "#FBBF24"), unsafe_allow_html=True)
    c4.markdown(kpi_card(f"${rev_safe:,.0f}", "Revenu sécurisé", "#34D399"), unsafe_allow_html=True)
    c5.markdown(kpi_card(f"{len(churners):,}", "Churners détectés", "#F472B6"), unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # ── Charts row 1 ──────────────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<p class="section-title">Churn par segment client</p>', unsafe_allow_html=True)
        seg = (df.groupby("customer_segment")["churn"]
               .agg(["mean","count"])
               .rename(columns={"mean":"rate","count":"n"})
               .reset_index()
               .sort_values("rate", ascending=False))
        fig = px.bar(
            seg, x="customer_segment", y="rate",
            color="rate",
            color_continuous_scale=["#34D399","#FBBF24","#EF4444"],
            text=seg["rate"].apply(lambda x: f"{x:.1%}"),
            custom_data=["n"],
        )
        fig.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Taux churn : %{y:.1%}<br>N clients : %{customdata[0]:,}<extra></extra>",
        )
        fig.add_hline(y=churn_rate, line_dash="dash", line_color="#718096",
                      annotation_text=f"Moyenne {churn_rate:.1%}", annotation_position="top right")
        fig.update_layout(**PLOTLY_THEME, height=310, showlegend=False,
                          coloraxis_showscale=False,
                          yaxis_tickformat=".0%", yaxis_title="Taux de churn")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<p class="section-title">Churn par type de contrat</p>', unsafe_allow_html=True)
        ct = (df.groupby("contract_type")["churn"]
              .agg(["mean","count"])
              .reset_index()
              .sort_values("mean"))
        fig = px.bar(
            ct, y="contract_type", x="mean",
            orientation="h",
            color="mean",
            color_continuous_scale=["#34D399","#FBBF24","#EF4444"],
            text=ct["mean"].apply(lambda x: f"{x:.1%}"),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(**PLOTLY_THEME, height=310, showlegend=False,
                          coloraxis_showscale=False,
                          xaxis_tickformat=".0%", xaxis_title="Taux de churn",
                          yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    # ── Charts row 2 ──────────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<p class="section-title">Distribution CSAT Score</p>', unsafe_allow_html=True)
        fig = px.histogram(
            df, x="csat_score", color="churn",
            barmode="overlay", nbins=9,
            color_discrete_map={0: "#34D399", 1: "#EF4444"},
            labels={"churn": "Churn", "csat_score": "CSAT Score"},
            opacity=0.75,
        )
        fig.update_layout(**PLOTLY_THEME, height=280,
                          legend=dict(title="Churn", x=0.75, y=0.95))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-title">Revenu à risque par segment</p>', unsafe_allow_html=True)
        rev_seg = (churners.groupby("customer_segment")["total_revenue"]
                   .sum().reset_index()
                   .sort_values("total_revenue", ascending=False))
        fig = px.pie(
            rev_seg, values="total_revenue", names="customer_segment",
            color_discrete_sequence=["#818CF8","#38BDF8","#F472B6"],
            hole=0.55,
        )
        fig.update_traces(textposition="outside", textinfo="percent+label")
        fig.update_layout(**PLOTLY_THEME, height=280, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── Métriques modèle actif ─────────────────────────────────────────────────
    st.markdown('<p class="section-title">Performance du modèle sélectionné</p>', unsafe_allow_html=True)
    metrics_df = compute_all_metrics()
    if not metrics_df.empty and selected_model in metrics_df.index:
        m = metrics_df.loc[selected_model]
        m1,m2,m3,m4,m5,m6 = st.columns(6)
        m1.markdown(kpi_card(f"{m.get('pr_auc',0):.3f}",  "PR-AUC",    "#818CF8"), unsafe_allow_html=True)
        m2.markdown(kpi_card(f"{m.get('roc_auc',0):.3f}", "ROC-AUC",   "#38BDF8"), unsafe_allow_html=True)
        m3.markdown(kpi_card(f"{m.get('recall',0):.3f}",  "Recall",    "#34D399"), unsafe_allow_html=True)
        m4.markdown(kpi_card(f"{m.get('f1',0):.3f}",      "F1-Score",  "#FBBF24"), unsafe_allow_html=True)
        m5.markdown(kpi_card(f"{m.get('precision',0):.3f}","Précision", "#F472B6"), unsafe_allow_html=True)
        m6.markdown(kpi_card(f"{m.get('accuracy',0):.3f}", "Accuracy",  "#A78BFA"), unsafe_allow_html=True)
        st.caption(f"Test set (n=2,000) · seuil = {threshold:.0%} · modèle : **{selected_model}**")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Prédiction individuelle
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-title">Profil client — signaux clés (top SHAP)</p>', unsafe_allow_html=True)

    with st.form("prediction_form"):
        k1, k2, k3, k4 = st.columns(4)
        csat     = k1.slider("⭐ CSAT Score",        1.0, 5.0, 4.0, 0.5)
        tenure   = k2.slider("📅 Ancienneté (mois)", 1,   59,  30)
        pay_fail = k3.slider("💳 Échecs paiement",   0,   5,   0)
        logins   = k4.slider("🔑 Connexions/mois",   0,   54,  20)

        st.markdown('<p class="section-title">Usage & Engagement</p>', unsafe_allow_html=True)
        u1, u2, u3, u4 = st.columns(4)
        active_days  = u1.slider("weekly_active_days",   0,    7,    3)
        session_time = u2.slider("avg_session_time",     1.0,  42.0, 15.0)
        feat_used    = u3.slider("features_used",        1,    15,   5)
        last_login   = u4.slider("last_login_days_ago",  0,    80,   6)

        u5, u6, u7, u8 = st.columns(4)
        growth_rate  = u5.slider("usage_growth_rate",    -0.6, 0.5,  0.0, 0.05)
        email_rate   = u6.slider("email_open_rate",      0.1,  0.9,  0.5, 0.05)
        click_rate   = u7.slider("marketing_click_rate", 0.0,  0.5,  0.2, 0.05)
        nps          = u8.slider("nps_score",            -100, 100,  19)

        st.markdown('<p class="section-title">Financier & Support</p>', unsafe_allow_html=True)
        f1, f2, f3, f4 = st.columns(4)
        monthly_fee_v = f1.slider("monthly_fee",         10,   100,  30)
        total_rev_v   = f2.slider("total_revenue",       10,   5900, 720)
        tickets       = f3.slider("support_tickets",     0,    7,    1)
        res_time      = f4.slider("avg_resolution_time", 1.0,  62.0, 24.0)

        f5, f6, f7 = st.columns(3)
        esc_v = f5.slider("escalations",  0, 4,  0)
        age_v = f6.slider("age",          18, 74, 46)
        ref_v = f7.slider("referral_count", 0, 7, 1)

        with st.expander("🏷️  Profil & Contrat"):
            d1, d2, d3, d4 = st.columns(4)
            gender_v   = d1.selectbox("gender",           CATEGORICAL_OPTIONS["gender"])
            country_v  = d2.selectbox("country",          CATEGORICAL_OPTIONS["country"])
            city_v     = d3.selectbox("city",             CATEGORICAL_OPTIONS["city"])
            segment_v  = d4.selectbox("customer_segment", CATEGORICAL_OPTIONS["customer_segment"])

            d5, d6, d7, d8 = st.columns(4)
            signup_v   = d5.selectbox("signup_channel",   CATEGORICAL_OPTIONS["signup_channel"])
            contract_v = d6.selectbox("contract_type",    CATEGORICAL_OPTIONS["contract_type"])
            payment_v  = d7.selectbox("payment_method",   CATEGORICAL_OPTIONS["payment_method"])
            discount_v = d8.selectbox("discount_applied", CATEGORICAL_OPTIONS["discount_applied"])

            d9, d10, d11 = st.columns(3)
            price_inc_v = d9.selectbox("price_increase_last_3m", CATEGORICAL_OPTIONS["price_increase_last_3m"])
            complaint_v = d10.selectbox("complaint_type",        CATEGORICAL_OPTIONS["complaint_type"])
            survey_v    = d11.selectbox("survey_response",       CATEGORICAL_OPTIONS["survey_response"])

        submitted = st.form_submit_button("⚡  Analyser ce client", use_container_width=True,
                                          type="primary")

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
        pipe   = models.get(selected_model)

        if pipe:
            proba = float(predict_proba_positive(pipe, client_row)[0])
            pred  = int(proba >= threshold)

            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            r1, r2, r3, r4 = st.columns([1.2, 1.2, 1, 2])
            r1.markdown(kpi_card(f"{proba:.1%}", "Probabilité churn",
                                 "#EF4444" if proba >= threshold else "#34D399"),
                        unsafe_allow_html=True)
            r2.markdown(kpi_card(
                "🚨 CHURNER" if pred == 1 else "✅ Fidèle",
                f"Seuil {threshold:.0%}",
                "#EF4444" if pred == 1 else "#34D399",
            ), unsafe_allow_html=True)
            r3.markdown(f"<div style='padding-top:28px;text-align:center'>{risk_html(proba)}</div>",
                        unsafe_allow_html=True)

            # Gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%", "font": {"size": 28, "color": "#E2E8F0"}},
                gauge={
                    "axis":  {"range": [0, 100], "tickcolor": "#4A5568"},
                    "bar":   {"color": "#EF4444" if proba > threshold else "#34D399"},
                    "steps": [
                        {"range": [0,  threshold*100*0.6], "color": "#0D2B1F"},
                        {"range": [threshold*100*0.6, threshold*100], "color": "#2D1F00"},
                        {"range": [threshold*100, 100], "color": "#2D0F0F"},
                    ],
                    "threshold": {"line": {"color": "#FBBF24", "width": 3},
                                  "thickness": 0.75, "value": threshold * 100},
                },
            ))
            fig_gauge.update_layout(**PLOTLY_THEME, height=220)
            r4.plotly_chart(fig_gauge, use_container_width=True)

            # Info contextuelle modèle
            ctx_local = MODEL_CONTEXT.get(selected_model)
            if ctx_local:
                st.info(
                    f"{ctx_local['icon']} **{ctx_local['title']}** — {ctx_local['seuil_msg']}  \n"
                    f"{ctx_local['desc']}",
                    icon=None,
                )

            # SHAP selon modèle sélectionné
            if selected_model == "LightGBM":
                shap_data = get_lgbm_shap()
            elif selected_model == "Random Forest":
                shap_data = get_rf_shap()
            else:
                shap_data = None

            if shap_data is not None:
                try:
                    expl = explain_single(pipe, client_row, shap_data)
                    fig  = shap_bar_plotly(
                        expl["shap_values_row"], expl["feature_names"],
                        proba, expl["expected_value"],
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("🔴 Rouge = pousse vers le churn  ·  🔵 Bleu = protège du churn")
                except Exception as e:
                    st.warning(f"SHAP indisponible : {e}")
            elif selected_model not in ("LightGBM", "Random Forest"):
                st.info("Explication SHAP disponible pour LightGBM et Random Forest.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Comparaison des modèles
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    metrics_df = compute_all_metrics()
    models     = load_models()
    _, X_test, _, y_test = get_test_split()

    # Tableau
    st.markdown('<p class="section-title">Tableau comparatif</p>', unsafe_allow_html=True)
    if not metrics_df.empty:
        show_cols = ["pr_auc","roc_auc","recall","f1","precision","accuracy"]
        cols_ok   = [c for c in show_cols if c in metrics_df.columns]
        st.dataframe(
            metrics_df[cols_ok].round(4).style
            .highlight_max(subset=[c for c in ["pr_auc","roc_auc","recall","f1"] if c in cols_ok],
                           color="#1A2E1A")
            .format("{:.4f}"),
            use_container_width=True, height=210,
        )
        st.caption("✅ Vert = meilleure valeur · Métrique prioritaire : **Recall** (faux négatif = revenu perdu)")

    # ROC + PR
    st.markdown('<p class="section-title">Courbes ROC & Precision-Recall</p>', unsafe_allow_html=True)
    from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, auc

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Courbe ROC", "Courbe Precision-Recall"))

    for name, pipe in models.items():
        try:
            y_proba = predict_proba_positive(pipe, X_test)
            color   = PALETTE.get(name, "#888")

            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc_val = auc(fpr, tpr)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={roc_auc_val:.3f})",
                line=dict(color=color, width=2.5),
                hovertemplate=f"{name}<br>FPR=%{{x:.3f}}<br>TPR=%{{y:.3f}}<extra></extra>",
            ), row=1, col=1)

            prec, rec, _ = precision_recall_curve(y_test, y_proba)
            pr_auc_val   = average_precision_score(y_test, y_proba)
            fig.add_trace(go.Scatter(
                x=rec, y=prec, mode="lines", name=f"{name} (PR={pr_auc_val:.3f})",
                line=dict(color=color, width=2.5), showlegend=False,
                hovertemplate=f"{name}<br>Recall=%{{x:.3f}}<br>Prec=%{{y:.3f}}<extra></extra>",
            ), row=1, col=2)
        except Exception:
            pass

    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Aléatoire",
                             line=dict(color="#4A5568", dash="dash"), showlegend=False), row=1, col=1)
    fig.add_hline(y=y_test.mean(), line_dash="dash", line_color="#4A5568", row=1, col=2)
    fig.update_layout(**PLOTLY_THEME, height=400, legend=dict(x=0.52, y=0.05))
    fig.update_xaxes(title_text="FPR", row=1, col=1)
    fig.update_yaxes(title_text="TPR", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Précision", row=1, col=2)
    st.plotly_chart(fig, use_container_width=True)

    # Recommandation stratégique
    st.markdown('<p class="section-title">Recommandation stratégique</p>', unsafe_allow_html=True)
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.markdown("""
        <div style="background:#1E2130;border:1px solid #818CF8;border-radius:12px;padding:16px">
            <div style="color:#818CF8;font-weight:700;font-size:0.95rem">⚖️ LightGBM — F1 équilibré</div>
            <div style="color:#A0AEC0;font-size:0.82rem;margin-top:8px;line-height:1.6">
                <b>Pipeline</b> : preprocessor → LGBMClassifier<br>
                <b>Avantage</b> : meilleur équilibre précision/recall<br>
                <b>Usage</b> : campagnes CRM à budget limité<br>
                <b>Seuil optimal F1</b> : 0.47
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_r2:
        st.markdown("""
        <div style="background:#1E2130;border:1px solid #34D399;border-radius:12px;padding:16px">
            <div style="color:#34D399;font-weight:700;font-size:0.95rem">🎯 Random Forest — Recall-first</div>
            <div style="color:#A0AEC0;font-size:0.82rem;margin-top:8px;line-height:1.6">
                <b>Pipeline</b> : FeatureEngineer → preprocessor → RandomForest<br>
                <b>7 features dérivées</b> : engagement_score, payment_failure_rate,
                support_ratio, resolution_efficiency, has_payment_issues,
                is_long_term, low_nps_high_support<br>
                <b>Usage</b> : programme rétention large (recall maximisé)<br>
                <b>Seuil optimal</b> : 0.53
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # SHAP importance
    st.markdown('<p class="section-title">Feature Importance SHAP — LightGBM</p>', unsafe_allow_html=True)
    shap_data = get_lgbm_shap()
    if shap_data is not None:
        top_f = get_top_features(shap_data, n=15)
        fig = px.bar(
            top_f.sort_values("mean_abs_shap"),
            x="mean_abs_shap", y="feature",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale=["#1E3A5F","#818CF8","#EF4444"],
            text=top_f.sort_values("mean_abs_shap")["mean_abs_shap"].apply(lambda x: f"{x:.4f}"),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(**PLOTLY_THEME, height=460, showlegend=False,
                          coloraxis_showscale=False,
                          xaxis_title="|mean SHAP|", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Simulation What-if
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("""
    <p class="section-title">Simulation What-if — leviers d'action SHAP</p>
    <p style="color:#718096;font-size:0.88rem;margin-bottom:20px">
        Modifiez les 5 leviers identifiés par SHAP et observez l'impact en temps réel
        sur la probabilité de churn. Les autres features restent à leur valeur médiane.
    </p>
    """, unsafe_allow_html=True)

    s1, s2, s3 = st.columns([1, 1, 1])
    with s1:
        sim_csat     = st.slider("⭐ CSAT Score",         1.0, 5.0, 4.0, 0.5)
        sim_tenure   = st.slider("📅 Ancienneté (mois)",  1,   59,  30)
    with s2:
        sim_payments = st.slider("💳 Échecs paiement",    0,   5,   0)
        sim_logins   = st.slider("🔑 Connexions/mois",    0,   54,  20)
    with s3:
        sim_revenue  = st.slider("💰 Revenu total ($)",   10,  5900, 720)

    default_row = build_default_row()
    sim_row = pd.DataFrame([{**default_row,
        "csat_score": sim_csat, "tenure_months": sim_tenure,
        "payment_failures": sim_payments, "monthly_logins": sim_logins,
        "total_revenue": sim_revenue,
    }])

    models = load_models()
    pipe   = models.get(selected_model)

    if pipe:
        proba_sim = float(predict_proba_positive(pipe, sim_row)[0])
        pred_sim  = int(proba_sim >= threshold)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        col_g, col_m = st.columns([1, 1.8])

        with col_g:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=proba_sim * 100,
                delta={"reference": 50, "relative": False,
                       "increasing": {"color": "#EF4444"},
                       "decreasing": {"color": "#34D399"}},
                number={"suffix": "%", "font": {"size": 36, "color": "#E2E8F0"}},
                title={"text": "Probabilité de churn", "font": {"color": "#94A3B8", "size": 14}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#EF4444" if proba_sim > threshold else "#34D399"},
                    "steps": [
                        {"range": [0, threshold*100*0.6], "color": "#0D2B1F"},
                        {"range": [threshold*100*0.6, threshold*100], "color": "#2D1F00"},
                        {"range": [threshold*100, 100], "color": "#2D0F0F"},
                    ],
                    "threshold": {"line": {"color": "#FBBF24", "width": 3},
                                  "thickness": 0.75, "value": threshold * 100},
                },
            ))
            fig_gauge.update_layout(**PLOTLY_THEME, height=280)
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.markdown(
                f"<div style='text-align:center;margin-top:-8px'>{risk_html(proba_sim)}</div>",
                unsafe_allow_html=True,
            )

        with col_m:
            # Courbe de sensibilité csat_score
            csat_range  = np.arange(1.0, 5.5, 0.25)
            probas_csat = []
            for v in csat_range:
                r = pd.DataFrame([{**default_row,
                    "csat_score": v, "tenure_months": sim_tenure,
                    "payment_failures": sim_payments, "monthly_logins": sim_logins,
                    "total_revenue": sim_revenue,
                }])
                probas_csat.append(float(predict_proba_positive(pipe, r)[0]) * 100)

            fig_sens = go.Figure()
            fig_sens.add_trace(go.Scatter(
                x=csat_range, y=probas_csat,
                mode="lines+markers",
                fill="tozeroy",
                fillcolor="rgba(239,68,68,0.08)",
                line=dict(color="#EF4444", width=2.5),
                marker=dict(size=6, color="#FBBF24"),
                name="Proba churn",
                hovertemplate="CSAT %{x:.2f} → %{y:.1f}%<extra></extra>",
            ))
            fig_sens.add_hline(y=threshold * 100, line_dash="dash", line_color="#FBBF24",
                               annotation_text=f"Seuil {threshold:.0%}", annotation_position="top left")
            fig_sens.add_vline(x=sim_csat, line_dash="dot", line_color="#818CF8")
            fig_sens.update_layout(**PLOTLY_THEME, height=280,
                                   xaxis_title="CSAT Score",
                                   yaxis_title="Proba churn (%)",
                                   title=dict(text=f"Sensibilité au CSAT Score · {selected_model}",
                                              font=dict(size=13)))
            st.plotly_chart(fig_sens, use_container_width=True)

        # Radar des leviers
        st.markdown('<p class="section-title">Profil client simulé vs médiane</p>', unsafe_allow_html=True)
        levers    = ["csat_score","tenure_months","payment_failures","monthly_logins","total_revenue"]
        medians   = [FEATURE_RANGES[l][2] for l in levers]
        sim_vals  = [sim_csat, sim_tenure, sim_payments, sim_logins, sim_revenue]
        maxs      = [FEATURE_RANGES[l][1] for l in levers]
        norm_med  = [v/m for v, m in zip(medians, maxs)]
        norm_sim  = [v/m for v, m in zip(sim_vals, maxs)]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=norm_med + [norm_med[0]], theta=levers + [levers[0]],
            fill="toself", fillcolor="rgba(56,189,248,0.1)",
            line=dict(color="#38BDF8", width=2), name="Médiane dataset",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=norm_sim + [norm_sim[0]], theta=levers + [levers[0]],
            fill="toself", fillcolor="rgba(239,68,68,0.12)",
            line=dict(color="#EF4444", width=2.5), name="Client simulé",
        ))
        fig_radar.update_layout(
            **PLOTLY_THEME, height=320,
            polar=dict(
                bgcolor="#1E2130",
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="#2D3748"),
                angularaxis=dict(gridcolor="#2D3748"),
            ),
            legend=dict(x=0.8, y=1.1),
        )
        st.plotly_chart(fig_radar, use_container_width=True)
