"""
Dashboard Streamlit — Churn Intelligence
Projet EFREI M1 — RNCP40875 Bloc 2

Livrables EF4 :
  - KPIs business (churn rate, revenu à risque, segmentation)
  - Prédiction individuelle + explication SHAP
  - Simulation "what-if" sur les leviers métier
  - Comparaison des 4 modèles (métriques + courbes)
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # backend non-interactif — DOIT être avant pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import joblib

warnings.filterwarnings("ignore")

# ── Project path ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_RAW, MODELS_DIR, RANDOM_STATE
from src.evaluation.metrics import compute_metrics
from src.interpretability.shap_analysis import explain_single, get_shap_values, get_top_features

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Feature metadata ───────────────────────────────────────────────────────────
FEATURE_RANGES: dict = {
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

CATEGORICAL_OPTIONS: dict = {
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

# Features non incluses dans les formulaires (identifiant)
EXCLUDE_COLS = {"customer_id", "churn"}

MODEL_COLORS = {
    "LightGBM": "#FF6B35",
    "Random Forest": "#5CB85C",
    "LogReg (baseline)": "#2196F3",
    "MLP": "#9C27B0",
}

# ── Cached loaders ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models() -> dict:
    models = {}
    for name, fname in [
        ("LightGBM",        "LightGBM.pkl"),
        ("Random Forest",   "RandomForest.pkl"),
        ("LogReg (baseline)", "LogisticRegression.pkl"),
        ("MLP",             "MLP.pkl"),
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
    """Pré-calcul des valeurs SHAP LightGBM (300 observations du test set)."""
    models = load_models()
    if "LightGBM" not in models:
        return None
    _, X_test, _, _ = get_test_split()
    try:
        return get_shap_values(models["LightGBM"], X_test, n_samples=300)
    except Exception:
        return None


@st.cache_data
def compute_all_metrics() -> pd.DataFrame:
    models = load_models()
    _, X_test, _, y_test = get_test_split()
    results = []
    for name, pipe in models.items():
        try:
            y_proba = pipe.predict_proba(X_test)[:, 1]
            m = compute_metrics(y_test, y_proba, model_name=name)
            results.append(m)
        except Exception:
            pass
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).set_index("model")


# ── Helper functions ───────────────────────────────────────────────────────────
def build_default_row() -> dict:
    """Ligne client avec les valeurs médianes / modes."""
    row = {feat: med for feat, (_, _, med) in FEATURE_RANGES.items()}
    for feat, opts in CATEGORICAL_OPTIONS.items():
        row[feat] = opts[0]
    return row


def risk_badge(proba: float) -> str:
    if proba < 0.30:
        return "🟢 Risque faible"
    if proba < 0.60:
        return "🟡 Risque modéré"
    return "🔴 Risque élevé"


def plot_shap_waterfall(shap_row, feat_names, proba, base_val, title="") -> plt.Figure:
    top_idx   = np.argsort(np.abs(shap_row))[::-1][:12]
    top_names = [feat_names[i] for i in top_idx]
    top_vals  = shap_row[top_idx]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#E8835A" if v > 0 else "#2196F3" for v in top_vals[::-1]]
    ax.barh(range(12), top_vals[::-1], color=colors, alpha=0.85, height=0.7)
    ax.set_yticks(range(12))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Valeur SHAP (rouge = pousse vers churn, bleu = protège)")
    ax.set_title(
        f"{title}\nProba churn = {proba:.3f}  |  Base = {base_val:.3f}",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    return fig


def plot_roc_pr(models_dict, X_test, y_test) -> plt.Figure:
    from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, auc

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for name, pipe in models_dict.items():
        try:
            y_proba = pipe.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            ax.plot(fpr, tpr, color=MODEL_COLORS.get(name, "gray"),
                    lw=2, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR") ; ax.set_ylabel("TPR")
    ax.set_title("Courbes ROC", fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.axhline(y_test.mean(), color="k", ls="--", lw=1,
               label=f"Baseline ({y_test.mean():.3f})")
    for name, pipe in models_dict.items():
        try:
            y_proba = pipe.predict_proba(X_test)[:, 1]
            prec, rec, _ = precision_recall_curve(y_test, y_proba)
            pr_auc = average_precision_score(y_test, y_proba)
            ax.plot(rec, prec, color=MODEL_COLORS.get(name, "gray"),
                    lw=2, label=f"{name} (PR-AUC={pr_auc:.3f})")
        except Exception:
            pass
    ax.set_xlabel("Recall") ; ax.set_ylabel("Précision")
    ax.set_title("Courbes Precision-Recall", fontweight="bold")
    ax.legend(fontsize=8)

    plt.tight_layout()
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Configuration")
available_models = list(load_models().keys())
selected_model = st.sidebar.selectbox(
    "Modèle actif",
    options=available_models,
    index=0,
)
threshold = st.sidebar.slider(
    "Seuil de décision",
    min_value=0.1, max_value=0.9, value=0.5, step=0.05,
    help="Seuil au-delà duquel le client est classé 'churner'.",
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Projet** : EFREI M1 — RNCP40875  \n"
    "**Dataset** : 10 000 clients SaaS  \n"
    "**Modèles** : LogReg · RF · LightGBM · MLP"
)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Vue d'ensemble",
    "🔍 Prédiction client",
    "📈 Comparaison modèles",
    "🎛️ Simulation",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Vue d'ensemble
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Vue d'ensemble — KPIs Business")
    df = load_raw()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total clients", f"{len(df):,}")
    c2.metric("Taux de churn", f"{df['churn'].mean()*100:.1f}%")
    rev_at_risk = df[df["churn"] == 1]["total_revenue"].sum()
    rev_safe    = df[df["churn"] == 0]["total_revenue"].sum()
    c3.metric("Revenu à risque", f"${rev_at_risk:,.0f}")
    c4.metric("Revenu sécurisé", f"${rev_safe:,.0f}")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Distribution churn par segment")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        seg_churn = (
            df.groupby("customer_segment")["churn"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "churn_rate", "count": "n"})
            .sort_values("churn_rate", ascending=False)
        )
        bars = ax.bar(
            seg_churn.index, seg_churn["churn_rate"] * 100,
            color=["#e74c3c", "#e67e22", "#3498db"], alpha=0.85,
        )
        ax.axhline(df["churn"].mean() * 100, color="k", ls="--", lw=1.5,
                   label=f"Moy. ({df['churn'].mean()*100:.1f}%)")
        for bar, (_, row) in zip(bars, seg_churn.iterrows()):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    f"{row['churn_rate']*100:.1f}%\nn={row['n']:,}",
                    ha="center", fontsize=9)
        ax.set_ylabel("Taux de churn (%)") ; ax.legend()
        ax.set_title("Churn par segment client", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig) ; plt.close()

    with col_r:
        st.subheader("Churn par type de contrat")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ct_churn = (
            df.groupby("contract_type")["churn"]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=False)
        )
        ax.barh(ct_churn.index, ct_churn["mean"] * 100,
                color=["#e74c3c", "#e67e22", "#2ecc71"], alpha=0.85)
        for i, (_, row) in enumerate(ct_churn.iterrows()):
            ax.text(row["mean"] * 100 + 0.2, i,
                    f"{row['mean']*100:.1f}% (n={row['count']:,})",
                    va="center", fontsize=9)
        ax.set_xlabel("Taux de churn (%)") ; ax.set_xlim(0, 20)
        ax.set_title("Churn par type de contrat", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig) ; plt.close()

    st.markdown("---")
    st.subheader("Performance du modèle sélectionné")
    metrics_df = compute_all_metrics()
    if not metrics_df.empty and selected_model in metrics_df.index:
        m = metrics_df.loc[selected_model]
        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric("PR-AUC",    f"{m.get('pr_auc', 0):.3f}")
        mc2.metric("ROC-AUC",   f"{m.get('roc_auc', 0):.3f}")
        mc3.metric("Recall",    f"{m.get('recall', 0):.3f}")
        mc4.metric("F1",        f"{m.get('f1', 0):.3f}")
        mc5.metric("Précision", f"{m.get('precision', 0):.3f}")
        mc6.metric("Accuracy",  f"{m.get('accuracy', 0):.3f}")
        st.caption(f"Métriques calculées sur le test set (seuil = {threshold:.2f}) — modèle : {selected_model}")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Prédiction individuelle
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("🔍 Prédiction individuelle")
    st.caption("Renseignez les caractéristiques du client pour obtenir sa probabilité de churn et l'explication SHAP.")

    # ── Formulaire ──────────────────────────────────────────────────────────
    with st.form("prediction_form"):
        st.subheader("⭐ Signaux clés (top features SHAP)")
        k1, k2, k3, k4 = st.columns(4)
        csat      = k1.slider("csat_score",         1.0, 5.0, 4.0, 0.5)
        tenure    = k2.slider("tenure_months",       1,   59,  30)
        pay_fail  = k3.slider("payment_failures",    0,   5,   0)
        logins    = k4.slider("monthly_logins",      0,   54,  20)

        st.subheader("📈 Usage & Engagement")
        u1, u2, u3, u4 = st.columns(4)
        active_days   = u1.slider("weekly_active_days",   0,    7,    3)
        session_time  = u2.slider("avg_session_time",     1.0,  42.0, 15.0)
        feat_used     = u3.slider("features_used",        1,    15,   5)
        last_login    = u4.slider("last_login_days_ago",  0,    80,   6)

        u5, u6, u7, u8 = st.columns(4)
        growth_rate   = u5.slider("usage_growth_rate",    -0.6, 0.5,  0.0, 0.05)
        email_rate    = u6.slider("email_open_rate",      0.1,  0.9,  0.5, 0.05)
        click_rate    = u7.slider("marketing_click_rate", 0.0,  0.5,  0.2, 0.05)
        nps           = u8.slider("nps_score",            -100, 100,  19)

        st.subheader("💰 Financier & Support")
        f1, f2, f3, f4 = st.columns(4)
        monthly_fee_v = f1.slider("monthly_fee",          10,   100,  30)
        total_rev_v   = f2.slider("total_revenue",        10,   5900, 720)
        tickets       = f3.slider("support_tickets",      0,    7,    1)
        res_time      = f4.slider("avg_resolution_time",  1.0,  62.0, 24.0)

        f5, f6, f7 = st.columns(3)
        esc_v   = f5.slider("escalations",               0,    4,    0)
        age_v   = f6.slider("age",                        18,   74,   46)
        ref_v   = f7.slider("referral_count",             0,    7,    1)

        with st.expander("🏷️ Profil & Contrat (détails)"):
            d1, d2, d3, d4 = st.columns(4)
            gender_v   = d1.selectbox("gender",                CATEGORICAL_OPTIONS["gender"])
            country_v  = d2.selectbox("country",               CATEGORICAL_OPTIONS["country"])
            city_v     = d3.selectbox("city",                  CATEGORICAL_OPTIONS["city"])
            segment_v  = d4.selectbox("customer_segment",      CATEGORICAL_OPTIONS["customer_segment"])

            d5, d6, d7, d8 = st.columns(4)
            signup_v   = d5.selectbox("signup_channel",        CATEGORICAL_OPTIONS["signup_channel"])
            contract_v = d6.selectbox("contract_type",         CATEGORICAL_OPTIONS["contract_type"])
            payment_v  = d7.selectbox("payment_method",        CATEGORICAL_OPTIONS["payment_method"])
            discount_v = d8.selectbox("discount_applied",      CATEGORICAL_OPTIONS["discount_applied"])

            d9, d10, d11 = st.columns(3)
            price_inc_v   = d9.selectbox("price_increase_last_3m", CATEGORICAL_OPTIONS["price_increase_last_3m"])
            complaint_v   = d10.selectbox("complaint_type",        CATEGORICAL_OPTIONS["complaint_type"])
            survey_v      = d11.selectbox("survey_response",       CATEGORICAL_OPTIONS["survey_response"])

        submitted = st.form_submit_button("🔮 Prédire", use_container_width=True)

    if submitted:
        # Construire la ligne client
        client_row = pd.DataFrame([{
            "age":                  age_v,
            "gender":               gender_v,
            "country":              country_v,
            "city":                 city_v,
            "customer_segment":     segment_v,
            "tenure_months":        tenure,
            "signup_channel":       signup_v,
            "contract_type":        contract_v,
            "monthly_logins":       logins,
            "weekly_active_days":   active_days,
            "avg_session_time":     session_time,
            "features_used":        feat_used,
            "usage_growth_rate":    growth_rate,
            "last_login_days_ago":  last_login,
            "monthly_fee":          monthly_fee_v,
            "total_revenue":        total_rev_v,
            "payment_method":       payment_v,
            "payment_failures":     pay_fail,
            "discount_applied":     discount_v,
            "price_increase_last_3m": price_inc_v,
            "support_tickets":      tickets,
            "avg_resolution_time":  res_time,
            "complaint_type":       complaint_v,
            "csat_score":           csat,
            "escalations":          esc_v,
            "email_open_rate":      email_rate,
            "marketing_click_rate": click_rate,
            "nps_score":            nps,
            "survey_response":      survey_v,
            "referral_count":       ref_v,
        }])

        models = load_models()
        pipe   = models.get(selected_model)

        if pipe is None:
            st.error(f"Modèle {selected_model} non disponible.")
        else:
            proba = float(pipe.predict_proba(client_row)[0, 1])
            pred  = int(proba >= threshold)

            # Résultat
            r1, r2, r3 = st.columns([1, 1, 2])
            r1.metric("Probabilité de churn", f"{proba:.1%}")
            r2.metric("Décision (seuil {:.0%})".format(threshold),
                      "🚨 CHURNER" if pred == 1 else "✅ Fidèle")
            r3.info(risk_badge(proba))

            # SHAP (uniquement pour les modèles à arbres)
            if selected_model in ("LightGBM", "Random Forest"):
                shap_data = get_lgbm_shap()
                if shap_data is not None:
                    try:
                        expl = explain_single(pipe, client_row, shap_data)
                        fig  = plot_shap_waterfall(
                            expl["shap_values_row"],
                            expl["feature_names"],
                            proba,
                            expl["expected_value"],
                            title="Explication SHAP — Contribution de chaque feature",
                        )
                        st.pyplot(fig) ; plt.close()
                        st.caption("Rouge = pousse vers churn | Bleu = protège du churn")
                    except Exception as e:
                        st.warning(f"Explication SHAP indisponible : {e}")
            else:
                st.info("Explication SHAP disponible uniquement pour LightGBM et Random Forest.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Comparaison des modèles
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("📈 Comparaison des modèles")

    metrics_df = compute_all_metrics()
    if not metrics_df.empty:
        display_cols = ["pr_auc", "roc_auc", "recall", "f1", "precision", "accuracy", "fit_time_s"]
        cols_present = [c for c in display_cols if c in metrics_df.columns]

        st.subheader("Tableau comparatif")
        st.dataframe(
            metrics_df[cols_present].round(4).style
            .highlight_max(subset=[c for c in ["pr_auc","roc_auc","recall","f1"] if c in cols_present],
                           color="#c6efce")
            .highlight_min(subset=[c for c in ["fit_time_s"] if c in cols_present],
                           color="#c6efce"),
            use_container_width=True,
        )

        st.caption("✅ Vert = meilleure valeur sur la colonne")
        st.markdown("**Métriques prioritaires** : Recall > F1 > PR-AUC (coût asymétrique : churn non détecté = revenu perdu)")

    st.markdown("---")
    st.subheader("Courbes ROC et Precision-Recall")
    models = load_models()
    _, X_test, _, y_test = get_test_split()
    if models:
        fig = plot_roc_pr(models, X_test, y_test)
        st.pyplot(fig) ; plt.close()

    st.markdown("---")
    st.subheader("Feature Importance — SHAP (LightGBM)")
    shap_data = get_lgbm_shap()
    if shap_data is not None:
        top_f = get_top_features(shap_data, n=15)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top_f)))
        ax.barh(top_f["feature"][::-1], top_f["mean_abs_shap"][::-1],
                color=colors, alpha=0.85)
        ax.set_xlabel("|mean SHAP|") ; ax.set_title("Feature Importance SHAP — LightGBM", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig) ; plt.close()


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Simulation "What-if"
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("🎛️ Simulation — Impact des leviers métier")
    st.caption(
        "Modifiez les leviers d'action identifiés par SHAP et observez l'impact "
        "en temps réel sur la probabilité de churn. "
        "Les autres features sont fixées à leur valeur médiane."
    )

    st.info("**Top 5 leviers identifiés par SHAP** : csat_score, tenure_months, payment_failures, monthly_logins, total_revenue")

    s1, s2 = st.columns(2)
    with s1:
        sim_csat     = st.slider("⭐ CSAT Score",           1.0, 5.0, 4.0, 0.5,
                                  help="1=très insatisfait, 5=très satisfait")
        sim_tenure   = st.slider("📅 Ancienneté (mois)",    1,   59,  30,
                                  help="Durée depuis l'inscription")
        sim_payments = st.slider("💳 Échecs de paiement",   0,   5,   0,
                                  help="Nombre d'échecs de paiement récents")

    with s2:
        sim_logins   = st.slider("🔑 Connexions / mois",    0,   54,  20,
                                  help="Fréquence d'utilisation mensuelle")
        sim_revenue  = st.slider("💰 Revenu total ($)",     10,  5900, 720,
                                  help="Revenu total généré par ce client")

    # Construire la ligne avec defaults + simulation
    default_row = build_default_row()
    sim_row = pd.DataFrame([{**default_row,
        "csat_score":       sim_csat,
        "tenure_months":    sim_tenure,
        "payment_failures": sim_payments,
        "monthly_logins":   sim_logins,
        "total_revenue":    sim_revenue,
    }])

    models = load_models()
    pipe   = models.get(selected_model)
    if pipe is not None:
        proba_sim = float(pipe.predict_proba(sim_row)[0, 1])
        pred_sim  = int(proba_sim >= threshold)

        pb1, pb2, pb3 = st.columns(3)
        pb1.metric("Probabilité de churn", f"{proba_sim:.1%}")
        pb2.metric("Décision",
                   "🚨 CHURNER" if pred_sim == 1 else "✅ Fidèle")
        pb3.markdown(f"### {risk_badge(proba_sim)}")

        # Graphique de sensibilité : impact de csat_score sur le range complet
        st.markdown("---")
        st.subheader("Sensibilité à csat_score (toutes valeurs)")
        csat_range = np.arange(1.0, 5.5, 0.5)
        probas_csat = []
        for csat_val in csat_range:
            r = pd.DataFrame([{**default_row,
                "csat_score":       csat_val,
                "tenure_months":    sim_tenure,
                "payment_failures": sim_payments,
                "monthly_logins":   sim_logins,
                "total_revenue":    sim_revenue,
            }])
            probas_csat.append(float(pipe.predict_proba(r)[0, 1]))

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(csat_range, [p * 100 for p in probas_csat],
                color="#FF6B35", lw=2.5, marker="o", markersize=6)
        ax.axhline(threshold * 100, color="k", ls="--", lw=1.5,
                   label=f"Seuil de décision ({threshold:.0%})")
        ax.fill_between(csat_range, [p * 100 for p in probas_csat],
                        threshold * 100, alpha=0.1, color="#e74c3c")
        ax.set_xlabel("CSAT Score")
        ax.set_ylabel("Probabilité de churn (%)")
        ax.set_title(f"Impact du CSAT Score sur le churn — modèle {selected_model}",
                     fontweight="bold")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig) ; plt.close()

        st.caption(
            "**Lecture** : à CSAT ≤ 2, la probabilité de churn dépasse le seuil de décision. "
            "Un programme de satisfaction ciblé sur les clients CSAT ≤ 3 représente "
            "le levier d'action prioritaire."
        )
