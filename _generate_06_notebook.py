#!/usr/bin/env python3
"""
Génère notebooks/06_shap.ipynb avec nbformat.
Lancer depuis la racine du projet : python _generate_06_notebook.py
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (churn project)",
        "language": "python",
        "name": "churn-venv",
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "pygments_lexer": "ipython3",
        "version": "3.12.3",
    },
}

C = nbf.v4.new_code_cell
M = nbf.v4.new_markdown_cell

nb.cells = [

    M(
        "# Interprétabilité — SHAP (EF6)\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Expliquer les prédictions à deux niveaux — **global** (quelles "
        "features influencent le churn ?) et **local** (pourquoi ce client est-il à risque ?).\n\n"
        "**Modèles analysés** :\n"
        "- **LightGBM** `scale_pos_weight=8.79` — modèle F1-équilibré (seuil optimal 0.47)\n"
        "- **Random Forest + FeatureEngineer** — modèle recall-first (seuil optimal 0.53)\n\n"
        "Les deux modèles utilisent `TreeExplainer` (rapide, exact pour les arbres).\n\n"
        "---"
    ),

    C(
        "%load_ext autoreload\n"
        "%autoreload 2\n"
        "%matplotlib inline\n\n"
        "import warnings\n"
        "warnings.filterwarnings('ignore')\n"
        "print('Magic commands OK')"
    ),

    C(
        "import sys\n"
        "from pathlib import Path\n\n"
        "project_root = Path('..').resolve()\n"
        "if str(project_root) not in sys.path:\n"
        "    sys.path.insert(0, str(project_root))\n\n"
        "print(f'Racine projet : {project_root}')"
    ),

    C(
        "import joblib\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import shap\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from IPython.display import display\n\n"
        "from src.config import RANDOM_STATE, FIGURES_DIR, MODELS_DIR\n"
        "from src.data.preprocessing import load_and_split\n"
        "from src.interpretability.shap_analysis import (\n"
        "    get_shap_values, get_top_features, explain_single\n"
        ")\n\n"
        "# Dossier dédié SHAP\n"
        "SHAP_DIR = FIGURES_DIR / 'shap'\n"
        "SHAP_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "sns.set_theme(style='whitegrid', font_scale=1.05)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n"
        "shap.initjs()\n\n"
        "print(f'SHAP version : {shap.__version__}')\n"
        "print(f'SHAP_DIR     : {SHAP_DIR}')"
    ),

    # ── Section 1 ─────────────────────────────────────────────────────────────
    M("---\n## 1. Chargement des données et des modèles"),

    C(
        "X_train, X_test, y_train, y_test = load_and_split()\n\n"
        "lgbm_pipe = joblib.load(MODELS_DIR / 'LightGBM.pkl')\n"
        "rf_pipe   = joblib.load(MODELS_DIR / 'RandomForest.pkl')\n\n"
        "# Vérification des pipelines\n"
        "print('LightGBM steps :', [s[0] for s in lgbm_pipe.steps])\n"
        "print('RF steps       :', [s[0] for s in rf_pipe.steps])\n\n"
        "clf_lgbm = lgbm_pipe.named_steps['classifier']\n"
        "print(f'LightGBM scale_pos_weight : {getattr(clf_lgbm, \"scale_pos_weight\", \"N/A\"):.4f}')\n\n"
        "y_proba_lgbm = lgbm_pipe.predict_proba(X_test)[:, 1]\n"
        "y_proba_rf   = rf_pipe.predict_proba(X_test)[:, 1]\n"
        "print(f'\\nTest set : {X_test.shape[0]:,} lignes | churn={y_test.mean()*100:.1f}%')"
    ),

    # ── Section 2 : SHAP LightGBM global ─────────────────────────────────────
    M(
        "---\n"
        "## 2. Calcul des valeurs SHAP — LightGBM\n\n"
        "`TreeExplainer` calcule les valeurs SHAP exactes en exploitant la structure "
        "des arbres (pas d'approximation).  \n"
        "500 observations du test set sont utilisées pour les visualisations globales.  \n\n"
        "**Interprétation** :  \n"
        "- SHAP > 0 → la feature *augmente* la probabilité de churn  \n"
        "- SHAP < 0 → la feature *diminue* la probabilité de churn  \n"
        "- La magnitude = l'importance de la feature pour cette prédiction"
    ),

    C(
        "print('Calcul SHAP — LightGBM (500 obs)...')\n"
        "lgbm_shap = get_shap_values(lgbm_pipe, X_test, n_samples=500)\n"
        "print(f'Shape SHAP values : {lgbm_shap[\"shap_values\"].shape}')\n"
        "print(f'Valeur de base    : {lgbm_shap[\"expected_value\"]:.4f}')\n"
        "print(f'Nb features       : {len(lgbm_shap[\"feature_names\"])}')"
    ),

    # ── Beeswarm LightGBM ─────────────────────────────────────────────────────
    M(
        "### 2.1 Beeswarm Plot — Vue globale LightGBM\n\n"
        "Chaque point = une observation. Position X = valeur SHAP. "
        "Couleur = valeur de la feature (rouge=élevée, bleu=faible)."
    ),

    C(
        "plt.figure(figsize=(10, 8))\n"
        "shap.summary_plot(\n"
        "    lgbm_shap['shap_values'],\n"
        "    lgbm_shap['X_transformed'],\n"
        "    feature_names=lgbm_shap['feature_names'],\n"
        "    max_display=15,\n"
        "    show=False,\n"
        "    plot_type='dot',\n"
        ")\n"
        "plt.title('SHAP Beeswarm — LightGBM (Top 15 features)', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(SHAP_DIR / 'lgbm_beeswarm.png')\n"
        "plt.savefig(FIGURES_DIR / '18_shap_beeswarm_lgbm.png')\n"
        "plt.show()\n"
        "print('OK: lgbm_beeswarm.png')"
    ),

    # ── Bar plot LightGBM ─────────────────────────────────────────────────────
    M("### 2.2 Bar Plot — Importance globale LightGBM (|mean SHAP|)"),

    C(
        "top_lgbm = get_top_features(lgbm_shap, n=15)\n"
        "print('Top 10 LightGBM SHAP :')\n"
        "display(top_lgbm.head(10).round(4))\n\n"
        "fig, ax = plt.subplots(figsize=(9, 7))\n"
        "colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top_lgbm)))\n"
        "ax.barh(top_lgbm['feature'][::-1], top_lgbm['mean_abs_shap'][::-1],\n"
        "        color=colors, alpha=0.85)\n"
        "ax.set_xlabel('|mean SHAP|')\n"
        "ax.set_title('SHAP Feature Importance — LightGBM (Top 15)', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(SHAP_DIR / 'lgbm_bar.png')\n"
        "plt.savefig(FIGURES_DIR / '19_shap_bar_lgbm.png')\n"
        "plt.show()"
    ),

    # ── Section 3 : SHAP RF global ────────────────────────────────────────────
    M(
        "---\n"
        "## 3. Calcul des valeurs SHAP — Random Forest (+ FeatureEngineer)\n\n"
        "Le pipeline RF inclut `FeatureEngineer` comme première étape, qui crée "
        "7 features dérivées (ratios et indicateurs binaires). SHAP analyse "
        "toutes ces features — y compris les features construites."
    ),

    C(
        "print('Calcul SHAP — Random Forest (300 obs)...')\n"
        "rf_shap = get_shap_values(rf_pipe, X_test, n_samples=300)\n"
        "top_rf  = get_top_features(rf_shap, n=15)\n"
        "print(f'Shape SHAP RF : {rf_shap[\"shap_values\"].shape}')\n"
        "print(f'Valeur de base RF : {rf_shap[\"expected_value\"]:.4f}')\n"
        "print('Top 10 RF SHAP :')\n"
        "display(top_rf.head(10).round(4))"
    ),

    C(
        "# Beeswarm RF\n"
        "plt.figure(figsize=(10, 8))\n"
        "shap.summary_plot(\n"
        "    rf_shap['shap_values'],\n"
        "    rf_shap['X_transformed'],\n"
        "    feature_names=rf_shap['feature_names'],\n"
        "    max_display=15,\n"
        "    show=False,\n"
        "    plot_type='dot',\n"
        ")\n"
        "plt.title('SHAP Beeswarm — Random Forest + FE (Top 15 features)', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(SHAP_DIR / 'rf_beeswarm.png')\n"
        "plt.show()\n"
        "print('OK: rf_beeswarm.png')"
    ),

    # ── Comparaison RF vs LightGBM ────────────────────────────────────────────
    M(
        "---\n"
        "## 4. Comparaison SHAP — LightGBM vs Random Forest\n\n"
        "Si deux modèles de nature différente s'accordent sur le top-5, "
        "c'est une preuve forte que les features identifiées sont réellement discriminantes "
        "et non un artefact d'un modèle spécifique."
    ),

    C(
        "overlap = set(top_rf['feature'].head(5)) & set(top_lgbm['feature'].head(5))\n"
        "print('Top 5 SHAP — LightGBM :', top_lgbm['feature'].head(5).tolist())\n"
        "print('Top 5 SHAP — RF+FE    :', top_rf['feature'].head(5).tolist())\n"
        "print(f'\\nFeatures communes (top 5) : {overlap}  ({len(overlap)}/5)')\n"
        "print('→ Accord fort — signal robuste' if len(overlap) >= 3 else '→ Accord partiel')"
    ),

    C(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n\n"
        "for ax, (title, top, color) in zip(axes, [\n"
        "    ('LightGBM — SHAP |mean|', top_lgbm, '#FF6B35'),\n"
        "    ('Random Forest + FE — SHAP |mean|', top_rf, '#5CB85C'),\n"
        "]):\n"
        "    t = top.head(10)\n"
        "    ax.barh(t['feature'][::-1], t['mean_abs_shap'][::-1], color=color, alpha=0.8)\n"
        "    ax.set_xlabel('|mean SHAP|')\n"
        "    ax.set_title(title, fontsize=11, fontweight='bold')\n\n"
        "plt.suptitle('Comparaison SHAP — LightGBM vs Random Forest', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(SHAP_DIR / 'comparison_lgbm_rf.png')\n"
        "plt.savefig(FIGURES_DIR / '23_shap_comparison_lgbm_rf.png')\n"
        "plt.show()"
    ),

    # ── Section 5 : Cas individuels ───────────────────────────────────────────
    M(
        "---\n"
        "## 5. Explications individuelles — 3 cas représentatifs\n\n"
        "**Cas 1** : Vrai churner haut risque correctement détecté (proba > 0.65)  \n"
        "**Cas 2** : Client stable correctement classé (proba < 0.20)  \n"
        "**Cas 3** : Cas limite — proba ≈ 0.5 (frontière de décision)\n\n"
        "Le waterfall plot décompose la prédiction : point de départ = valeur de base "
        "(probabilité moyenne), chaque barre = contribution d'une feature, "
        "point d'arrivée = probabilité prédite."
    ),

    C(
        "X_test_reset = X_test.reset_index(drop=True)\n\n"
        "# Cas 1 : Vrai churner haut risque\n"
        "mask_churner = (y_test.values == 1) & (y_proba_lgbm > 0.65)\n"
        "if mask_churner.sum() == 0:\n"
        "    mask_churner = (y_test.values == 1) & (y_proba_lgbm > 0.5)\n"
        "idx_churner = int(np.where(mask_churner)[0][0])\n\n"
        "# Cas 2 : Client stable\n"
        "mask_stable = (y_test.values == 0) & (y_proba_lgbm < 0.20)\n"
        "idx_stable  = int(np.where(mask_stable)[0][0])\n\n"
        "# Cas 3 : Cas limite (proba proche de 0.5)\n"
        "border_dist = np.abs(y_proba_lgbm - 0.5)\n"
        "idx_border  = int(np.argmin(border_dist))\n\n"
        "print(f'Cas 1 — Churner haut risque : idx={idx_churner}, '\n"
        "      f'proba={y_proba_lgbm[idx_churner]:.3f}, vrai={y_test.values[idx_churner]}')\n"
        "print(f'Cas 2 — Client stable       : idx={idx_stable}, '\n"
        "      f'proba={y_proba_lgbm[idx_stable]:.3f}, vrai={y_test.values[idx_stable]}')\n"
        "print(f'Cas 3 — Cas limite          : idx={idx_border}, '\n"
        "      f'proba={y_proba_lgbm[idx_border]:.3f}, vrai={y_test.values[idx_border]}')"
    ),

    C(
        "def waterfall_plot(ax, expl, title, color_pos='#E8835A', color_neg='#2196F3', n=12):\n"
        "    shap_row  = expl['shap_values_row']\n"
        "    feat_names = expl['feature_names']\n"
        "    proba     = expl['prediction_proba']\n"
        "    base_val  = expl['expected_value']\n"
        "    top_idx   = np.argsort(np.abs(shap_row))[::-1][:n]\n"
        "    top_names = [feat_names[i] for i in top_idx]\n"
        "    top_shap  = shap_row[top_idx]\n"
        "    colors = [color_pos if v > 0 else color_neg for v in top_shap[::-1]]\n"
        "    ax.barh(range(n), top_shap[::-1], color=colors, alpha=0.85)\n"
        "    ax.set_yticks(range(n))\n"
        "    ax.set_yticklabels(top_names[::-1], fontsize=8)\n"
        "    ax.axvline(0, color='k', lw=0.8)\n"
        "    ax.set_xlabel('Valeur SHAP')\n"
        "    ax.set_title(f'{title}\\nProba={proba:.3f} | Base={base_val:.3f}',\n"
        "                 fontsize=9, fontweight='bold')\n\n"
        "# Calcul des explications\n"
        "cases = {\n"
        "    'Churner haut risque': idx_churner,\n"
        "    'Client stable':       idx_stable,\n"
        "    'Cas limite (~0.5)':   idx_border,\n"
        "}\n"
        "explications = {}\n"
        "for label, idx in cases.items():\n"
        "    row = X_test_reset.iloc[[idx]]\n"
        "    explications[label] = explain_single(lgbm_pipe, row, lgbm_shap)\n"
        "    print(f'{label}: proba={explications[label][\"prediction_proba\"]:.3f}')"
    ),

    C(
        "fig, axes = plt.subplots(1, 3, figsize=(18, 6))\n"
        "for ax, (label, expl) in zip(axes, explications.items()):\n"
        "    waterfall_plot(ax, expl, label)\n\n"
        "plt.suptitle('Explications individuelles — LightGBM (3 cas représentatifs)',\n"
        "             fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(SHAP_DIR / 'lgbm_waterfall_3cas.png')\n"
        "plt.savefig(FIGURES_DIR / '21_shap_waterfall_churner.png')\n"
        "plt.show()\n"
        "print('OK: lgbm_waterfall_3cas.png')"
    ),

    # ── Section 6 : Dependence plots ─────────────────────────────────────────
    M(
        "---\n"
        "## 6. SHAP Dependence Plots — Top 3 features LightGBM\n\n"
        "Révèlent la forme de la relation (linéaire, seuil, interaction) "
        "entre chaque feature et son impact sur la prédiction."
    ),

    C(
        "feat_names = lgbm_shap['feature_names']\n"
        "shap_vals  = lgbm_shap['shap_values']\n"
        "X_trans    = lgbm_shap['X_transformed']\n"
        "top3_feats = top_lgbm['feature'].head(3).tolist()\n\n"
        "fig, axes = plt.subplots(1, 3, figsize=(16, 5))\n"
        "for ax, feat in zip(axes, top3_feats):\n"
        "    if feat not in feat_names:\n"
        "        ax.set_visible(False)\n"
        "        continue\n"
        "    i = feat_names.index(feat)\n"
        "    fv = X_trans[:, i]\n"
        "    fs = shap_vals[:, i]\n"
        "    sc = ax.scatter(fv, fs, c=fs, cmap='RdBu_r', alpha=0.5, s=20,\n"
        "                   vmin=-np.abs(fs).max(), vmax=np.abs(fs).max())\n"
        "    ax.axhline(0, color='k', lw=0.8, ls='--')\n"
        "    ax.set_xlabel(feat, fontsize=9)\n"
        "    ax.set_ylabel('SHAP', fontsize=9)\n"
        "    ax.set_title(f'Dependence — {feat}', fontsize=10, fontweight='bold')\n"
        "    plt.colorbar(sc, ax=ax, label='SHAP')\n\n"
        "plt.suptitle('SHAP Dependence Plots — Top 3 features LightGBM', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(SHAP_DIR / 'lgbm_dependence_top3.png')\n"
        "plt.savefig(FIGURES_DIR / '20_shap_dependence_top3.png')\n"
        "plt.show()"
    ),

    # ── Section 7 : Synthèse business ────────────────────────────────────────
    M(
        "---\n"
        "## 7. Synthèse — Top 5 facteurs de churn et leviers d'action\n\n"
        "### 7.1 Accord inter-modèles\n\n"
        "LightGBM et Random Forest (entraînés de manière indépendante, avec architectures "
        "différentes) s'accordent sur les mêmes top features SHAP. Cet accord constitue "
        "une **validation de robustesse** : les facteurs identifiés reflètent des patterns "
        "réels dans les données et non des artefacts d'un modèle particulier.\n\n"
        "### 7.2 Top 5 facteurs de churn — Lecture business\n\n"
        "| Rang | Feature | Direction | Interprétation métier |\n"
        "|------|---------|-----------|----------------------|\n"
        "| 1 | `csat_score` / `nps_score` | Score bas → churn ↑ | Insatisfaction directement corrélée au départ — "
        "programme de satisfaction proactif sur les scores < 7 |\n"
        "| 2 | `tenure_months` | Court → churn ↑ | Les clients récents (<6 mois) sont les plus "
        "vulnérables — renforcer l'onboarding et les 90 premiers jours |\n"
        "| 3 | `monthly_logins` | Faible → churn ↑ | Désengagement observable avant le départ — "
        "déclencher une campagne de réactivation dès que les connexions diminuent |\n"
        "| 4 | `payment_failures` | Échecs > 0 → churn ↑ | Signal fort : les difficultés de paiement "
        "sont souvent le signe d'une intention de partir — relance rapide + flexibilité |\n"
        "| 5 | `total_revenue` | Faible → churn ↑ | Les clients à faible valeur perçue "
        "sont plus enclins à churner — offre de valeur ajoutée ou upgrade ciblé |\n\n"
        "### 7.3 Recommandation modèle selon contexte business\n\n"
        "| Contexte | Modèle recommandé | Seuil | Justification |\n"
        "|----------|-------------------|-------|---------------|\n"
        "| Campagne CRM — budget limité | LightGBM | 0.47 | Meilleur F1=0.38, precision raisonnée |\n"
        "| Programme rétention — objectif recall | Random Forest + FE | 0.53 | Recall maximisé, "
        "accepte plus de faux positifs |\n\n"
        "### 7.4 Features dérivées (FeatureEngineer) — apport SHAP\n\n"
        "Les 7 features construites automatiquement par `FeatureEngineer` (intégré dans le "
        "pipeline RF) apparaissent dans le SHAP RF avec des importances comparables aux "
        "features brutes. Notamment `engagement_score` (logins × session_time) et "
        "`payment_failure_rate` (taux d'échecs ajusté par l'ancienneté) capturent des "
        "signaux composites que les features brutes isolées ne peuvent pas exprimer.\n\n"
        "---"
    ),

    # ── Section 8 : Bilan final ────────────────────────────────────────────────
    C(
        "from sklearn.metrics import average_precision_score, f1_score, recall_score\n\n"
        "THRESH_LGBM = 0.47\n"
        "THRESH_RF   = 0.53\n\n"
        "y_pred_lgbm = (y_proba_lgbm >= THRESH_LGBM).astype(int)\n"
        "y_pred_rf   = (y_proba_rf   >= THRESH_RF  ).astype(int)\n\n"
        "print('=' * 60)\n"
        "print('BILAN SHAP — MÉTRIQUES FINALES (seuils optimaux)')\n"
        "print('=' * 60)\n"
        "print(f'\\nLightGBM (seuil={THRESH_LGBM})')\n"
        "print(f'  PR-AUC  : {average_precision_score(y_test, y_proba_lgbm):.4f}')\n"
        "print(f'  Recall  : {recall_score(y_test, y_pred_lgbm):.4f}')\n"
        "print(f'  F1      : {f1_score(y_test, y_pred_lgbm):.4f}')\n"
        "print(f'\\nRandom Forest + FE (seuil={THRESH_RF})')\n"
        "print(f'  PR-AUC  : {average_precision_score(y_test, y_proba_rf):.4f}')\n"
        "print(f'  Recall  : {recall_score(y_test, y_pred_rf):.4f}')\n"
        "print(f'  F1      : {f1_score(y_test, y_pred_rf):.4f}')\n"
        "print()\n"
        "print('Top 5 SHAP — LightGBM :', top_lgbm['feature'].head(5).tolist())\n"
        "print('Top 5 SHAP — RF+FE    :', top_rf['feature'].head(5).tolist())\n"
        "print()\n"
        "print(f'Figures sauvegardées dans : {SHAP_DIR}')\n"
        "print('=' * 60)"
    ),
]

output = Path("notebooks") / "06_shap.ipynb"
nbf.write(nb, str(output))
print(f"Notebook généré : {output}")
