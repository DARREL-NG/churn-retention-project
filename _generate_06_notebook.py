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
        "# Interprétabilité — SHAP\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Expliquer les prédictions de LightGBM (meilleur modèle) "
        "à deux niveaux :\n"
        "- **Global** : quelles features influencent le churn en général ?\n"
        "- **Local** : pourquoi ce client spécifique est-il prédit churner ?\n\n"
        "**Modèle analysé** : LightGBM (PR-AUC=0.306, Recall=0.696, F1=0.368)  \n"
        "**Comparaison** : Random Forest pour valider la robustesse des insights\n\n"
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
        "import matplotlib.colors as mcolors\n"
        "import seaborn as sns\n"
        "from IPython.display import display\n\n"
        "from src.config import RANDOM_STATE, FIGURES_DIR, MODELS_DIR\n"
        "from src.data.preprocessing import load_and_split\n"
        "from src.interpretability.shap_analysis import (\n"
        "    get_shap_values, get_top_features, explain_single\n"
        ")\n\n"
        "sns.set_theme(style='whitegrid', font_scale=1.05)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n"
        "shap.initjs()\n\n"
        "print(f'SHAP version : {shap.__version__}')\n"
        "print(f'Imports OK')"
    ),

    # ── Section 1 : Données + modèles ────────────────────────────────────────
    M("---\n## 1. Chargement des données et des modèles"),

    C(
        "X_train, X_test, y_train, y_test = load_and_split()\n\n"
        "lgbm_pipe = joblib.load(MODELS_DIR / 'LightGBM.pkl')\n"
        "rf_pipe   = joblib.load(MODELS_DIR / 'RandomForest.pkl')\n\n"
        "print(f'Test set : {X_test.shape[0]:,} lignes  |  ')\n"
        "print('LightGBM et Random Forest chargés.')"
    ),

    # ── Section 2 : Calcul SHAP LightGBM ─────────────────────────────────────
    M(
        "---\n"
        "## 2. Calcul des valeurs SHAP — LightGBM\n\n"
        "`TreeExplainer` calcule les valeurs SHAP exactes en exploitant la structure "
        "des arbres de décision — bien plus rapide que `KernelExplainer`.  \n"
        "**500 observations** du test set sont utilisées pour les visualisations globales.  \n\n"
        "**Interprétation SHAP** : pour chaque observation, chaque feature reçoit une valeur "
        "SHAP = sa contribution marginale à la prédiction par rapport à la valeur de base.  \n"
        "Valeur SHAP > 0 → augmente la probabilité de churn.  \n"
        "Valeur SHAP < 0 → diminue la probabilité de churn."
    ),

    C(
        "print('Calcul des valeurs SHAP — LightGBM (500 observations)...')\n"
        "lgbm_shap = get_shap_values(lgbm_pipe, X_test, n_samples=500)\n"
        "print(f'Shape SHAP values : {lgbm_shap[\"shap_values\"].shape}')\n"
        "print(f'Valeur de base    : {lgbm_shap[\"expected_value\"]:.4f}')\n"
        "print(f'Nb features       : {len(lgbm_shap[\"feature_names\"])}')"
    ),

    # ── Section 3 : Summary plot beeswarm ─────────────────────────────────────
    M(
        "---\n"
        "## 3. SHAP Summary Plot (Beeswarm) — Vue globale\n\n"
        "Chaque point = une observation.  \n"
        "Position sur l'axe X = valeur SHAP (impact sur la prédiction).  \n"
        "Couleur = valeur de la feature (rouge = élevée, bleu = faible).  \n\n"
        "**Ce graphique répond à** : quelles features poussent le modèle vers churn=1 ?"
    ),

    C(
        "fig, ax = plt.subplots(figsize=(10, 8))\n"
        "shap.summary_plot(\n"
        "    lgbm_shap['shap_values'],\n"
        "    lgbm_shap['X_transformed'],\n"
        "    feature_names=lgbm_shap['feature_names'],\n"
        "    max_display=20,\n"
        "    show=False,\n"
        "    plot_type='dot',\n"
        ")\n"
        "plt.title('SHAP Beeswarm — LightGBM (Top 20 features)', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '18_shap_beeswarm_lgbm.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 18_shap_beeswarm_lgbm.png')"
    ),

    # ── Section 4 : Bar plot importance SHAP ──────────────────────────────────
    M(
        "---\n"
        "## 4. SHAP Bar Plot — Importance globale (|mean SHAP|)\n\n"
        "L'importance SHAP = moyenne des valeurs absolues sur l'ensemble des observations.  \n"
        "C'est une mesure de l'impact moyen de chaque feature — comparable à l'importance "
        "Gini de la section 4 du notebook RF et à l'importance Gain de LightGBM."
    ),

    C(
        "top_features = get_top_features(lgbm_shap, n=20)\n"
        "print('Top 10 features — importance SHAP (|mean|) :')\n"
        "display(top_features.head(10).round(4))\n\n"
        "fig, ax = plt.subplots(figsize=(9, 7))\n"
        "colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top_features)))\n"
        "ax.barh(top_features['feature'][::-1], top_features['mean_abs_shap'][::-1],\n"
        "        color=colors, alpha=0.85)\n"
        "ax.set_xlabel('Valeur SHAP moyenne |mean|SHAP|')\n"
        "ax.set_title('SHAP Feature Importance — LightGBM', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '19_shap_bar_lgbm.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 19_shap_bar_lgbm.png')"
    ),

    # ── Section 5 : Dependence plots ──────────────────────────────────────────
    M(
        "---\n"
        "## 5. SHAP Dependence Plots — Top 3 features\n\n"
        "Pour chaque feature, on affiche la valeur SHAP en fonction de la valeur "
        "de la feature. La couleur représente la feature d'interaction choisie automatiquement "
        "par SHAP (la feature la plus corrélée au résidu).  \n\n"
        "Ces graphiques révèlent : y a-t-il un seuil ? une relation linéaire ? "
        "une interaction forte avec une autre feature ?"
    ),

    C(
        "top3 = top_features['feature'].head(3).tolist()\n"
        "feat_names = lgbm_shap['feature_names']\n"
        "shap_vals  = lgbm_shap['shap_values']\n"
        "X_trans    = lgbm_shap['X_transformed']\n\n"
        "fig, axes = plt.subplots(1, 3, figsize=(16, 5))\n\n"
        "for ax, feat in zip(axes, top3):\n"
        "    if feat not in feat_names:\n"
        "        ax.set_visible(False)\n"
        "        continue\n"
        "    feat_idx = feat_names.index(feat)\n"
        "    feat_vals = X_trans[:, feat_idx]\n"
        "    feat_shap = shap_vals[:, feat_idx]\n"
        "    sc = ax.scatter(feat_vals, feat_shap, c=feat_shap, cmap='RdBu_r',\n"
        "                    alpha=0.5, s=20, vmin=-abs(feat_shap).max(),\n"
        "                    vmax=abs(feat_shap).max())\n"
        "    ax.axhline(0, color='k', lw=0.8, ls='--')\n"
        "    ax.set_xlabel(feat, fontsize=10)\n"
        "    ax.set_ylabel('Valeur SHAP', fontsize=9)\n"
        "    ax.set_title(f'Dependence — {feat}', fontsize=10, fontweight='bold')\n"
        "    plt.colorbar(sc, ax=ax, label='SHAP')\n\n"
        "plt.suptitle('SHAP Dependence Plots — Top 3 features', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '20_shap_dependence_top3.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 20_shap_dependence_top3.png')"
    ),

    # ── Section 6 : Explication individuelle ──────────────────────────────────
    M(
        "---\n"
        "## 6. Explications individuelles — Waterfall Plot\n\n"
        "Le waterfall plot décompose la prédiction d'un client individuel :  \n"
        "- **Point de départ** : valeur de base (probabilité moyenne de churn du modèle)  \n"
        "- **Chaque barre** : contribution positive (rouge) ou négative (bleu) d'une feature  \n"
        "- **Point d'arrivée** : probabilité de churn prédite pour ce client\n\n"
        "**Usage métier** : expliquer à un commercial pourquoi un client est signalé à risque."
    ),

    C(
        "# Trouver un vrai churner bien prédit (probabilité > 0.6)\n"
        "preprocessor  = lgbm_pipe.named_steps['preprocessor']\n"
        "classifier    = lgbm_pipe.named_steps['classifier']\n"
        "y_proba_all   = lgbm_pipe.predict_proba(X_test)[:, 1]\n\n"
        "churner_mask   = (y_test.values == 1) & (y_proba_all > 0.6)\n"
        "non_churn_mask = (y_test.values == 0) & (y_proba_all < 0.2)\n\n"
        "idx_churner   = np.where(churner_mask)[0][0]   if churner_mask.sum()   > 0 else 0\n"
        "idx_non_churn = np.where(non_churn_mask)[0][0] if non_churn_mask.sum() > 0 else 1\n\n"
        "print(f'Client churner analysé    — index {idx_churner} : '\n"
        "      f'proba={y_proba_all[idx_churner]:.3f}, vrai={y_test.values[idx_churner]}')\n"
        "print(f'Client non-churner analysé — index {idx_non_churn} : '\n"
        "      f'proba={y_proba_all[idx_non_churn]:.3f}, vrai={y_test.values[idx_non_churn]}')"
    ),

    C(
        "# Waterfall — client churner\n"
        "X_test_reset = X_test.reset_index(drop=True)\n"
        "row_churner  = X_test_reset.iloc[[idx_churner]]\n\n"
        "expl_churner = explain_single(lgbm_pipe, row_churner, lgbm_shap)\n\n"
        "feat_names  = expl_churner['feature_names']\n"
        "shap_row    = expl_churner['shap_values_row']\n"
        "proba_churn = expl_churner['prediction_proba']\n"
        "base_val    = expl_churner['expected_value']\n\n"
        "# Top 12 contributions\n"
        "top_idx   = np.argsort(np.abs(shap_row))[::-1][:12]\n"
        "top_names = [feat_names[i] for i in top_idx]\n"
        "top_shap  = shap_row[top_idx]\n\n"
        "fig, ax = plt.subplots(figsize=(9, 5))\n"
        "colors = ['#E8835A' if v > 0 else '#2196F3' for v in top_shap[::-1]]\n"
        "ax.barh(range(12), top_shap[::-1], color=colors, alpha=0.85)\n"
        "ax.set_yticks(range(12))\n"
        "ax.set_yticklabels(top_names[::-1], fontsize=9)\n"
        "ax.axvline(0, color='k', lw=0.8)\n"
        "ax.set_xlabel('Valeur SHAP (impact sur la prédiction)')\n"
        "ax.set_title(\n"
        "    f'Explication individuelle — Client CHURNER\\n'\n"
        "    f'Proba churn = {proba_churn:.3f} | Base = {base_val:.3f}',\n"
        "    fontsize=11, fontweight='bold'\n"
        ")\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '21_shap_waterfall_churner.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 21_shap_waterfall_churner.png')"
    ),

    C(
        "# Waterfall — client non-churner\n"
        "row_non_churn    = X_test_reset.iloc[[idx_non_churn]]\n"
        "expl_non_churn   = explain_single(lgbm_pipe, row_non_churn, lgbm_shap)\n\n"
        "shap_row_nc  = expl_non_churn['shap_values_row']\n"
        "proba_nc     = expl_non_churn['prediction_proba']\n\n"
        "top_idx_nc   = np.argsort(np.abs(shap_row_nc))[::-1][:12]\n"
        "top_names_nc = [expl_non_churn['feature_names'][i] for i in top_idx_nc]\n"
        "top_shap_nc  = shap_row_nc[top_idx_nc]\n\n"
        "fig, ax = plt.subplots(figsize=(9, 5))\n"
        "colors_nc = ['#E8835A' if v > 0 else '#2196F3' for v in top_shap_nc[::-1]]\n"
        "ax.barh(range(12), top_shap_nc[::-1], color=colors_nc, alpha=0.85)\n"
        "ax.set_yticks(range(12))\n"
        "ax.set_yticklabels(top_names_nc[::-1], fontsize=9)\n"
        "ax.axvline(0, color='k', lw=0.8)\n"
        "ax.set_xlabel('Valeur SHAP (impact sur la prédiction)')\n"
        "ax.set_title(\n"
        "    f'Explication individuelle — Client NON-CHURNER\\n'\n"
        "    f'Proba churn = {proba_nc:.3f} | Base = {base_val:.3f}',\n"
        "    fontsize=11, fontweight='bold'\n"
        ")\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '22_shap_waterfall_non_churner.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 22_shap_waterfall_non_churner.png')"
    ),

    # ── Section 7 : Comparaison RF ────────────────────────────────────────────
    M(
        "---\n"
        "## 7. Validation croisée — Random Forest SHAP vs LightGBM SHAP\n\n"
        "Si deux modèles de nature différente s'accordent sur le top-5 SHAP, "
        "c'est une preuve forte que les features identifiées sont réellement "
        "discriminantes — et non un artefact d'un modèle spécifique."
    ),

    C(
        "print('Calcul des valeurs SHAP — Random Forest (300 observations)...')\n"
        "rf_shap = get_shap_values(rf_pipe, X_test, n_samples=300)\n"
        "top_rf   = get_top_features(rf_shap,   n=10)\n"
        "top_lgbm = get_top_features(lgbm_shap, n=10)\n\n"
        "print('Top 5 SHAP — Random Forest :', top_rf['feature'].head(5).tolist())\n"
        "print('Top 5 SHAP — LightGBM     :', top_lgbm['feature'].head(5).tolist())\n\n"
        "overlap = set(top_rf['feature'].head(5)) & set(top_lgbm['feature'].head(5))\n"
        "print(f'\\nFeatures communes (top 5) : {overlap}  ({len(overlap)}/5)')\n"
        "if len(overlap) >= 3:\n"
        "    print('→ Accord fort — signal robuste pour le rapport')\n"
        "else:\n"
        "    print('→ Accord partiel — analyser les divergences')"
    ),

    C(
        "# Bar plot comparatif RF vs LightGBM\n"
        "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n\n"
        "for ax, (title, top, color) in zip(axes, [\n"
        "    ('LightGBM — SHAP |mean|', top_lgbm, '#FF6B35'),\n"
        "    ('Random Forest — SHAP |mean|', top_rf, '#5CB85C'),\n"
        "]):\n"
        "    top10 = top.head(10)\n"
        "    ax.barh(top10['feature'][::-1], top10['mean_abs_shap'][::-1],\n"
        "            color=color, alpha=0.8)\n"
        "    ax.set_xlabel('|mean SHAP|')\n"
        "    ax.set_title(title, fontsize=11, fontweight='bold')\n\n"
        "plt.suptitle('Comparaison SHAP — LightGBM vs Random Forest', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '23_shap_comparison_lgbm_rf.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 23_shap_comparison_lgbm_rf.png')"
    ),

    # ── Section 8 : Bilan ────────────────────────────────────────────────────
    M(
        "---\n"
        "## 8. Bilan business — Leviers d'action\n\n"
        "### Top features SHAP — Interprétation métier\n\n"
        "| Feature | Direction churn | Levier d'action |\n"
        "|---|---|---|\n"
        "| `csat_score` / `nps_score` | Score bas → churn | Programme satisfaction proactif |\n"
        "| `tenure_months` | Récent → churn | Onboarding renforcé (3 premiers mois) |\n"
        "| `monthly_logins` | Peu actif → churn | Campagne de réengagement |\n"
        "| `payment_failures` | Échecs → churn | Relance paiement + flexibilité |\n"
        "| `total_revenue` | Faible revenu → churn | Offre upgrade ciblée |\n\n"
        "### Utilisation dans le dashboard\n"
        "Les fonctions `get_shap_values()` et `explain_single()` de "
        "`src/interpretability/shap_analysis.py` sont directement appelées "
        "dans le dashboard Streamlit pour générer des explications en temps réel.\n\n"
        "**Prochaine étape → Dashboard Streamlit**\n\n"
        "---"
    ),

    C(
        "print('=' * 60)\n"
        "print('BILAN SHAP — LightGBM')\n"
        "print('=' * 60)\n"
        "print(f'Valeur de base (expected_value) : {lgbm_shap[\"expected_value\"]:.4f}')\n"
        "print(f'Nb observations analysées       : {lgbm_shap[\"shap_values\"].shape[0]}')\n"
        "print(f'Nb features                     : {lgbm_shap[\"shap_values\"].shape[1]}')\n"
        "print()\n"
        "print('Top 10 features (importance SHAP) :')\n"
        "for _, row in get_top_features(lgbm_shap, n=10).iterrows():\n"
        "    print(f'  {row[\"feature\"]:<35} {row[\"mean_abs_shap\"]:.4f}')\n"
        "print('=' * 60)\n"
        "print('Figures sauvegardées dans reports/figures/')\n"
        "print('Module réutilisable : src/interpretability/shap_analysis.py')\n"
        "print('Prochain livrable   : Dashboard Streamlit')\n"
        "print('=' * 60)"
    ),
]

output = Path("notebooks") / "06_shap.ipynb"
nbf.write(nb, str(output))
print(f"Notebook généré : {output}")
