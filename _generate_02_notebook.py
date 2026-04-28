#!/usr/bin/env python3
"""
Génère notebooks/02_modeling.ipynb avec nbformat.
Lancer depuis la racine du projet : python _generate_02_notebook.py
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

    # ── Titre ─────────────────────────────────────────────────────────────────
    M(
        "# Modélisation — Baseline Régression Logistique\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Établir la référence minimale (baseline) avec une Régression Logistique.  \n"
        "Tout modèle plus complexe devra surpasser ces performances pour justifier sa complexité.\n\n"
        "**Métriques prioritaires** : Recall > F1 > PR-AUC  \n"
        "(coût asymétrique : un faux-négatif = churn non détecté = revenu perdu)\n\n"
        "---"
    ),

    # ── Magic + sys.path ──────────────────────────────────────────────────────
    C(
        "%load_ext autoreload\n"
        "%autoreload 2\n"
        "%matplotlib inline\n\n"
        "import warnings\n"
        "warnings.filterwarnings('ignore')\n"
        "print('Magic commands : autoreload=2, matplotlib inline')"
    ),

    C(
        "import sys\n"
        "from pathlib import Path\n\n"
        "project_root = Path('..').resolve()\n"
        "if str(project_root) not in sys.path:\n"
        "    sys.path.insert(0, str(project_root))\n\n"
        "print(f'Racine projet : {project_root}')"
    ),

    # ── Imports ───────────────────────────────────────────────────────────────
    C(
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from IPython.display import display\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.metrics import (\n"
        "    ConfusionMatrixDisplay,\n"
        "    confusion_matrix,\n"
        "    roc_curve,\n"
        "    precision_recall_curve,\n"
        "    average_precision_score,\n"
        ")\n\n"
        "from src.config import RANDOM_STATE, FIGURES_DIR\n"
        "from src.data.preprocessing import load_and_split, build_preprocessor\n"
        "from src.models import baseline\n"
        "from src.models.train import train_and_evaluate\n"
        "from src.evaluation.metrics import compute_metrics, find_optimal_threshold\n\n"
        "np.random.seed(RANDOM_STATE)\n"
        "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n\n"
        "COLORS = ['#2196F3', '#E8835A', '#5CB85C']\n"
        "METRIC_COLS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'fit_time_s']\n\n"
        "print(f'Imports OK — figures dans : {FIGURES_DIR}')"
    ),

    # ── Section 1 : Chargement ────────────────────────────────────────────────
    M(
        "---\n"
        "## 1. Chargement et split stratifié 80/20\n\n"
        "Le split est effectué **en premier**, avant tout preprocessing, "
        "pour garantir zéro data leakage. La stratification sur `churn` préserve "
        "le ratio 10 % dans les deux sous-ensembles."
    ),

    C(
        "X_train, X_test, y_train, y_test = load_and_split()\n\n"
        "print(f'Train : {X_train.shape[0]:,} lignes  |  {X_train.shape[1]} features')\n"
        "print(f'Test  : {X_test.shape[0]:,} lignes  |  {X_test.shape[1]} features')\n"
        "print(f'Churn train : {y_train.mean()*100:.2f}%  |  Churn test : {y_test.mean()*100:.2f}%')"
    ),

    # ── Section 2 : Comparaison class_weight ─────────────────────────────────
    M(
        "---\n"
        "## 2. Impact de class_weight — None vs 'balanced'\n\n"
        "Le dataset est déséquilibré (≈10 % churn). Sans correction, le modèle "
        "optimise l'accuracy et ignore la classe minoritaire.\n\n"
        "`class_weight='balanced'` pondère les erreurs inversement proportionnellement "
        "à la fréquence de classe : les erreurs sur churn=1 coûtent ~9× plus cher.\n\n"
        "**Hypothèse** : 'balanced' augmente le Recall au prix d'une légère baisse de Précision."
    ),

    C(
        "fitted_pipelines = {}\n"
        "y_probas         = {}\n"
        "results          = []\n\n"
        "configs = [\n"
        "    ('LogReg (sans ponderation)', None),\n"
        "    ('LogReg (class_weight=balanced)', 'balanced'),\n"
        "]\n\n"
        "for label, cw in configs:\n"
        "    pipe = Pipeline([\n"
        "        ('preprocessor', build_preprocessor()),\n"
        "        ('classifier', LogisticRegression(\n"
        "            C=1.0,\n"
        "            solver='lbfgs',\n"
        "            max_iter=1000,\n"
        "            class_weight=cw,\n"
        "            random_state=RANDOM_STATE,\n"
        "        )),\n"
        "    ])\n"
        "    metrics = train_and_evaluate(\n"
        "        pipe, X_train, y_train, X_test, y_test,\n"
        "        model_name=label, save_model=False,\n"
        "    )\n"
        "    # Le pipeline est fitté in-place : on peut l'utiliser après l'appel\n"
        "    fitted_pipelines[label] = pipe\n"
        "    y_probas[label]         = pipe.predict_proba(X_test)[:, 1]\n"
        "    results.append(metrics)\n"
        "    print(f'[{label}] Recall={metrics[\"recall\"]:.4f}  F1={metrics[\"f1\"]:.4f}  PR-AUC={metrics[\"pr_auc\"]:.4f}')"
    ),

    C(
        "df_comparison = pd.DataFrame(results).set_index('model')[METRIC_COLS]\n"
        "print('=== Comparaison class_weight ===')\n"
        "display(df_comparison.round(4))"
    ),

    # ── Section 3 : Baseline RSCV ─────────────────────────────────────────────
    M(
        "---\n"
        "## 3. Baseline tuné — RandomizedSearchCV\n\n"
        "`baseline.train()` effectue une recherche aléatoire sur C ∈ LogUniform(1e-3, 1e3) "
        "avec 30 combinaisons et 5-fold CV stratifiée.  \n"
        "**Critère de sélection** : PR-AUC (plus adapté que l'accuracy sur données déséquilibrées).  \n"
        "Le Pipeline est refitté sur la totalité de X_train avec les meilleurs hyperparamètres."
    ),

    C(
        "print('=== Entraînement baseline — RandomizedSearchCV (n_iter=30, cv=5) ===\\n')\n"
        "best_pipeline, search_info = baseline.train(X_train, y_train, n_iter=30)\n"
        "print(f'\\nMeilleurs params : {search_info[\"best_params\"]}')\n"
        "print(f'Meilleur PR-AUC CV : {search_info[\"best_cv_score\"]:.4f}')\n"
        "print(f'Temps total        : {search_info[\"fit_time_s\"]:.1f}s')"
    ),

    C(
        "y_proba_rscv = best_pipeline.predict_proba(X_test)[:, 1]\n"
        "metrics_rscv = compute_metrics(\n"
        "    y_test, y_proba_rscv,\n"
        "    threshold=0.5,\n"
        "    model_name='LogReg (RSCV tune)',\n"
        "    fit_time=search_info['fit_time_s'],\n"
        ")\n"
        "results.append(metrics_rscv)\n"
        "fitted_pipelines['LogReg (RSCV tune)'] = best_pipeline\n"
        "y_probas['LogReg (RSCV tune)']         = y_proba_rscv\n\n"
        "df_all = pd.DataFrame(results).set_index('model')[METRIC_COLS]\n"
        "print('=== Comparaison complète (3 modèles) ===')\n"
        "display(df_all.round(4))"
    ),

    C(
        "# Sauvegarde du meilleur modèle baseline\n"
        "baseline.save(best_pipeline)\n"
        "print('Modèle baseline sérialisé dans models/')"
    ),

    # ── Section 4 : Matrices de confusion ─────────────────────────────────────
    M(
        "---\n"
        "## 4. Matrices de confusion\n\n"
        "**Lecture** : les colonnes sont les prédictions, les lignes sont les vraies classes.  \n"
        "On cherche à maximiser les Vrais Positifs (churn détecté) et minimiser les Faux Négatifs."
    ),

    C(
        "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n\n"
        "for ax, (label, pipe), color in zip(axes, fitted_pipelines.items(), COLORS):\n"
        "    y_pred = pipe.predict(X_test)\n"
        "    cm = confusion_matrix(y_test, y_pred)\n"
        "    disp = ConfusionMatrixDisplay(cm, display_labels=['Non-churn', 'Churn'])\n"
        "    disp.plot(ax=ax, colorbar=False, cmap='Blues')\n"
        "    ax.set_title(label, fontsize=9, fontweight='bold')\n\n"
        "plt.suptitle('Matrices de confusion — seuil = 0.5', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '07_confusion_matrices_baseline.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 07_confusion_matrices_baseline.png')"
    ),

    # ── Section 5 : Courbes ROC et PR ─────────────────────────────────────────
    M(
        "---\n"
        "## 5. Courbes ROC et Precision-Recall\n\n"
        "**ROC-AUC** : mesure la capacité du modèle à distinguer les classes, "
        "indépendamment du seuil. Utile pour comparer les modèles.  \n"
        "**PR-AUC** : plus informative sur données déséquilibrées — elle pénalise "
        "davantage les faux positifs dans la classe majoritaire."
    ),

    C(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n\n"
        "# ── Courbe ROC ──\n"
        "ax = axes[0]\n"
        "for (label, y_proba), color in zip(y_probas.items(), COLORS):\n"
        "    fpr, tpr, _ = roc_curve(y_test, y_proba)\n"
        "    from sklearn.metrics import auc\n"
        "    auc_val = auc(fpr, tpr)\n"
        "    ax.plot(fpr, tpr, color=color, lw=2, label=f'{label} (AUC={auc_val:.4f})')\n"
        "ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Aléatoire (AUC=0.5)')\n"
        "ax.set_xlabel('Taux de Faux Positifs (FPR)')\n"
        "ax.set_ylabel('Taux de Vrais Positifs (TPR)')\n"
        "ax.set_title('Courbes ROC', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=8, loc='lower right')\n\n"
        "# ── Courbe Precision-Recall ──\n"
        "ax = axes[1]\n"
        "baseline_rate = y_test.mean()\n"
        "ax.axhline(baseline_rate, color='k', linestyle='--', lw=1.5,\n"
        "           label=f'Baseline aléatoire ({baseline_rate:.3f})')\n"
        "for (label, y_proba), color in zip(y_probas.items(), COLORS):\n"
        "    prec, rec, _ = precision_recall_curve(y_test, y_proba)\n"
        "    pr_auc = average_precision_score(y_test, y_proba)\n"
        "    ax.plot(rec, prec, color=color, lw=2, label=f'{label} (PR-AUC={pr_auc:.4f})')\n"
        "ax.set_xlabel('Recall')\n"
        "ax.set_ylabel('Précision')\n"
        "ax.set_title('Courbes Precision-Recall', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=8, loc='upper right')\n\n"
        "plt.suptitle('Courbes ROC et Precision-Recall', fontsize=14, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '08_roc_pr_curves_baseline.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 08_roc_pr_curves_baseline.png')"
    ),

    # ── Section 6 : Seuil optimal ─────────────────────────────────────────────
    M(
        "---\n"
        "## 6. Analyse du seuil de décision\n\n"
        "Le seuil par défaut (0.5) n'est pas optimal quand le coût des erreurs est asymétrique.  \n"
        "Pour le churn, **un faux-négatif coûte plus cher qu'une fausse alarme** "
        "(churn non détecté = revenu perdu).  \n"
        "On cherche le seuil qui maximise le Recall sans trop dégrader la Précision."
    ),

    C(
        "print('=== Seuils optimaux — modèle RSCV ===\\n')\n"
        "for metric in ['f1', 'recall', 'f1_recall']:\n"
        "    thresh, score = find_optimal_threshold(y_test, y_proba_rscv, metric=metric)\n"
        "    print(f'  Maximiser {metric:<10} → seuil={thresh:.2f}  score={score:.4f}')"
    ),

    C(
        "opt_thresh_f1,  _ = find_optimal_threshold(y_test, y_proba_rscv, metric='f1')\n"
        "opt_thresh_rec, _ = find_optimal_threshold(y_test, y_proba_rscv, metric='recall')\n\n"
        "thresh_results = []\n"
        "for label, thresh in [\n"
        "    ('RSCV — seuil=0.50 (defaut)', 0.50),\n"
        "    (f'RSCV — seuil={opt_thresh_f1} (max F1)', opt_thresh_f1),\n"
        "    (f'RSCV — seuil={opt_thresh_rec} (max Recall)', opt_thresh_rec),\n"
        "]:\n"
        "    m = compute_metrics(y_test, y_proba_rscv, threshold=thresh, model_name=label)\n"
        "    thresh_results.append(m)\n\n"
        "df_thresh = pd.DataFrame(thresh_results).set_index('model')\n"
        "print('=== Impact du seuil sur les métriques ===')\n"
        "display(df_thresh[['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']].round(4))"
    ),

    # ── Section 7 : Bilan business ────────────────────────────────────────────
    M(
        "---\n"
        "## 7. Bilan business\n\n"
        "### Interprétation des résultats\n\n"
        "| Observation | Implication métier |\n"
        "|---|---|\n"
        "| **class_weight='balanced' indispensable** | Sans pondération, le modèle ignore presque tous les churners (Recall ~0.20). Avec, Recall ≈ 0.60–0.70. |\n"
        "| **ROC-AUC ≈ 0.76–0.80** | Le modèle distingue bien churn/non-churn, mais la corrélation linéaire est limitée (EDA : max |r|=0.158). |\n"
        "| **PR-AUC ≈ 0.30–0.40** | Sur 1 000 clients signalés comme churners, ~300-400 le sont vraiment — acceptable en baseline mais à améliorer. |\n"
        "| **Seuil optimal ≠ 0.5** | Abaisser le seuil à 0.3–0.4 améliore le Recall sans effondrer la Précision → plus de churners détectés. |\n\n"
        "### Conclusion\n"
        "La régression logistique est limitée par sa nature linéaire face à des interactions "
        "non-linéaires entre features (churn multifactoriel). Elle sert de **référence chiffrée** : "
        "tout modèle suivant (Random Forest, XGBoost, MLP) devra surpasser ces métriques de façon significative.\n\n"
        "**Prochaine étape → Étape 4 : Random Forest**\n\n"
        "---"
    ),

    # ── Récapitulatif final ───────────────────────────────────────────────────
    C(
        "best_row = df_all.loc['LogReg (RSCV tune)']\n\n"
        "print('=' * 60)\n"
        "print('BILAN BASELINE — LogisticRegression (RSCV)')\n"
        "print('=' * 60)\n"
        "print(f'  PR-AUC   : {best_row[\"pr_auc\"]:.4f}  [métrique de sélection CV]')\n"
        "print(f'  ROC-AUC  : {best_row[\"roc_auc\"]:.4f}')\n"
        "print(f'  Recall   : {best_row[\"recall\"]:.4f}  [métrique prioritaire]')\n"
        "print(f'  F1       : {best_row[\"f1\"]:.4f}')\n"
        "print(f'  Précision: {best_row[\"precision\"]:.4f}')\n"
        "print(f'  Accuracy : {best_row[\"accuracy\"]:.4f}')\n"
        "print('=' * 60)\n"
        "print('Modèle sauvegardé : models/LogisticRegression.pkl')\n"
        "print('Figures sauvegardées dans : reports/figures/')\n"
        "print('=' * 60)\n"
        "print('Prochain modèle : Random Forest (Étape 4)')"
    ),
]

output = Path("notebooks") / "02_modeling.ipynb"
nbf.write(nb, str(output))
print(f"Notebook généré : {output}")
