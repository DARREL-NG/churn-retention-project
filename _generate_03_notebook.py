#!/usr/bin/env python3
"""
Génère notebooks/03_modeling_rf.ipynb avec nbformat.
Lancer depuis la racine du projet : python _generate_03_notebook.py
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
        "# Modélisation — Random Forest\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Surpasser le baseline (LogReg RSCV) avec un modèle d'ensemble "
        "capable de capturer les interactions non-linéaires entre features.  \n"
        "Le signal EDA (max |r| = 0.158) indique que la frontière de décision n'est pas linéaire "
        "→ les arbres sont justifiés.\n\n"
        "**Métriques cibles** : Recall > 0.647, F1 > 0.285, PR-AUC > 0.243 (baseline)\n\n"
        "---"
    ),

    # ── Magic + sys.path ──────────────────────────────────────────────────────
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

    # ── Imports ───────────────────────────────────────────────────────────────
    C(
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from IPython.display import display\n"
        "from sklearn.metrics import (\n"
        "    ConfusionMatrixDisplay,\n"
        "    confusion_matrix,\n"
        "    roc_curve,\n"
        "    precision_recall_curve,\n"
        "    average_precision_score,\n"
        "    auc,\n"
        ")\n\n"
        "from src.config import RANDOM_STATE, FIGURES_DIR, MODELS_DIR\n"
        "from src.data.preprocessing import load_and_split\n"
        "from src.models import random_forest\n"
        "from src.models.train import train_and_evaluate\n"
        "from src.evaluation.metrics import compute_metrics, find_optimal_threshold\n\n"
        "np.random.seed(RANDOM_STATE)\n"
        "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n\n"
        "COLORS   = {'LogReg (baseline)': '#2196F3', 'Random Forest': '#5CB85C'}\n"
        "METRIC_COLS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'fit_time_s']\n\n"
        "print(f'Imports OK')"
    ),

    # ── Section 1 : Données ───────────────────────────────────────────────────
    M("---\n## 1. Chargement des données et référence baseline"),

    C(
        "X_train, X_test, y_train, y_test = load_and_split()\n"
        "print(f'Train : {X_train.shape[0]:,} lignes  |  Test : {X_test.shape[0]:,} lignes')"
    ),

    C(
        "# Charger le baseline pour comparaison\n"
        "import joblib\n"
        "baseline_pipe = joblib.load(MODELS_DIR / 'LogisticRegression.pkl')\n"
        "y_proba_baseline = baseline_pipe.predict_proba(X_test)[:, 1]\n"
        "metrics_baseline = compute_metrics(\n"
        "    y_test, y_proba_baseline, threshold=0.5,\n"
        "    model_name='LogReg (baseline)'\n"
        ")\n"
        "print(f'Baseline Recall={metrics_baseline[\"recall\"]:.4f}  '\n"
        "      f'F1={metrics_baseline[\"f1\"]:.4f}  PR-AUC={metrics_baseline[\"pr_auc\"]:.4f}')"
    ),

    # ── Section 2 : Entraînement RF ───────────────────────────────────────────
    M(
        "---\n"
        "## 2. Entraînement — RandomizedSearchCV (n_iter=30, cv=5)\n\n"
        "Espace de recherche :\n"
        "- `n_estimators` : [100, 600] uniforme\n"
        "- `max_depth` : {None, 5, 10, 15, 20, 30}\n"
        "- `min_samples_split` / `min_samples_leaf` : régularisation fine\n"
        "- `max_features` : {sqrt, log2, 0.3, 0.5}\n"
        "- `class_weight` : {balanced, balanced_subsample}\n\n"
        "**Critère de sélection** : PR-AUC (cohérent avec le baseline)  \n"
        "*(n_iter=10 + cv=3 pour la validation notebook — augmenter à 30/5 en production)*"
    ),

    C(
        "# n_iter=10 + cv=3 pour la validation notebook (~2 min)\n"
        "# Augmenter à n_iter=30, cv=5 pour la production (lancé en script séparé)\n"
        "print('=== Entraînement Random Forest — RandomizedSearchCV (n_iter=10, cv=3) ===\\n')\n"
        "best_rf_pipeline, rf_search_info = random_forest.train(\n"
        "    X_train, y_train, n_iter=10, cv_folds=3\n"
        ")"
    ),

    # ── Section 3 : Évaluation ────────────────────────────────────────────────
    M("---\n## 3. Évaluation sur le test set"),

    C(
        "y_proba_rf = best_rf_pipeline.predict_proba(X_test)[:, 1]\n"
        "metrics_rf = compute_metrics(\n"
        "    y_test, y_proba_rf, threshold=0.5,\n"
        "    model_name='Random Forest',\n"
        "    fit_time=rf_search_info['fit_time_s'],\n"
        ")\n\n"
        "# Tableau comparatif\n"
        "df_compare = pd.DataFrame([metrics_baseline, metrics_rf]).set_index('model')[METRIC_COLS]\n"
        "print('=== Comparaison Baseline vs Random Forest ===')\n"
        "display(df_compare.round(4))\n\n"
        "delta_recall = metrics_rf['recall']  - metrics_baseline['recall']\n"
        "delta_prauc  = metrics_rf['pr_auc']  - metrics_baseline['pr_auc']\n"
        "delta_f1     = metrics_rf['f1']      - metrics_baseline['f1']\n"
        "print(f'\\nDelta Recall  : {delta_recall:+.4f}')\n"
        "print(f'Delta PR-AUC  : {delta_prauc:+.4f}')\n"
        "print(f'Delta F1      : {delta_f1:+.4f}')"
    ),

    C(
        "print(f'Meilleurs hyperparamètres RF :')\n"
        "for k, v in rf_search_info['best_params'].items():\n"
        "    print(f'  {k.replace(\"classifier__\", \"\"):<22} = {v}')\n"
        "print(f'\\nBest CV PR-AUC : {rf_search_info[\"best_cv_score\"]:.4f}')\n"
        "print(f'Temps total    : {rf_search_info[\"fit_time_s\"]:.1f}s')"
    ),

    # ── Section 4 : Feature Importance ────────────────────────────────────────
    M(
        "---\n"
        "## 4. Feature Importance — Gini (native RF)\n\n"
        "L'importance Gini mesure la réduction moyenne d'impureté apportée par chaque feature "
        "à travers tous les arbres. Elle confirme les insights EDA et guide l'interprétabilité "
        "avant l'analyse SHAP complète (étape 6)."
    ),

    C(
        "preprocessor = best_rf_pipeline.named_steps['preprocessor']\n"
        "classifier   = best_rf_pipeline.named_steps['classifier']\n\n"
        "feature_names = preprocessor.get_feature_names_out()\n"
        "importances   = classifier.feature_importances_\n"
        "std_imp       = np.std([tree.feature_importances_ for tree in classifier.estimators_], axis=0)\n\n"
        "# Top 20 features\n"
        "top_n   = 20\n"
        "indices = np.argsort(importances)[::-1][:top_n]\n\n"
        "fig, ax = plt.subplots(figsize=(10, 7))\n"
        "ax.barh(\n"
        "    range(top_n),\n"
        "    importances[indices][::-1],\n"
        "    xerr=std_imp[indices][::-1],\n"
        "    color='#5CB85C', alpha=0.8, ecolor='gray', capsize=3,\n"
        ")\n"
        "clean_names = [str(feature_names[i]).replace('num__', '').replace('cat__', '') for i in indices[::-1]]\n"
        "ax.set_yticks(range(top_n))\n"
        "ax.set_yticklabels(clean_names, fontsize=9)\n"
        "ax.set_xlabel('Importance Gini (moyenne ± std sur tous les arbres)')\n"
        "ax.set_title('Top 20 features — Random Forest', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '09_rf_feature_importance.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 09_rf_feature_importance.png')\n\n"
        "print('\\nTop 10 features :')\n"
        "for rank, i in enumerate(indices[:10], 1):\n"
        "    name = str(feature_names[i]).replace('num__', '').replace('cat__', '')\n"
        "    print(f'  {rank:>2}. {name:<35} {importances[i]:.4f}')"
    ),

    # ── Section 5 : Matrices de confusion ─────────────────────────────────────
    M(
        "---\n"
        "## 5. Matrices de confusion\n\n"
        "Comparaison côte à côte — seuil = 0.5"
    ),

    C(
        "fig, axes = plt.subplots(1, 2, figsize=(11, 4))\n\n"
        "for ax, (label, pipe, color) in zip(axes, [\n"
        "    ('LogReg (baseline)', baseline_pipe, '#2196F3'),\n"
        "    ('Random Forest',     best_rf_pipeline, '#5CB85C'),\n"
        "]):\n"
        "    y_pred = pipe.predict(X_test)\n"
        "    cm = confusion_matrix(y_test, y_pred)\n"
        "    disp = ConfusionMatrixDisplay(cm, display_labels=['Non-churn', 'Churn'])\n"
        "    disp.plot(ax=ax, colorbar=False, cmap='Greens')\n"
        "    ax.set_title(label, fontsize=11, fontweight='bold')\n\n"
        "plt.suptitle('Matrices de confusion — seuil = 0.5', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '10_rf_confusion_matrices.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 10_rf_confusion_matrices.png')"
    ),

    # ── Section 6 : Courbes ROC et PR ─────────────────────────────────────────
    M("---\n## 6. Courbes ROC et Precision-Recall"),

    C(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n\n"
        "model_probas = [\n"
        "    ('LogReg (baseline)', y_proba_baseline, '#2196F3'),\n"
        "    ('Random Forest',     y_proba_rf,       '#5CB85C'),\n"
        "]\n\n"
        "# ── ROC ──\n"
        "ax = axes[0]\n"
        "for label, y_proba, color in model_probas:\n"
        "    fpr, tpr, _ = roc_curve(y_test, y_proba)\n"
        "    auc_val = auc(fpr, tpr)\n"
        "    ax.plot(fpr, tpr, color=color, lw=2, label=f'{label} (AUC={auc_val:.4f})')\n"
        "ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Aléatoire (AUC=0.5)')\n"
        "ax.set_xlabel('FPR')\n"
        "ax.set_ylabel('TPR (Recall)')\n"
        "ax.set_title('Courbes ROC', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=9)\n\n"
        "# ── PR ──\n"
        "ax = axes[1]\n"
        "ax.axhline(y_test.mean(), color='k', linestyle='--', lw=1.5,\n"
        "           label=f'Baseline aléatoire ({y_test.mean():.3f})')\n"
        "for label, y_proba, color in model_probas:\n"
        "    prec, rec, _ = precision_recall_curve(y_test, y_proba)\n"
        "    pr_auc = average_precision_score(y_test, y_proba)\n"
        "    ax.plot(rec, prec, color=color, lw=2, label=f'{label} (PR-AUC={pr_auc:.4f})')\n"
        "ax.set_xlabel('Recall')\n"
        "ax.set_ylabel('Précision')\n"
        "ax.set_title('Courbes Precision-Recall', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=9)\n\n"
        "plt.suptitle('ROC et PR — Baseline vs Random Forest', fontsize=14, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '11_rf_roc_pr_curves.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 11_rf_roc_pr_curves.png')"
    ),

    # ── Section 7 : Seuil optimal ─────────────────────────────────────────────
    M(
        "---\n"
        "## 7. Seuil de décision optimal\n\n"
        "Même analyse que pour le baseline — on cherche le meilleur compromis Recall/Précision."
    ),

    C(
        "opt_thresh_f1,  score_f1  = find_optimal_threshold(y_test, y_proba_rf, metric='f1')\n"
        "opt_thresh_rec, score_rec = find_optimal_threshold(y_test, y_proba_rf, metric='recall')\n\n"
        "thresh_results = []\n"
        "for label, thresh in [\n"
        "    ('RF — seuil=0.50 (defaut)',              0.50),\n"
        "    (f'RF — seuil={opt_thresh_f1} (max F1)',  opt_thresh_f1),\n"
        "    (f'RF — seuil={opt_thresh_rec} (max Rec)', opt_thresh_rec),\n"
        "]:\n"
        "    m = compute_metrics(y_test, y_proba_rf, threshold=thresh, model_name=label)\n"
        "    thresh_results.append(m)\n\n"
        "df_thresh = pd.DataFrame(thresh_results).set_index('model')\n"
        "print('=== Impact du seuil — Random Forest ===')\n"
        "display(df_thresh[['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']].round(4))"
    ),

    # ── Section 8 : Sauvegarde ────────────────────────────────────────────────
    M("---\n## 8. Sauvegarde du modèle"),

    C(
        "random_forest.save(best_rf_pipeline)\n"
        "print('Modèle Random Forest sérialisé dans models/')"
    ),

    # ── Section 9 : Bilan business ────────────────────────────────────────────
    M(
        "---\n"
        "## 9. Bilan business\n\n"
        "### Ce que le Random Forest apporte vs la régression logistique\n\n"
        "| Dimension | LogReg baseline | Random Forest | Gain |\n"
        "|---|---|---|---|\n"
        "| **Recall** | 0.647 | *voir résultats* | Détection de plus de churners |\n"
        "| **PR-AUC** | 0.243 | *voir résultats* | Qualité globale du ranking |\n"
        "| **F1** | 0.285 | *voir résultats* | Équilibre précision/recall |\n"
        "| **Interprétabilité** | Coefficients | Importance Gini | Feature ranking natif |\n\n"
        "### Feature importance — Insights métier\n"
        "Les features en tête de l'importance RF confirment (ou infirment) les corrélations EDA.\n"
        "Si `csat_score`, `tenure_months`, `payment_failures` dominent → le modèle capture bien\n"
        "les leviers d'action métier (satisfaction, fidélité, incidents de paiement).\n\n"
        "### Limites du Random Forest\n"
        "- Interprétabilité locale limitée (pas de coefficients par client — SHAP à l'étape 6)\n"
        "- Temps de prédiction plus élevé que LogReg (acceptable pour batch, à surveiller pour API)\n"
        "- Risque de sur-apprentissage si max_depth trop grand (régularisé par min_samples_leaf)\n\n"
        "**Prochaine étape → XGBoost/LightGBM**\n\n"
        "---"
    ),

    # ── Récapitulatif final ───────────────────────────────────────────────────
    C(
        "print('=' * 60)\n"
        "print('BILAN — Random Forest')\n"
        "print('=' * 60)\n"
        "print(f'  PR-AUC   : {metrics_rf[\"pr_auc\"]:.4f}  (baseline : {metrics_baseline[\"pr_auc\"]:.4f})')\n"
        "print(f'  ROC-AUC  : {metrics_rf[\"roc_auc\"]:.4f}  (baseline : {metrics_baseline[\"roc_auc\"]:.4f})')\n"
        "print(f'  Recall   : {metrics_rf[\"recall\"]:.4f}  (baseline : {metrics_baseline[\"recall\"]:.4f})')\n"
        "print(f'  F1       : {metrics_rf[\"f1\"]:.4f}  (baseline : {metrics_baseline[\"f1\"]:.4f})')\n"
        "print(f'  Précision: {metrics_rf[\"precision\"]:.4f}  (baseline : {metrics_baseline[\"precision\"]:.4f})')\n"
        "print('=' * 60)\n"
        "print(f'Modèle sauvegardé : models/RandomForest.pkl')\n"
        "print('Prochain modèle   : XGBoost / LightGBM')\n"
        "print('=' * 60)"
    ),
]

output = Path("notebooks") / "03_modeling_rf.ipynb"
nbf.write(nb, str(output))
print(f"Notebook généré : {output}")
