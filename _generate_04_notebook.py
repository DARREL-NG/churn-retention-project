#!/usr/bin/env python3
"""
Génère notebooks/04_modeling_lgbm.ipynb avec nbformat.
Lancer depuis la racine du projet : python _generate_04_notebook.py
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
        "# Modélisation — LightGBM (Gradient Boosting)\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Modèle de gradient boosting par feuilles — plus rapide et plus précis "
        "que le Random Forest sur des données tabulaires avec beaucoup de features.\n\n"
        "**Métriques cibles** :\n"
        "- PR-AUC > 0.309 (RF)\n"
        "- ROC-AUC > 0.810 (RF)\n"
        "- F1 > 0.340 (RF)\n\n"
        "**Références** :\n"
        "| Modèle | PR-AUC | ROC-AUC | Recall | F1 |\n"
        "|---|---|---|---|---|\n"
        "| LogReg (baseline) | 0.243 | 0.725 | 0.647 | 0.285 |\n"
        "| Random Forest     | 0.309 | 0.810 | 0.363 | 0.340 |\n\n"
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
        "import joblib\n"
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
        "from src.models import lightgbm_model\n"
        "from src.evaluation.metrics import compute_metrics, find_optimal_threshold\n\n"
        "np.random.seed(RANDOM_STATE)\n"
        "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n\n"
        "COLORS      = {'LogReg': '#2196F3', 'Random Forest': '#5CB85C', 'LightGBM': '#FF6B35'}\n"
        "METRIC_COLS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'fit_time_s']\n\n"
        "print('Imports OK')"
    ),

    # ── Section 1 : Données + références ─────────────────────────────────────
    M("---\n## 1. Données et références des modèles précédents"),

    C(
        "X_train, X_test, y_train, y_test = load_and_split()\n"
        "print(f'Train : {X_train.shape[0]:,} lignes  |  Test : {X_test.shape[0]:,} lignes')"
    ),

    C(
        "# Charger et évaluer les modèles précédents pour comparaison\n"
        "baseline_pipe = joblib.load(MODELS_DIR / 'LogisticRegression.pkl')\n"
        "rf_pipe       = joblib.load(MODELS_DIR / 'RandomForest.pkl')\n\n"
        "y_proba_lr = baseline_pipe.predict_proba(X_test)[:, 1]\n"
        "y_proba_rf = rf_pipe.predict_proba(X_test)[:, 1]\n\n"
        "metrics_lr = compute_metrics(y_test, y_proba_lr, threshold=0.5, model_name='LogReg')\n"
        "metrics_rf = compute_metrics(y_test, y_proba_rf, threshold=0.5, model_name='Random Forest')\n\n"
        "df_ref = pd.DataFrame([metrics_lr, metrics_rf]).set_index('model')[METRIC_COLS]\n"
        "print('=== Références ===')\n"
        "display(df_ref.round(4))"
    ),

    # ── Section 2 : Entraînement LightGBM ────────────────────────────────────
    M(
        "---\n"
        "## 2. Entraînement — LightGBM + RandomizedSearchCV\n\n"
        "Espace de recherche :\n"
        "- `n_estimators` × `learning_rate` : relation inverse (shrinkage)\n"
        "- `num_leaves` : paramètre clé LightGBM (complexité des arbres)\n"
        "- `reg_alpha` / `reg_lambda` : L1/L2 — régularise les features OHE peu informatives\n"
        "- `is_unbalance=True` : rééquilibrage automatique classes\n\n"
        "*(n_iter=20 + cv=3 pour le notebook — augmenter à 50/5 pour production)*"
    ),

    C(
        "print('=== Entraînement LightGBM — RandomizedSearchCV (n_iter=20, cv=3) ===\\n')\n"
        "best_lgbm_pipeline, lgbm_search_info = lightgbm_model.train(\n"
        "    X_train, y_train, n_iter=20, cv_folds=3\n"
        ")"
    ),

    # ── Section 3 : Évaluation ────────────────────────────────────────────────
    M("---\n## 3. Évaluation et comparaison des 3 modèles"),

    C(
        "y_proba_lgbm = best_lgbm_pipeline.predict_proba(X_test)[:, 1]\n"
        "metrics_lgbm = compute_metrics(\n"
        "    y_test, y_proba_lgbm, threshold=0.5,\n"
        "    model_name='LightGBM',\n"
        "    fit_time=lgbm_search_info['fit_time_s'],\n"
        ")\n\n"
        "df_all = pd.DataFrame([metrics_lr, metrics_rf, metrics_lgbm]).set_index('model')[METRIC_COLS]\n"
        "print('=== Comparaison complète — 3 modèles ===')\n"
        "display(df_all.round(4))\n\n"
        "print(f'\\nDelta vs RF   → Recall:{metrics_lgbm[\"recall\"]-metrics_rf[\"recall\"]:+.4f}  '\n"
        "      f'F1:{metrics_lgbm[\"f1\"]-metrics_rf[\"f1\"]:+.4f}  '\n"
        "      f'PR-AUC:{metrics_lgbm[\"pr_auc\"]-metrics_rf[\"pr_auc\"]:+.4f}')\n"
        "print(f'Delta vs LR   → Recall:{metrics_lgbm[\"recall\"]-metrics_lr[\"recall\"]:+.4f}  '\n"
        "      f'F1:{metrics_lgbm[\"f1\"]-metrics_lr[\"f1\"]:+.4f}  '\n"
        "      f'PR-AUC:{metrics_lgbm[\"pr_auc\"]-metrics_lr[\"pr_auc\"]:+.4f}')"
    ),

    C(
        "print('Meilleurs hyperparamètres LightGBM :')\n"
        "for k, v in lgbm_search_info['best_params'].items():\n"
        "    print(f'  {k.replace(\"classifier__\", \"\"):<22} = {v}')\n"
        "print(f'\\nBest CV PR-AUC : {lgbm_search_info[\"best_cv_score\"]:.4f}')\n"
        "print(f'Temps total    : {lgbm_search_info[\"fit_time_s\"]:.1f}s')"
    ),

    # ── Section 4 : Feature Importance ────────────────────────────────────────
    M(
        "---\n"
        "## 4. Feature Importance — LightGBM\n\n"
        "LightGBM offre deux types d'importance :\n"
        "- **`gain`** (importance par gain) : réduction de perte totale apportée par la feature → plus pertinente que RF Gini\n"
        "- **`split`** (importance par fréquence) : nombre de fois que la feature est utilisée pour splitter\n\n"
        "On utilise **`gain`** comme métrique principale."
    ),

    C(
        "preprocessor  = best_lgbm_pipeline.named_steps['preprocessor']\n"
        "classifier    = best_lgbm_pipeline.named_steps['classifier']\n\n"
        "feature_names = preprocessor.get_feature_names_out()\n"
        "imp_gain      = classifier.booster_.feature_importance(importance_type='gain')\n"
        "imp_split     = classifier.booster_.feature_importance(importance_type='split')\n\n"
        "top_n   = 20\n"
        "indices = np.argsort(imp_gain)[::-1][:top_n]\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n\n"
        "for ax, imp, title, color in [\n"
        "    (axes[0], imp_gain,  'Importance — Gain',  '#FF6B35'),\n"
        "    (axes[1], imp_split, 'Importance — Split', '#FF9F1C'),\n"
        "]:\n"
        "    idx = np.argsort(imp)[::-1][:top_n]\n"
        "    names = [str(feature_names[i]).replace('num__','').replace('cat__','') for i in idx[::-1]]\n"
        "    ax.barh(range(top_n), imp[idx][::-1], color=color, alpha=0.8)\n"
        "    ax.set_yticks(range(top_n))\n"
        "    ax.set_yticklabels(names, fontsize=8)\n"
        "    ax.set_title(f'LightGBM — {title}', fontsize=11, fontweight='bold')\n\n"
        "plt.suptitle('Top 20 features — LightGBM', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '12_lgbm_feature_importance.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 12_lgbm_feature_importance.png')\n\n"
        "print('\\nTop 10 features (gain) :')\n"
        "for rank, i in enumerate(indices[:10], 1):\n"
        "    name = str(feature_names[i]).replace('num__','').replace('cat__','')\n"
        "    print(f'  {rank:>2}. {name:<35} gain={imp_gain[i]:,.0f}')"
    ),

    # ── Section 5 : Comparaison feature importance RF vs LightGBM ─────────────
    M(
        "---\n"
        "## 5. Cohérence feature importance — RF Gini vs LightGBM Gain\n\n"
        "Si les deux modèles s'accordent sur le top-5 des features, "
        "c'est un signal fort de robustesse métier (à inclure dans le rapport)."
    ),

    C(
        "rf_preprocessor = rf_pipe.named_steps['preprocessor']\n"
        "rf_classifier   = rf_pipe.named_steps['classifier']\n\n"
        "rf_feat_names = rf_preprocessor.get_feature_names_out()\n"
        "rf_importances = rf_classifier.feature_importances_\n\n"
        "top5_rf   = [str(rf_feat_names[i]).replace('num__','').replace('cat__','') \n"
        "             for i in np.argsort(rf_importances)[::-1][:5]]\n"
        "top5_lgbm = [str(feature_names[i]).replace('num__','').replace('cat__','')\n"
        "             for i in np.argsort(imp_gain)[::-1][:5]]\n\n"
        "print('Top 5 RF (Gini)    :', top5_rf)\n"
        "print('Top 5 LGBM (Gain)  :', top5_lgbm)\n"
        "overlap = set(top5_rf) & set(top5_lgbm)\n"
        "print(f'\\nFeatures communes  : {overlap} ({len(overlap)}/5)')\n"
        "if len(overlap) >= 3:\n"
        "    print('→ Accord fort entre modèles — signal robuste pour le rapport')\n"
        "else:\n"
        "    print('→ Accord partiel — attention aux features spécifiques à un modèle')"
    ),

    # ── Section 6 : Matrices de confusion ─────────────────────────────────────
    M("---\n## 6. Matrices de confusion — 3 modèles"),

    C(
        "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n\n"
        "for ax, (label, pipe) in zip(axes, [\n"
        "    ('LogReg', baseline_pipe),\n"
        "    ('Random Forest', rf_pipe),\n"
        "    ('LightGBM', best_lgbm_pipeline),\n"
        "]):\n"
        "    y_pred = pipe.predict(X_test)\n"
        "    cm = confusion_matrix(y_test, y_pred)\n"
        "    disp = ConfusionMatrixDisplay(cm, display_labels=['Non-churn', 'Churn'])\n"
        "    disp.plot(ax=ax, colorbar=False, cmap='Oranges')\n"
        "    ax.set_title(label, fontsize=11, fontweight='bold')\n\n"
        "plt.suptitle('Matrices de confusion — seuil = 0.5', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '13_lgbm_confusion_matrices.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 13_lgbm_confusion_matrices.png')"
    ),

    # ── Section 7 : ROC et PR ─────────────────────────────────────────────────
    M("---\n## 7. Courbes ROC et Precision-Recall — 3 modèles"),

    C(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n\n"
        "model_probas = [\n"
        "    ('LogReg',        y_proba_lr,   '#2196F3'),\n"
        "    ('Random Forest', y_proba_rf,   '#5CB85C'),\n"
        "    ('LightGBM',      y_proba_lgbm, '#FF6B35'),\n"
        "]\n\n"
        "ax = axes[0]\n"
        "for label, y_proba, color in model_probas:\n"
        "    fpr, tpr, _ = roc_curve(y_test, y_proba)\n"
        "    ax.plot(fpr, tpr, color=color, lw=2, label=f'{label} (AUC={auc(fpr,tpr):.4f})')\n"
        "ax.plot([0,1],[0,1],'k--',lw=1.5,label='Aléatoire')\n"
        "ax.set_xlabel('FPR') ; ax.set_ylabel('TPR')\n"
        "ax.set_title('Courbes ROC', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=9)\n\n"
        "ax = axes[1]\n"
        "ax.axhline(y_test.mean(), color='k', ls='--', lw=1.5,\n"
        "           label=f'Baseline ({y_test.mean():.3f})')\n"
        "for label, y_proba, color in model_probas:\n"
        "    prec, rec, _ = precision_recall_curve(y_test, y_proba)\n"
        "    pr_auc = average_precision_score(y_test, y_proba)\n"
        "    ax.plot(rec, prec, color=color, lw=2, label=f'{label} (PR-AUC={pr_auc:.4f})')\n"
        "ax.set_xlabel('Recall') ; ax.set_ylabel('Précision')\n"
        "ax.set_title('Courbes Precision-Recall', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=9)\n\n"
        "plt.suptitle('ROC et PR — Comparaison 3 modèles', fontsize=14, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '14_lgbm_roc_pr_curves.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 14_lgbm_roc_pr_curves.png')"
    ),

    # ── Section 8 : Seuil optimal ─────────────────────────────────────────────
    M("---\n## 8. Seuil de décision optimal — LightGBM"),

    C(
        "opt_f1,  score_f1  = find_optimal_threshold(y_test, y_proba_lgbm, metric='f1')\n"
        "opt_rec, score_rec = find_optimal_threshold(y_test, y_proba_lgbm, metric='recall')\n\n"
        "thresh_results = []\n"
        "for label, thresh in [\n"
        "    ('LGBM — seuil=0.50 (defaut)',               0.50),\n"
        "    (f'LGBM — seuil={opt_f1}  (max F1)',         opt_f1),\n"
        "    (f'LGBM — seuil={opt_rec} (max Recall)',     opt_rec),\n"
        "]:\n"
        "    m = compute_metrics(y_test, y_proba_lgbm, threshold=thresh, model_name=label)\n"
        "    thresh_results.append(m)\n\n"
        "df_thresh = pd.DataFrame(thresh_results).set_index('model')\n"
        "print('=== Impact du seuil — LightGBM ===')\n"
        "display(df_thresh[['accuracy','precision','recall','f1','roc_auc','pr_auc']].round(4))"
    ),

    # ── Section 9 : Sauvegarde ────────────────────────────────────────────────
    M("---\n## 9. Sauvegarde du modèle"),

    C(
        "lightgbm_model.save(best_lgbm_pipeline)\n"
        "print('Modèle LightGBM sérialisé dans models/')"
    ),

    # ── Section 10 : Bilan ────────────────────────────────────────────────────
    M(
        "---\n"
        "## 10. Bilan comparatif — 3 modèles\n\n"
        "### Tableau de décision\n\n"
        "| Critère | LogReg | Random Forest | LightGBM |\n"
        "|---|---|---|---|\n"
        "| **PR-AUC** | 0.243 | 0.309 | *voir résultats* |\n"
        "| **ROC-AUC** | 0.725 | 0.810 | *voir résultats* |\n"
        "| **Recall** | 0.647 | 0.363 | *voir résultats* |\n"
        "| **F1** | 0.285 | 0.340 | *voir résultats* |\n"
        "| Vitesse entraînement | Rapide | Lent | **Très rapide** |\n"
        "| Vitesse inférence | Rapide | Lent | Rapide |\n"
        "| Interprétabilité | Coefficients | Gini | Gain |\n\n"
        "### Conclusion\n"
        "LightGBM et Random Forest sont les candidats naturels pour le modèle final.  \n"
        "LightGBM est généralement préférable pour la production (inférence rapide + "
        "feature importance par gain plus fiable).  \n"
        "Le choix définitif sera guidé par la comparaison SHAP (étape 6).\n\n"
        "**Prochaine étape → MLP Keras (SciKeras)**\n\n"
        "---"
    ),

    # ── Récapitulatif final ───────────────────────────────────────────────────
    C(
        "print('=' * 65)\n"
        "print('BILAN — LightGBM')\n"
        "print('=' * 65)\n"
        "print(f'  PR-AUC   : {metrics_lgbm[\"pr_auc\"]:.4f}  '\n"
        "      f'(LR: {metrics_lr[\"pr_auc\"]:.4f} | RF: {metrics_rf[\"pr_auc\"]:.4f})')\n"
        "print(f'  ROC-AUC  : {metrics_lgbm[\"roc_auc\"]:.4f}  '\n"
        "      f'(LR: {metrics_lr[\"roc_auc\"]:.4f} | RF: {metrics_rf[\"roc_auc\"]:.4f})')\n"
        "print(f'  Recall   : {metrics_lgbm[\"recall\"]:.4f}  '\n"
        "      f'(LR: {metrics_lr[\"recall\"]:.4f} | RF: {metrics_rf[\"recall\"]:.4f})')\n"
        "print(f'  F1       : {metrics_lgbm[\"f1\"]:.4f}  '\n"
        "      f'(LR: {metrics_lr[\"f1\"]:.4f} | RF: {metrics_rf[\"f1\"]:.4f})')\n"
        "print('=' * 65)\n"
        "print('Modèle sauvegardé : models/LightGBM.pkl')\n"
        "print('Prochain modèle   : MLP Keras (SciKeras)')\n"
        "print('=' * 65)"
    ),
]

output = Path("notebooks") / "04_modeling_lgbm.ipynb"
nbf.write(nb, str(output))
print(f"Notebook généré : {output}")
