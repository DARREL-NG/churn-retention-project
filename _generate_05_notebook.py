#!/usr/bin/env python3
"""
Génère notebooks/05_modeling_mlp.ipynb avec nbformat.
Lancer depuis la racine du projet : python _generate_05_notebook.py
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
        "# Modélisation — MLP Keras (SciKeras)\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Compléter le panel avec un modèle Deep Learning "
        "intégré dans le Pipeline sklearn via SciKeras.  \n"
        "L'intégration Pipeline garantit zéro data leakage — le preprocessor "
        "est fitté uniquement sur le train de chaque fold CV.\n\n"
        "**Architecture** : Dense → BatchNorm → Dropout → Dense → Dropout → Sigmoid  \n"
        "**Anti-leakage DL** : `class_weight='balanced'` via SciKeras (pas de SMOTE)  \n"
        "**Seed complet** : Python, NumPy, TensorFlow fixés à 42\n\n"
        "**Références** :\n"
        "| Modèle | PR-AUC | ROC-AUC | Recall | F1 |\n"
        "|---|---|---|---|---|\n"
        "| LogReg    | 0.243 | 0.725 | 0.647 | 0.285 |\n"
        "| Random Forest | 0.309 | 0.810 | 0.363 | 0.340 |\n"
        "| LightGBM  | 0.306 | 0.799 | 0.696 | 0.368 |\n\n"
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

    # ── Imports + seeds ───────────────────────────────────────────────────────
    C(
        "import os, random\n"
        "import joblib\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import tensorflow as tf\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from IPython.display import display\n"
        "from sklearn.metrics import (\n"
        "    ConfusionMatrixDisplay, confusion_matrix,\n"
        "    roc_curve, precision_recall_curve, average_precision_score, auc,\n"
        ")\n\n"
        "from src.config import RANDOM_STATE, FIGURES_DIR, MODELS_DIR\n"
        "from src.data.preprocessing import load_and_split\n"
        "from src.models import mlp_model\n"
        "from src.evaluation.metrics import compute_metrics, find_optimal_threshold\n\n"
        "# Seeds complets — obligatoire avant tout import Keras\n"
        "mlp_model.set_seeds(RANDOM_STATE)\n\n"
        "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n\n"
        "METRIC_COLS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'fit_time_s']\n"
        "COLORS = {'LogReg': '#2196F3', 'Random Forest': '#5CB85C',\n"
        "          'LightGBM': '#FF6B35', 'MLP': '#9C27B0'}\n\n"
        "print(f'TensorFlow version : {tf.__version__}')\n"
        "print(f'Imports OK')"
    ),

    # ── Section 1 : Données + références ─────────────────────────────────────
    M("---\n## 1. Données et références"),

    C(
        "X_train, X_test, y_train, y_test = load_and_split()\n"
        "print(f'Train : {X_train.shape[0]:,}  |  Test : {X_test.shape[0]:,}')"
    ),

    C(
        "baseline_pipe = joblib.load(MODELS_DIR / 'LogisticRegression.pkl')\n"
        "rf_pipe       = joblib.load(MODELS_DIR / 'RandomForest.pkl')\n"
        "lgbm_pipe     = joblib.load(MODELS_DIR / 'LightGBM.pkl')\n\n"
        "y_proba_lr   = baseline_pipe.predict_proba(X_test)[:, 1]\n"
        "y_proba_rf   = rf_pipe.predict_proba(X_test)[:, 1]\n"
        "y_proba_lgbm = lgbm_pipe.predict_proba(X_test)[:, 1]\n\n"
        "metrics_lr   = compute_metrics(y_test, y_proba_lr,   model_name='LogReg')\n"
        "metrics_rf   = compute_metrics(y_test, y_proba_rf,   model_name='Random Forest')\n"
        "metrics_lgbm = compute_metrics(y_test, y_proba_lgbm, model_name='LightGBM')\n\n"
        "df_ref = pd.DataFrame([metrics_lr, metrics_rf, metrics_lgbm]).set_index('model')[METRIC_COLS]\n"
        "print('=== Références ===')\n"
        "display(df_ref.round(4))"
    ),

    # ── Section 2 : Architecture ──────────────────────────────────────────────
    M(
        "---\n"
        "## 2. Architecture du MLP\n\n"
        "```\n"
        "Input (n_features après OHE)\n"
        "  └─ Dense(hidden_units, relu) + He init\n"
        "       └─ BatchNormalization   ← accélère convergence, réduit sensibilité LR\n"
        "            └─ Dropout(rate)   ← régularisation\n"
        "                 └─ Dense(hidden_units//2, relu)\n"
        "                      └─ Dropout(rate)\n"
        "                           └─ Dense(1, sigmoid)   ← probabilité churn\n"
        "```\n"
        "**Loss** : `binary_crossentropy`  \n"
        "**Optimizer** : `Adam`  \n"
        "**class_weight** : `'balanced'` via SciKeras → dict {0: w0, 1: w1} calculé sur y_train"
    ),

    C(
        "# Afficher le résumé du modèle avec les bons hyperparamètres\n"
        "from src.models.mlp_model import build_keras_model\n\n"
        "# Simuler le meta dict que SciKeras injecte automatiquement\n"
        "from src.data.preprocessing import build_preprocessor\n"
        "import pandas as pd\n"
        "preprocessor = build_preprocessor()\n"
        "X_transformed = preprocessor.fit_transform(X_train, y_train)\n"
        "n_features = X_transformed.shape[1]\n"
        "print(f'Nombre de features après OHE : {n_features}')\n\n"
        "meta = {'n_features_in_': n_features, 'n_classes_': 2, 'target_type_': 'binary'}\n"
        "demo_model = build_keras_model(meta, hidden_units=64, dropout_rate=0.3, learning_rate=1e-3)\n"
        "demo_model.summary()"
    ),

    # ── Section 3 : Entraînement ──────────────────────────────────────────────
    M(
        "---\n"
        "## 3. Entraînement — RandomizedSearchCV\n\n"
        "*(n_iter=5 + cv=3 pour le notebook. Augmenter à 15/5 en production.)*\n\n"
        "Chaque fit = N_epochs × N_batchs → plus coûteux que RF/LGBM.  \n"
        "`n_jobs=1` dans RSCV : TF gère sa propre parallélisation CPU/GPU."
    ),

    C(
        "print('=== Entraînement MLP — RandomizedSearchCV (n_iter=5, cv=3) ===\\n')\n"
        "best_mlp_pipeline, mlp_search_info = mlp_model.train(\n"
        "    X_train, y_train, n_iter=5, cv_folds=3\n"
        ")"
    ),

    # ── Section 4 : Courbe d'apprentissage ────────────────────────────────────
    M(
        "---\n"
        "## 4. Courbe d'apprentissage\n\n"
        "On re-fit le meilleur pipeline avec `validation_split=0.15` pour visualiser "
        "la convergence (train loss vs validation loss). Cela permet de détecter "
        "le sur-apprentissage ou une convergence insuffisante."
    ),

    C(
        "from sklearn.base import clone\n\n"
        "# Clone du meilleur pipeline + ajout validation split pour la courbe\n"
        "plot_pipeline = clone(best_mlp_pipeline)\n"
        "best_params   = mlp_search_info['best_params']\n"
        "n_epochs = best_params.get('classifier__epochs', 50)\n"
        "plot_pipeline.set_params(\n"
        "    classifier__validation_split=0.15,\n"
        "    classifier__epochs=n_epochs,\n"
        "    classifier__verbose=0,\n"
        ")\n"
        "mlp_model.set_seeds()\n"
        "plot_pipeline.fit(X_train, y_train)\n\n"
        "history = plot_pipeline.named_steps['classifier'].history_\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n\n"
        "# Loss\n"
        "ax = axes[0]\n"
        "ax.plot(history['loss'],     label='Train loss',      color='#9C27B0', lw=2)\n"
        "ax.plot(history['val_loss'], label='Validation loss', color='#E91E63', lw=2, ls='--')\n"
        "ax.set_xlabel('Epoch') ; ax.set_ylabel('Binary Crossentropy')\n"
        "ax.set_title('Courbe de perte', fontweight='bold')\n"
        "ax.legend()\n\n"
        "# AUC\n"
        "ax = axes[1]\n"
        "ax.plot(history['auc'],     label='Train AUC',      color='#9C27B0', lw=2)\n"
        "ax.plot(history['val_auc'], label='Validation AUC', color='#E91E63', lw=2, ls='--')\n"
        "ax.set_xlabel('Epoch') ; ax.set_ylabel('ROC-AUC')\n"
        "ax.set_title('Courbe AUC', fontweight='bold')\n"
        "ax.legend()\n\n"
        "plt.suptitle('Courbes d\\'apprentissage — MLP', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '15_mlp_learning_curves.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 15_mlp_learning_curves.png')"
    ),

    # ── Section 5 : Évaluation ────────────────────────────────────────────────
    M("---\n## 5. Évaluation — comparaison 4 modèles"),

    C(
        "y_proba_mlp = best_mlp_pipeline.predict_proba(X_test)[:, 1]\n"
        "metrics_mlp = compute_metrics(\n"
        "    y_test, y_proba_mlp, threshold=0.5,\n"
        "    model_name='MLP',\n"
        "    fit_time=mlp_search_info['fit_time_s'],\n"
        ")\n\n"
        "df_all = pd.DataFrame(\n"
        "    [metrics_lr, metrics_rf, metrics_lgbm, metrics_mlp]\n"
        ").set_index('model')[METRIC_COLS]\n"
        "print('=== Comparaison complète — 4 modèles ===')\n"
        "display(df_all.round(4))\n\n"
        "print(f'\\nDelta MLP vs LightGBM (meilleur précédent) :')\n"
        "print(f'  Recall  : {metrics_mlp[\"recall\"]-metrics_lgbm[\"recall\"]:+.4f}')\n"
        "print(f'  F1      : {metrics_mlp[\"f1\"]-metrics_lgbm[\"f1\"]:+.4f}')\n"
        "print(f'  PR-AUC  : {metrics_mlp[\"pr_auc\"]-metrics_lgbm[\"pr_auc\"]:+.4f}')\n"
        "print(f'  ROC-AUC : {metrics_mlp[\"roc_auc\"]-metrics_lgbm[\"roc_auc\"]:+.4f}')"
    ),

    C(
        "print('Meilleurs hyperparamètres MLP :')\n"
        "for k, v in mlp_search_info['best_params'].items():\n"
        "    print(f'  {k.replace(\"classifier__model__\",\"\").replace(\"classifier__\",\"\"):<18} = {v}')\n"
        "print(f'\\nBest CV PR-AUC : {mlp_search_info[\"best_cv_score\"]:.4f}')\n"
        "print(f'Temps total    : {mlp_search_info[\"fit_time_s\"]:.1f}s')"
    ),

    # ── Section 6 : Confusion + ROC/PR ────────────────────────────────────────
    M("---\n## 6. Matrices de confusion et courbes ROC/PR — 4 modèles"),

    C(
        "fig, axes = plt.subplots(1, 4, figsize=(20, 4))\n\n"
        "for ax, (label, pipe) in zip(axes, [\n"
        "    ('LogReg',        baseline_pipe),\n"
        "    ('Random Forest', rf_pipe),\n"
        "    ('LightGBM',      lgbm_pipe),\n"
        "    ('MLP',           best_mlp_pipeline),\n"
        "]):\n"
        "    y_pred = pipe.predict(X_test)\n"
        "    cm = confusion_matrix(y_test, y_pred)\n"
        "    disp = ConfusionMatrixDisplay(cm, display_labels=['Non-churn', 'Churn'])\n"
        "    disp.plot(ax=ax, colorbar=False, cmap='Purples')\n"
        "    ax.set_title(label, fontsize=10, fontweight='bold')\n\n"
        "plt.suptitle('Matrices de confusion — seuil = 0.5 — 4 modèles',\n"
        "             fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '16_all_confusion_matrices.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 16_all_confusion_matrices.png')"
    ),

    C(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n\n"
        "model_probas = [\n"
        "    ('LogReg',        y_proba_lr,   '#2196F3'),\n"
        "    ('Random Forest', y_proba_rf,   '#5CB85C'),\n"
        "    ('LightGBM',      y_proba_lgbm, '#FF6B35'),\n"
        "    ('MLP',           y_proba_mlp,  '#9C27B0'),\n"
        "]\n\n"
        "ax = axes[0]\n"
        "for label, y_proba, color in model_probas:\n"
        "    fpr, tpr, _ = roc_curve(y_test, y_proba)\n"
        "    ax.plot(fpr, tpr, color=color, lw=2, label=f'{label} (AUC={auc(fpr,tpr):.4f})')\n"
        "ax.plot([0,1],[0,1],'k--',lw=1.5,label='Aléatoire')\n"
        "ax.set_xlabel('FPR') ; ax.set_ylabel('TPR')\n"
        "ax.set_title('Courbes ROC', fontsize=12, fontweight='bold') ; ax.legend(fontsize=8)\n\n"
        "ax = axes[1]\n"
        "ax.axhline(y_test.mean(), color='k', ls='--', lw=1.5,\n"
        "           label=f'Baseline ({y_test.mean():.3f})')\n"
        "for label, y_proba, color in model_probas:\n"
        "    prec, rec, _ = precision_recall_curve(y_test, y_proba)\n"
        "    pr_auc = average_precision_score(y_test, y_proba)\n"
        "    ax.plot(rec, prec, color=color, lw=2, label=f'{label} (PR-AUC={pr_auc:.4f})')\n"
        "ax.set_xlabel('Recall') ; ax.set_ylabel('Précision')\n"
        "ax.set_title('Courbes Precision-Recall', fontsize=12, fontweight='bold')\n"
        "ax.legend(fontsize=8)\n\n"
        "plt.suptitle('ROC et PR — 4 modèles', fontsize=14, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES_DIR / '17_all_roc_pr_curves.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 17_all_roc_pr_curves.png')"
    ),

    # ── Section 7 : Seuil optimal ─────────────────────────────────────────────
    M("---\n## 7. Seuil optimal — MLP"),

    C(
        "opt_f1,  _ = find_optimal_threshold(y_test, y_proba_mlp, metric='f1')\n"
        "opt_rec, _ = find_optimal_threshold(y_test, y_proba_mlp, metric='recall')\n\n"
        "thresh_results = []\n"
        "for label, thresh in [\n"
        "    ('MLP — seuil=0.50',                    0.50),\n"
        "    (f'MLP — seuil={opt_f1}  (max F1)',     opt_f1),\n"
        "    (f'MLP — seuil={opt_rec} (max Recall)', opt_rec),\n"
        "]:\n"
        "    m = compute_metrics(y_test, y_proba_mlp, threshold=thresh, model_name=label)\n"
        "    thresh_results.append(m)\n\n"
        "df_thresh = pd.DataFrame(thresh_results).set_index('model')\n"
        "print('=== Impact du seuil — MLP ===')\n"
        "display(df_thresh[['accuracy','precision','recall','f1','roc_auc','pr_auc']].round(4))"
    ),

    # ── Section 8 : Sauvegarde ────────────────────────────────────────────────
    M("---\n## 8. Sauvegarde du modèle"),

    C(
        "mlp_model.save(best_mlp_pipeline)\n"
        "print('Modèle MLP sérialisé dans models/')"
    ),

    # ── Section 9 : Bilan ─────────────────────────────────────────────────────
    M(
        "---\n"
        "## 9. Bilan comparatif — 4 modèles\n\n"
        "### Tableau de décision final\n\n"
        "| Critère | LogReg | RF | LightGBM | MLP |\n"
        "|---|---|---|---|---|\n"
        "| PR-AUC | 0.243 | 0.309 | 0.306 | *résultats* |\n"
        "| ROC-AUC | 0.725 | 0.810 | 0.799 | *résultats* |\n"
        "| Recall (seuil 0.5) | 0.647 | 0.363 | 0.696 | *résultats* |\n"
        "| F1 (seuil 0.5) | 0.285 | 0.340 | 0.368 | *résultats* |\n"
        "| Interprétabilité | ✅ Coeff | ✅ Gini | ✅ Gain | ❌ Boîte noire |\n"
        "| Vitesse inférence | ✅ Rapide | ⚠️ Lent | ✅ Rapide | ✅ Rapide |\n\n"
        "### Modèle recommandé pour la production\n"
        "LightGBM ou RF selon la priorité métier :  \n"
        "- **Priorité Recall** (détecter le max de churners) → LightGBM (Recall ≈ 0.70)\n"
        "- **Priorité PR-AUC / précision globale** → Random Forest (PR-AUC ≈ 0.31)\n"
        "- **MLP** : pertinent si ROC-AUC ou PR-AUC supérieurs aux modèles tree-based "
        "(à confirmer sur les résultats)\n\n"
        "**Prochaine étape → Évaluation comparative finale + SHAP**\n\n"
        "---"
    ),

    # ── Récapitulatif final ───────────────────────────────────────────────────
    C(
        "print('=' * 70)\n"
        "print('BILAN FINAL — 4 modèles comparés')\n"
        "print('=' * 70)\n"
        "print(f'{\"Modèle\":<20} {\"PR-AUC\":>8} {\"ROC-AUC\":>9} {\"Recall\":>8} {\"F1\":>8}')\n"
        "print('-' * 70)\n"
        "for m in [metrics_lr, metrics_rf, metrics_lgbm, metrics_mlp]:\n"
        "    print(f'{m[\"model\"]:<20} {m[\"pr_auc\"]:>8.4f} {m[\"roc_auc\"]:>9.4f} '\n"
        "          f'{m[\"recall\"]:>8.4f} {m[\"f1\"]:>8.4f}')\n"
        "print('=' * 70)\n"
        "print('Tous les modèles sauvegardés dans models/')\n"
        "print('Prochaine étape : Évaluation comparative + SHAP')\n"
        "print('=' * 70)"
    ),
]

output = Path("notebooks") / "05_modeling_mlp.ipynb"
nbf.write(nb, str(output))
print(f"Notebook généré : {output}")
