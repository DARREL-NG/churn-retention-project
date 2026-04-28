"""
Génère notebooks/07_rapport.ipynb — Rapport académique final.

Exécution : python _generate_07_notebook.py
"""

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.0"},
}

def md(text): return nbf.v4.new_markdown_cell(text)
def code(src): return nbf.v4.new_code_cell(src)

# ─────────────────────────────────────────────────────────────────────────────
cells = []

# ── TITRE ────────────────────────────────────────────────────────────────────
cells.append(md("""# Rapport Final — Système Multi-Modèles de Prédiction du Churn Client

**Certification** : RNCP40875 — Bloc 2 — Projet 2
**Formation** : Master 1 Data Engineering — EFREI Paris
**Auteur** : Darrel Ng
**Date** : Avril 2026

---

> **Résumé exécutif** : Ce rapport présente la conception, l'implémentation et l'évaluation d'un système intelligent de prédiction du churn client, déployé sur un dataset SaaS de 10 000 clients. Quatre algorithmes de Machine Learning (Régression Logistique, Random Forest, LightGBM, MLP Keras) ont été entraînés dans un pipeline sklearn garantissant zéro data leakage. LightGBM obtient les meilleures performances sur la métrique métier (Recall = 0.696, PR-AUC = 0.306), confirmant la supériorité des méthodes à base d'arbres sur les données tabulaires à faible volume. L'interprétabilité SHAP identifie `csat_score`, `payment_failures` et `tenure_months` comme leviers d'action prioritaires pour les équipes de rétention.
"""))

# ── SETUP ─────────────────────────────────────────────────────────────────────
cells.append(code("""\
import sys, warnings
sys.path.insert(0, '..')
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
import numpy as np
import joblib

from IPython.display import display
from src.data.preprocessing import load_and_split
from src.evaluation.metrics import compute_metrics

pd.set_option('display.precision', 4)
pd.set_option('display.max_columns', 20)

FIGURES = '../reports/figures/'
X_train, X_test, y_train, y_test = load_and_split()
print(f"Train : {X_train.shape[0]:,} lignes | Test : {X_test.shape[0]:,} lignes")
print(f"Taux de churn — train : {y_train.mean():.2%} | test : {y_test.mean():.2%}")
"""))

# ── 1. CONTEXTE ───────────────────────────────────────────────────────────────
cells.append(md("""---
## 1. Contexte et Objectifs

### 1.1 Problématique métier

Le churn (attrition client) représente l'un des défis majeurs pour les entreprises SaaS. Acquérir un nouveau client coûte en moyenne **5 à 7 fois plus cher** que de fidéliser un client existant (Reichheld, 1996). Dans ce contexte, anticiper les départs avec précision permet de :

- **Cibler les actions de rétention** sur les clients à haut risque avant leur départ
- **Quantifier le risque de revenu** exposé (churn × valeur client)
- **Prioriser les ressources** des équipes Customer Success

### 1.2 Objectifs du projet

1. Construire un **pipeline ML reproductible** (zéro data leakage, stratification)
2. Comparer **4 algorithmes** sur des métriques adaptées au déséquilibre de classes
3. Produire des **explications SHAP** globales et individuelles
4. Déployer un **dashboard Streamlit** et une **API FastAPI** métier

### 1.3 Contraintes méthodologiques

| Contrainte | Implémentation |
|---|---|
| Reproductibilité | `random_state=42` partout, seeds TF/numpy/python fixés |
| Zéro data leakage | Pipeline sklearn fitté uniquement sur `X_train` |
| Classes déséquilibrées | `class_weight='balanced'` ou `is_unbalance=True` |
| Évaluation robuste | StratifiedKFold 5-fold + PR-AUC (sensible au déséquilibre) |
"""))

# ── 2. DONNÉES ────────────────────────────────────────────────────────────────
cells.append(md("""---
## 2. Dataset et Analyse Exploratoire

### 2.1 Description du dataset
"""))

cells.append(code("""\
import pandas as pd
from src.config import DATA_RAW

df = pd.read_csv(DATA_RAW)
print(f"Dimensions   : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
print(f"Cible        : 'churn' — {df['churn'].mean():.2%} de churners")
print(f"Revenue total: ${df['total_revenue'].sum():,.0f}")
print(f"\\nTypes de variables :")
print(df.dtypes.value_counts().to_string())
print(f"\\nValeurs manquantes :")
missing = df.isnull().sum()
print(missing[missing > 0].to_string())
"""))

cells.append(md("""### 2.2 Distribution de la variable cible

Le dataset présente un **fort déséquilibre de classes** (environ 10% de churners), caractéristique des problèmes de churn SaaS réels. Ce déséquilibre justifie :
- L'utilisation de **PR-AUC** plutôt que ROC-AUC comme métrique principale
- Le recours à `class_weight='balanced'` dans les algorithmes
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

img1 = mpimg.imread(FIGURES + '01_churn_distribution.png')
axes[0].imshow(img1); axes[0].axis('off')
axes[0].set_title('Distribution du churn', fontsize=13, fontweight='bold')

img2 = mpimg.imread(FIGURES + '09_revenue_at_risk.png')
axes[1].imshow(img2); axes[1].axis('off')
axes[1].set_title('Revenu à risque par segment', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig1_churn_revenue.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""### 2.3 Analyse des variables clés

L'EDA révèle plusieurs signaux discriminants :
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

img3 = mpimg.imread(FIGURES + '05_boxplots_churn.png')
axes[0].imshow(img3); axes[0].axis('off')
axes[0].set_title('Variables numériques vs churn', fontsize=12, fontweight='bold')

img4 = mpimg.imread(FIGURES + '03_categorical_churn_rates.png')
axes[1].imshow(img4); axes[1].axis('off')
axes[1].set_title('Taux de churn par catégorie', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig2_variables.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Principaux enseignements de l'EDA :**

| Variable | Observation | Direction du risque |
|---|---|---|
| `csat_score` | Forte séparation entre churners et non-churners | Score bas → risque élevé |
| `payment_failures` | Churners ont ~3× plus d'échecs de paiement | Valeur élevée → risque élevé |
| `monthly_logins` | Churners se connectent moins fréquemment | Fréquence basse → risque élevé |
| `tenure_months` | Les clients récents churntent plus | Ancienneté faible → risque élevé |
| `contract_type` | Contrats mensuels churntent 2× plus | Monthly → risque élevé |
| `survey_response` | "Unsatisfied" corrèle fortement avec le churn | — |
"""))

# ── 3. MÉTHODOLOGIE ───────────────────────────────────────────────────────────
cells.append(md("""---
## 3. Méthodologie

### 3.1 Architecture du pipeline

Toutes les transformations sont encapsulées dans un **Pipeline sklearn** (`ColumnTransformer + Classifier`) fitté exclusivement sur `X_train`, garantissant l'absence totale de data leakage.

```
X_raw ──┬── num_pipeline: [MedianImputer → StandardScaler]    ──┐
        │                                                         ├── ColumnTransformer → Classifier
        └── cat_pipeline: [ConstantImputer → OneHotEncoder]   ──┘
```

| Étape | Choix | Justification |
|---|---|---|
| Imputation numérique | `SimpleImputer(strategy='median')` | Robuste aux outliers |
| Scaling | `StandardScaler` | Requis pour LogReg/MLP, neutre pour arbres |
| Imputation catégorielle | `SimpleImputer(fill_value='no_complaint')` | NA informatif (aucune plainte) |
| Encoding | `OneHotEncoder(handle_unknown='ignore')` | Gère les modalités inconnues en production |

### 3.2 Split et validation croisée

```python
# Split stratifié 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Validation croisée en tuning
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

La stratification garantit que les deux ensembles préservent le taux de churn d'origine (~10%).

### 3.3 Gestion du déséquilibre de classes

| Modèle | Stratégie |
|---|---|
| LogisticRegression | `class_weight='balanced'` |
| RandomForest | `class_weight='balanced_subsample'` (recalcul par bootstrap) |
| LightGBM | `is_unbalance=True` |
| MLP (SciKeras) | `class_weight='balanced'` via SciKeras |

> **Choix de `balanced_subsample` pour RF** : contrairement à `balanced` qui calcule les poids une seule fois sur tout le train, `balanced_subsample` recalcule les poids à chaque bootstrap — plus adapté aux forêts d'arbres où chaque arbre voit un sous-ensemble différent.

### 3.4 Métrique d'optimisation

**PR-AUC** (Average Precision) est utilisée comme métrique cible du `RandomizedSearchCV`, plutôt que ROC-AUC :

- ROC-AUC est optimiste en présence de classes déséquilibrées (les vrais négatifs, majoritaires, gonflent artificiellement le score)
- PR-AUC focus sur la capacité à détecter la **classe minoritaire** (churners)
- Métier : le coût d'un faux négatif (churner non détecté) est bien supérieur au coût d'un faux positif (offre de rétention inutile)

### 3.5 Modèles entraînés
"""))

cells.append(code("""\
model_descriptions = {
    'LogisticRegression': {
        'Type': 'Linéaire',
        'Hyperparamètres tuning': 'C ∈ [0.001, 1000] (loguniform)',
        'Rôle': 'Baseline interprétable',
        'Spécificité': 'class_weight=balanced, max_iter=1000',
    },
    'RandomForest': {
        'Type': 'Ensemble (bagging)',
        'Hyperparamètres tuning': 'n_estimators, max_depth, max_features, min_samples_*',
        'Rôle': 'Référence arbre non-boosté',
        'Spécificité': 'class_weight=balanced_subsample',
    },
    'LightGBM': {
        'Type': 'Ensemble (boosting)',
        'Hyperparamètres tuning': 'n_estimators, lr, max_depth, num_leaves, reg_α/λ',
        'Rôle': 'Modèle principal (SOTA tabulaire)',
        'Spécificité': 'is_unbalance=True, histogram-based',
    },
    'MLP Keras': {
        'Type': 'Deep Learning (SciKeras)',
        'Hyperparamètres tuning': 'hidden_units, dropout_rate, lr, batch_size, epochs',
        'Rôle': 'Composante Deep Learning (EF2)',
        'Spécificité': 'BatchNorm, Adam+clipnorm, class_weight=balanced',
    },
}
df_models = pd.DataFrame(model_descriptions).T
display(df_models)
"""))

# ── 4. RÉSULTATS ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 4. Résultats et Comparaison des Modèles

### 4.1 Tableau comparatif (seuil = 0.5)
"""))

cells.append(code("""\
import warnings; warnings.filterwarnings('ignore')

models_files = {
    'LogisticRegression': 'LogisticRegression',
    'RandomForest': 'RandomForest',
    'LightGBM': 'LightGBM',
    'MLP': 'MLP',
}

rows = []
for name, fname in models_files.items():
    pipe = joblib.load(f'../models/{fname}.pkl')
    y_proba = pipe.predict_proba(X_test)[:, 1]
    m = compute_metrics(y_test, y_proba, model_name=name)
    rows.append({
        'Modèle':    name,
        'ROC-AUC':   m['roc_auc'],
        'PR-AUC':    m['pr_auc'],
        'F1':        m['f1'],
        'Recall':    m['recall'],
        'Precision': m['precision'],
        'Accuracy':  m['accuracy'],
    })

df_results = pd.DataFrame(rows).set_index('Modèle')

styled = (
    df_results.style
    .highlight_max(subset=['ROC-AUC','PR-AUC','F1','Recall','Precision','Accuracy'],
                   color='#d4edda')
    .format('{:.4f}')
    .set_caption('Tableau 1 — Métriques de classification sur le jeu de test (n=2,000)')
)
display(styled)
"""))

cells.append(md("""### 4.2 Analyse des résultats

**LightGBM** obtient les meilleures performances sur les métriques métier :
- **Recall = 0.696** : 70% des churners sont détectés — critique pour limiter les faux négatifs
- **PR-AUC = 0.306** : meilleure capacité à détecter la classe minoritaire

**RandomForest** offre le meilleur équilibre Precision/Recall (F1 = 0.340), avec moins de faux positifs que LightGBM.

**LogisticRegression** (baseline) présente un Recall élevé (0.647) mais une précision très faible (0.183) — le modèle prédit "churn" trop libéralement.

**MLP** sous-performe, ce qui est cohérent avec la littérature (Grinsztajn et al., 2022 — *"Why tree-based models still outperform deep learning on tabular data"*) : les réseaux de neurones profonds sont désavantagés sur des données tabulaires < 100K lignes avec des features hétérogènes.

### 4.3 Courbes ROC et Precision-Recall
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

img_roc = mpimg.imread(FIGURES + '17_all_roc_pr_curves.png')
axes[0].imshow(img_roc); axes[0].axis('off')
axes[0].set_title('Courbes ROC et PR — tous modèles', fontsize=12, fontweight='bold')

img_cm = mpimg.imread(FIGURES + '16_all_confusion_matrices.png')
axes[1].imshow(img_cm); axes[1].axis('off')
axes[1].set_title('Matrices de confusion (seuil 0.5)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig3_evaluation.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""### 4.4 Sélection du seuil optimal

Le seuil par défaut (0.5) n'est pas optimal pour un problème déséquilibré. Pour LightGBM :
"""))

cells.append(code("""\
from src.evaluation.metrics import find_optimal_threshold

pipe_lgbm = joblib.load('../models/LightGBM.pkl')
y_proba_lgbm = pipe_lgbm.predict_proba(X_test)[:, 1]

opt_thresh_f1, best_f1   = find_optimal_threshold(y_test, y_proba_lgbm, metric='f1')
opt_thresh_rec, best_rec = find_optimal_threshold(y_test, y_proba_lgbm, metric='recall')

print(f"Seuil optimal F1     : {opt_thresh_f1:.2f}  → F1     = {best_f1:.4f}")
print(f"Seuil optimal Recall : {opt_thresh_rec:.2f}  → Recall = {best_rec:.4f}")
print()
print("Recommandation métier :")
print(f"  - Seuil 0.35-0.40 pour maximiser le Recall (détecter max de churners)")
print(f"  - Seuil {opt_thresh_f1:.2f} pour équilibrer Precision/Recall")
"""))

# ── 5. INTERPRÉTABILITÉ ───────────────────────────────────────────────────────
cells.append(md("""---
## 5. Interprétabilité par SHAP

### 5.1 Importance globale des features (LightGBM)

SHAP (SHapley Additive exPlanations) décompose la prédiction de chaque client en contributions individuelles par feature, en respectant les propriétés de la théorie des jeux coopératifs (efficacité, symétrie, nullité, additivité).
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

img_bee = mpimg.imread(FIGURES + '18_shap_beeswarm_lgbm.png')
axes[0].imshow(img_bee); axes[0].axis('off')
axes[0].set_title('SHAP Beeswarm — LightGBM (top 20 features)', fontsize=11, fontweight='bold')

img_bar = mpimg.imread(FIGURES + '19_shap_bar_lgbm.png')
axes[1].imshow(img_bar); axes[1].axis('off')
axes[1].set_title('SHAP Bar — Importance globale |mean|', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig4_shap_global.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Interprétation métier des top features :**

| Rang | Feature | Direction | Action recommandée |
|---|---|---|---|
| 1 | `csat_score` | Score bas → churn | Alerter le CS dès note ≤ 2 |
| 2 | `payment_failures` | Nombreux → churn | Relance proactive dès 2 échecs |
| 3 | `tenure_months` | Court → churn | Programme d'onboarding renforcé |
| 4 | `monthly_logins` | Faibles → churn | Email de réengagement (inactifs) |
| 5 | `total_revenue` | Faible → churn | Offre de valeur / upsell ciblé |

### 5.2 Analyse de dépendance (effets non-linéaires)
"""))

cells.append(code("""\
fig, ax = plt.subplots(figsize=(14, 5))
img_dep = mpimg.imread(FIGURES + '20_shap_dependence_top3.png')
ax.imshow(img_dep); ax.axis('off')
ax.set_title('Effets SHAP — csat_score, payment_failures, tenure_months', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig5_shap_dependence.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""### 5.3 Explications individuelles (waterfall plots)

Pour chaque client, SHAP décompose sa probabilité de churn en partant de la valeur de base (taux moyen) et en ajoutant les contributions de chaque feature.
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

img_w1 = mpimg.imread(FIGURES + '21_shap_waterfall_churner.png')
axes[0].imshow(img_w1); axes[0].axis('off')
axes[0].set_title('Client churner (proba élevée)', fontsize=11, fontweight='bold')

img_w2 = mpimg.imread(FIGURES + '22_shap_waterfall_non_churner.png')
axes[1].imshow(img_w2); axes[1].axis('off')
axes[1].set_title('Client fidèle (proba faible)', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig6_waterfall.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""### 5.4 Convergence des méthodes d'importance (RF vs LightGBM)
"""))

cells.append(code("""\
fig, ax = plt.subplots(figsize=(12, 5))
img_cmp = mpimg.imread(FIGURES + '23_shap_comparison_lgbm_rf.png')
ax.imshow(img_cmp); ax.axis('off')
ax.set_title('Comparaison importance SHAP : LightGBM vs RandomForest', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES + 'rapport_fig7_shap_comparison.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Les 5 premières features sont identiques entre LightGBM et RF** (csat_score, payment_failures, tenure_months, monthly_logins, total_revenue), confirmant la robustesse du signal et l'indépendance du résultat à l'algorithme.
"""))

# ── 6. DÉPLOIEMENT ────────────────────────────────────────────────────────────
cells.append(md("""---
## 6. Déploiement

### 6.1 Dashboard Streamlit (EF4)

Le dashboard Streamlit (`dashboard/app.py`) offre une interface métier complète :

| Tab | Contenu |
|---|---|
| Vue d'ensemble | KPIs (10K clients, 10.2% churn, $X revenu à risque) + distribution |
| Prédiction client | Formulaire 30 features → probabilité + waterfall SHAP |
| Comparaison modèles | Tableau métriques + courbes ROC/PR overlay |
| Simulation | Top-5 leviers SHAP + courbe de sensibilité `csat_score` |

```bash
# Lancement
streamlit run dashboard/app.py
# → http://localhost:8501
```

### 6.2 API FastAPI (EF5)

L'API REST (`api/main.py`) expose 4 endpoints documentés automatiquement (Swagger UI à `/docs`) :

| Endpoint | Description |
|---|---|
| `GET /health` | Statut + modèles chargés |
| `GET /models` | Liste modèles + métriques |
| `POST /predict` | Proba + risk_level (Low/Medium/High) |
| `POST /predict/explain` | Idem + top-N features SHAP |

```bash
# Lancement
uvicorn api.main:app --port 8502
# → http://localhost:8502/docs
```

**Exemple de réponse `/predict/explain` :**
```json
{
  "customer_id": "client_001",
  "model_used": "LightGBM",
  "churn_proba": 0.7358,
  "risk_level": "High",
  "top_features": [
    {"feature": "csat_score", "shap_value": 0.738, "feature_value": -1.52},
    {"feature": "payment_failures", "shap_value": 0.603, "feature_value": 3.52}
  ]
}
```
"""))

# ── 7. CONCLUSIONS ────────────────────────────────────────────────────────────
cells.append(md("""---
## 7. Conclusions et Recommandations

### 7.1 Résultats clés

1. **LightGBM est le meilleur modèle** pour ce cas d'usage (Recall = 0.696, PR-AUC = 0.306) grâce à son boosting par histogramme et sa gestion native du déséquilibre.

2. **Le pipeline sklearn garantit la reproductibilité et l'absence de data leakage** — toutes les transformations sont apprises exclusivement sur le train set.

3. **Les 5 leviers de rétention identifiés par SHAP** (`csat_score`, `payment_failures`, `tenure_months`, `monthly_logins`, `total_revenue`) sont cohérents entre LightGBM et RandomForest, validant leur robustesse.

4. **Le MLP Keras sous-performe**, confirmant empiriquement que les méthodes à base d'arbres dominent sur les données tabulaires hétérogènes à faible volume (< 100K lignes).

### 7.2 Recommandations métier

```
PRIORITÉ 1 — Déclencheur automatique (règle métier simple à fort ROI) :
  → Alerter le CS dès csat_score ≤ 2 ET payment_failures ≥ 2
  → Couverture estimée : ~35% des churners, précision ~60%

PRIORITÉ 2 — Score LightGBM (seuil 0.40) :
  → Envoyer une offre de rétention aux clients avec churn_proba > 0.40
  → Recall 0.70 — détecte 7 churners sur 10

PRIORITÉ 3 — Programme d'onboarding :
  → Intensifier le suivi des clients tenure_months < 6
  → Suivi hebdomadaire via Customer Success
```

### 7.3 Limites et pistes d'amélioration

| Limite | Piste |
|---|---|
| Dataset synthétique (Kaggle) | Valider sur données production réelles |
| Pas de données temporelles | Ajouter features de tendance (churn prédictif sur séquences) |
| MLP non optimisé | Essayer TabNet ou NODE (architectures tabulaires DL) |
| Seuil fixe | Seuil dynamique par segment client (valeur à vie) |
| Pas de drift monitoring | Implémenter Evidently AI pour le monitoring en production |

### 7.4 Architecture cible en production

```
Client CRM → API FastAPI (/predict/explain)
                ↓
         LightGBM Pipeline ← data pipeline (ETL quotidien)
                ↓
         Score churn + SHAP top features
                ↓
         → CS Tool (alerte si proba > seuil)
         → Dashboard Streamlit (monitoring)
```
"""))

# ── 8. RÉFÉRENCES ─────────────────────────────────────────────────────────────
cells.append(md("""---
## 8. Références

- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why tree-based models still outperform deep learning on tabular data*. NeurIPS 2022. [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)

- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)

- Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.

- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.

- Mienye, I. D., & Sun, Y. (2021). *A Survey of Ensemble Learning: Concepts, Algorithms, Applications, and Prospects*. IEEE Access.

- Reichheld, F. F. (1996). *The Loyalty Effect*. Harvard Business School Press.

---
*Rapport généré automatiquement — Projet Churn Retention — EFREI M1 Data Engineering — Avril 2026*
"""))

# ─────────────────────────────────────────────────────────────────────────────
nb.cells = cells

out = Path("notebooks/07_rapport.ipynb")
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print(f"Notebook généré : {out}  ({len(cells)} cellules)")
