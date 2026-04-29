# Système Intelligent Multi-Modèles — Rétention Client & Risque de Revenus

**Certification RNCP40875 — Bloc 2 — Projet 2**  
**Formation** : Master 1 Data Engineering — EFREI Paris  
**Auteur** : Darrel Ng — Avril 2026

---

## Objectif

Prédire le **churn client** (départ abonné) sur un dataset SaaS de 10 000 clients.  
Deux modèles complémentaires sont recommandés selon le contexte business :

| Modèle | Seuil | Cas d'usage | PR-AUC | F1 | Recall |
|---|---|---|---|---|---|
| **LightGBM** | 0.47 | Campagnes CRM à budget limité (F1 équilibré) | 0.306 | 0.381 | 0.775 |
| **Random Forest + FE** | 0.53 | Programme rétention large (recall maximisé) | 0.331 | 0.405 | 0.593 |

---

## Stack technique

| Composant | Librairie |
|---|---|
| ML Pipeline | scikit-learn (Pipeline, ColumnTransformer) |
| Boosting | LightGBM (`scale_pos_weight=8.79`) |
| Ensemble | Random Forest + `FeatureEngineer` custom (7 features dérivées) |
| Deep Learning | Keras/TensorFlow via SciKeras |
| Interprétabilité | SHAP (`TreeExplainer`) |
| Dashboard | Streamlit + Plotly (thème dark) |
| API REST | FastAPI + Pydantic v2 |
| Sérialisation | joblib (sklearn/LightGBM/RF), `.keras` (MLP) |

---

## Installation

### Prérequis

- Python 3.12
- Git

### Setup

```bash
# 1. Cloner le repo
git clone <repo-url>
cd churn-retention-project

# 2. Créer l'environnement virtuel
python3 -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Enregistrer le kernel Jupyter
python -m ipykernel install --user --name=churn-venv \
  --display-name "Python (churn project)"

# 5. Placer les données
# → data/raw/customer_churn_business_dataset.csv
#   (dossier data/ non versionné — voir .gitignore)
```

---

## Lancement

### Dashboard Streamlit (EF4)

```bash
source .venv/bin/activate
streamlit run dashboard/app.py
# → http://localhost:8501
```

Fonctionnalités :
- **Toggle dual-modèle** : LightGBM (F1 équilibré) ↔ Random Forest+FE (recall-first)
- Vue d'ensemble : KPIs métier (10K clients, revenu à risque, taux churn)
- Prédiction individuelle : formulaire 30 features → proba + waterfall SHAP
- Comparaison modèles : courbes ROC/PR overlay + importance SHAP
- Simulation what-if : sensibilité CSAT + radar leviers

### API FastAPI (EF5)

```bash
source .venv/bin/activate
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# → http://localhost:8000/docs
```

Endpoints :

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Statut API + modèles chargés |
| GET | `/models` | Liste modèles + métriques |
| POST | `/predict` | Proba churn + risk_level (Low/Medium/High) |
| POST | `/predict/explain` | Idem + top-N features SHAP |
| POST | `/predict/comparison` | Dual-prédiction LightGBM + RF en parallèle |

### Exécution des notebooks

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=churn-venv \
  notebooks/07_rapport.ipynb
```

---

## Structure du projet

```
churn-retention-project/
├── data/raw/                       ← CSV source (non versionné)
├── notebooks/
│   ├── 01_eda.ipynb                ← Analyse exploratoire
│   ├── 02_preprocessing.ipynb      ← Pipeline sklearn
│   ├── 03_baseline.ipynb           ← Modèles baseline
│   ├── 04_models.ipynb             ← Modélisation + tuning
│   ├── 05_evaluation.ipynb         ← Évaluation comparative
│   ├── 06_shap.ipynb               ← Interprétabilité SHAP (EF6)
│   └── 07_rapport.ipynb            ← Rapport académique final ★
├── src/
│   ├── config.py                   ← Constantes globales
│   ├── data/
│   │   ├── preprocessing.py        ← ColumnTransformer + split
│   │   └── feature_engineering.py  ← FeatureEngineer sklearn custom
│   ├── models/
│   │   ├── lightgbm_model.py
│   │   ├── random_forest.py
│   │   ├── mlp_model.py
│   │   └── mlp_wrapper.py          ← WrappedMLP (fix pickle SciKeras)
│   ├── evaluation/
│   │   └── metrics.py
│   └── interpretability/
│       └── shap_analysis.py        ← get_shap_values, explain_single
├── dashboard/app.py                ← Streamlit (EF4)
├── api/
│   ├── main.py                     ← FastAPI (EF5)
│   └── schemas.py                  ← Pydantic schemas
├── models/                         ← PKL sérialisés (non versionnés)
│   ├── LightGBM.pkl                ← scale_pos_weight=8.79, sans FE
│   ├── RandomForest.pkl            ← avec FeatureEngineer
│   ├── LogisticRegression.pkl
│   ├── MLP.pkl
│   ├── thresholds.json             ← seuils optimaux F1 par modèle
│   └── metrics.json                ← métriques finales (chargées par API)
├── reports/figures/
│   └── shap/                       ← 6 figures SHAP (beeswarm, bar, waterfall…)
├── tests/
├── requirements.txt
└── CLAUDE.md
```

---

## Résultats clés

### Métriques finales (seuils optimaux)

| Modèle | PR-AUC | ROC-AUC | Recall | F1 | Precision | Seuil |
|---|---|---|---|---|---|---|
| LightGBM | **0.306** | 0.799 | **0.775** | 0.381 | 0.253 | 0.47 |
| RandomForest + FE | 0.331 | **0.806** | 0.593 | **0.405** | **0.308** | 0.53 |
| LogisticRegression | 0.243 | 0.725 | 0.378 | 0.328 | 0.291 | 0.62 |
| MLP Keras | 0.195 | 0.708 | 0.402 | 0.269 | 0.203 | 0.31 |

### Top 5 facteurs de churn (SHAP — accord LightGBM + RF)

1. `csat_score` — score bas → risque élevé
2. `payment_failures` — échecs paiement → risque élevé
3. `tenure_months` — clients récents → risque élevé
4. `monthly_logins` — peu actif → risque élevé
5. `total_revenue` — faible valeur → risque élevé

---

## Références

- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why tree-based models still outperform deep learning on tabular data.* NeurIPS 2022. arXiv:2207.08815
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
- Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
