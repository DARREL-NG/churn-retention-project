# Système Intelligent Multi-Modèles — Rétention Client & Risque de Revenus

Projet académique EFREI M1 Data Engineering — RNCP40875 Bloc 2

## Objectif
Prédire le **churn client** (départ abonné) sur un dataset SaaS de 10 000 clients.  
Livrable final : dashboard Streamlit décisionnel + API FastAPI + rapport.

## Stack technique
- **ML** : scikit-learn, XGBoost, LightGBM, Keras/TensorFlow
- **Interprétabilité** : SHAP
- **Dashboard** : Streamlit + Plotly
- **API** : FastAPI + Pydantic
- **Versioning** : joblib (sklearn), .keras (MLP)

## Installation
```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

## Utilisation
```bash
# Lancer le dashboard
streamlit run dashboard/app.py

# Lancer l'API (optionnel)
uvicorn api.main:app --reload
```

## Structure du projet
```
data/raw/           → customer_churn.csv (non versionné)
notebooks/          → EDA exploratoire
src/                → code modulaire (preprocessing, modèles, évaluation, SHAP)
dashboard/          → application Streamlit métier
api/                → API REST FastAPI
models/             → modèles sérialisés (non versionnés)
reports/            → figures + rapport final
```

## Modèles entraînés
| Modèle             | Type       | Librairie     |
|--------------------|------------|---------------|
| Régression logistique | Baseline | scikit-learn |
| Random Forest      | Ensemble   | scikit-learn  |
| XGBoost            | Boosting   | xgboost       |
| MLP                | Deep Learning | Keras/TF   |

## Métriques prioritaires
Recall (minimiser faux-négatifs) > F1 > PR-AUC > ROC-AUC
(Un client qui churne non détecté coûte plus cher qu'une fausse alarme)
