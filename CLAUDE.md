# CLAUDE.md — Contexte Projet Churn Retention

## Identité du projet
**Projet académique noté** — Master 1 Data Engineering, EFREI, certification RNCP40875 — Bloc 2  
**Projet 2** : Système Intelligent Multi-Modèles pour la Rétention Client et l'Évaluation du Risque de Revenus  
**Tâche** : Classification binaire — prédire `churn` (0/1)

## Dataset
- Fichier : `data/raw/customer_churn.csv` (10 000 clients SaaS, Kaggle)
- Cible : `churn` (binaire, classes déséquilibrées)
- Variables clés : age, gender, tenure, contract_type, monthly_charges, total_revenue, payment_failures, support_tickets, session_duration, login_frequency, nps_score

## Architecture
```
churn-retention-project/
├── data/{raw,processed}/
├── notebooks/01_eda.ipynb
├── src/{data,models,evaluation,interpretability}/
├── api/                    # FastAPI (optionnel)
├── dashboard/app.py        # Streamlit (OBLIGATOIRE)
├── models/                 # .pkl, .keras sérialisés
├── reports/figures/
├── tests/
└── requirements.txt
```

## Règles méthodologiques NON NÉGOCIABLES
- `random_state=42` partout, seeds fixés (numpy, tensorflow, torch)
- **Zéro data leakage** : Pipeline sklearn fitté UNIQUEMENT sur train
- Stratified split 80/20 + StratifiedKFold (CV)
- Gestion déséquilibre : `class_weight='balanced'` ou SMOTE
- Sérialisation : `joblib` pour sklearn, `.keras` pour MLP
- Code commenté en français, type-hinté, idiomatique

## Exigences fonctionnelles
- **EF1** : Pipeline `ColumnTransformer` (imputation + scaling + encoding)
- **EF2** : ≥ 4 modèles dont 1 DL (LogReg, RandomForest, XGBoost/LGBM, MLP Keras)
- **EF3** : Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, courbes, matrices de confusion
- **EF4** : Dashboard Streamlit métier (KPIs, prédiction individuelle, simulation, comparaison)
- **EF5** : API FastAPI optionnelle mais valorisée (`POST /predict`, `GET /health`)
- **EF6** : SHAP global + local, feature importance native + permutation

## Plan d'étapes
1. ✅ Initialisation (structure, Git, requirements)
2. EDA (notebook + figures dans reports/figures/)
3. Pipeline preprocessing (ColumnTransformer)
4. Modélisation (4 modèles + tuning)
5. Évaluation comparative
6. Interprétabilité (SHAP)
7. Dashboard Streamlit
8. API FastAPI (optionnel)
9. Rapport + présentation

## Rôle de Claude
Ingénieur IA / consultant Data Science senior — explique les choix avant de coder,
présente les trade-offs quand plusieurs options existent, commits Git à chaque étape.
