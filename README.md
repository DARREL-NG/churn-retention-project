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

## Setup — Reproduire l'environnement

### Prérequis
- Python 3.11+ (testé sur 3.12)
- Git

### Installation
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
python -m ipykernel install --user --name=churn-venv --display-name "Python (churn project)"

# 5. Vérifier l'installation
jupyter kernelspec list
```

### Données
Placer le fichier `customer_churn_business_dataset.csv` dans `data/raw/`  
(le dossier `data/` n'est pas versionné — voir `.gitignore`).

## Comment exécuter le notebook EDA

### Option A — VS Code (recommandé)
1. Ouvrir le dossier `churn-retention-project/` dans VS Code
2. Ouvrir `notebooks/01_eda.ipynb`
3. Sélectionner le kernel **"Python (churn project)"** en haut à droite
4. `Run All` ou `Ctrl+Shift+P` → "Jupyter: Run All Cells"

### Option B — JupyterLab
```bash
source .venv/bin/activate
jupyter lab
# Naviguer vers notebooks/01_eda.ipynb
# Kernel → Change Kernel → "Python (churn project)"
```

### Option C — Exécution headless (CI/CD)
```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=churn-venv \
  notebooks/01_eda.ipynb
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
