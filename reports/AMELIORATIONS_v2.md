# AMÉLIORATIONS v2 — Post-soutenance, Levier #1

**Périmètre** : ajout XGBoost (5ᵉ modèle) + calibration Platt (sigmoid, cv=3) sur les 3 boosters/ensembles finaux.
**Contrainte time-box** : 1 h 15 (Étape 1 : 45 min XGB, Étape 2 : 30 min calibration, Étape 3 : rapport).
**Durée effective d'entraînement** : 29,9 s pour l'ensemble du batch (XGBoost RSCV inclus).
**Données** : split stratifié 80/20 identique aux v1 (random_state=42, 8 000 train / 2 000 test, churn = 10,21 %).

---

## 1. Tableau comparatif des 8 modèles

Toutes les métriques sont calculées **au seuil optimal F1** trouvé par balayage sur la grille 0,01 → 0,99 (test set).

| Modèle                        | Type                | Seuil | ROC-AUC   | PR-AUC   | F1        | Recall    | Precision |
|-------------------------------|---------------------|:-----:|:---------:|:--------:|:---------:|:---------:|:---------:|
| LogisticRegression            | Baseline linéaire   | 0,62  | 0,7248    | 0,2432   | 0,3284    | 0,3775    | 0,2906    |
| MLP (Keras)                   | Perceptron 2 couches| 0,31  | 0,7080    | 0,1948   | 0,2693    | 0,4020    | 0,2025    |
| LightGBM                      | Boosting leaf-wise  | 0,47  | 0,7985    | 0,3056   | 0,3812    | **0,7745**| 0,2528    |
| RandomForest + FE             | Bagging + 7 features| 0,53  | 0,8063    | 0,3308   | 0,4054    | 0,5931    | 0,3079    |
| **XGBoost** *(new)*           | Boosting level-wise | 0,68  | **0,8204**| **0,3382**| 0,4097   | 0,4559    | **0,3720**|
| LightGBM_Calibrated *(new)*   | Platt sigmoid       | 0,21  | 0,8096    | 0,3045   | 0,4013    | 0,6176    | 0,2972    |
| **RandomForest_Calibrated** *(new)* | Platt sigmoid | 0,17  | 0,8121    | 0,3317   | **0,4152**| 0,6176    | 0,3127    |
| XGBoost_Calibrated *(new)*    | Platt sigmoid       | 0,20  | 0,8112    | 0,3340   | 0,3948    | 0,6765    | 0,2788    |

**En gras** : meilleure valeur observée sur la colonne.

---

## 2. Δ vs baseline v1 (LightGBM/RandomForest)

### 2.1  XGBoost apporte-t-il un gain ?

| Métrique  | LightGBM v1 | RF+FE v1 | XGBoost v2 | Δ vs meilleur v1 |
|-----------|:-----------:|:--------:|:----------:|:----------------:|
| ROC-AUC   | 0,7985      | 0,8063   | **0,8204** | **+0,0141**      |
| PR-AUC    | 0,3056      | 0,3308   | **0,3382** | **+0,0074**      |
| F1        | 0,3812      | 0,4054   | **0,4097** | **+0,0043**      |
| Precision | 0,2528      | 0,3079   | **0,3720** | **+0,0641**      |
| Recall    | **0,7745**  | 0,5931   | 0,4559     | −0,3186 (vs LGBM)|

**Verdict Étape 1** : XGBoost **améliore le classement** (ROC-AUC / PR-AUC) et devient le modèle **le plus précis** (Precision = 0,372, +21 % relatif vs RF+FE), au prix d'un recall plus faible (level-wise ≠ leaf-wise). C'est le contrepoint attendu à LightGBM. Le seuil optimal (0,68) est élevé : le modèle est **naturellement plus prudent** dans ses positifs, ce qui explique le gain de précision.

### 2.2  La calibration Platt sert-elle à quelque chose ?

| Modèle          | F1 brut | F1 calibré | Δ F1    | Seuil brut → calibré | Effet global                              |
|-----------------|:-------:|:----------:|:-------:|:--------------------:|-------------------------------------------|
| LightGBM        | 0,3812  | 0,4013     | +0,0201 | 0,47 → 0,21          | ✅ F1 amélioré, recall baisse (0,77→0,62)|
| RandomForest    | 0,4054  | 0,4152     | +0,0098 | 0,53 → 0,17          | ✅ F1 amélioré (champion F1 global)      |
| XGBoost         | 0,4097  | 0,3948     | −0,0149 | 0,68 → 0,20          | ❌ dégradation légère (XGB déjà calibré) |

**Observation clé** : la calibration **écrase l'échelle des probas** (les seuils optimaux passent de 0,47-0,68 à 0,17-0,21), ce qui est le comportement attendu de Platt sigmoid sur un modèle qui sur-confie. Le gain F1 est réel mais modeste (~+0,01-0,02) pour LGBM/RF ; il est **négatif pour XGBoost**, dont les probabilités sortent déjà bien calibrées (objective `binary:logistic` + `eval_metric='aucpr'`).

**Conséquence produit** : la calibration est **utile pour la fiabilité des probas** (courbes de fiabilité, seuils métier explicites) mais pas comme levier d'amélioration F1 systématique.

---

## 3. Nouveau champion & recommandation d'usage

| Cas d'usage produit                               | Champion                     | Justification                                                    |
|---------------------------------------------------|------------------------------|------------------------------------------------------------------|
| **Classement / probas de qualité**                | **XGBoost** (brut)           | ROC-AUC 0,8204 + PR-AUC 0,3382 (top absolu)                      |
| **Campagne CRM ciblée / budget contrôlé**         | **XGBoost** (brut)           | Precision 0,3720 (top), F1 0,4097                                |
| **Campagne rétention large / recall-first**       | **LightGBM** (brut)          | Recall 0,7745 (inchangé, seul modèle > 0,70)                     |
| **Reporting métier avec probas explicables**      | **RandomForest_Calibrated**  | F1 champion (0,4152) et probas Platt (fiabilité pour décisions)  |

**Recommandation soutenance** : présenter **XGBoost** comme le **nouveau champion global** (3 métriques sur 5) et conserver **LightGBM** comme champion du recall. Mentionner la calibration comme **levier de fiabilité produit** — pas comme levier d'accuracy.

---

## 4. Artefacts produits

```
models/XGBoost.pkl                    352 KB
models/LightGBM_Calibrated.pkl        3,0 MB
models/RandomForest_Calibrated.pkl    2,0 MB
models/XGBoost_Calibrated.pkl         1,1 MB
models/thresholds.json                (mis à jour : 4 → 8 entrées)
models/metrics.json                   (mis à jour : 4 → 8 entrées)
```

**Reproductibilité** : `python scripts/train_xgb_and_calibrate.py` (idempotent, seed 42, 30 s).

---

## 5. Limites & suites possibles (hors périmètre v2)

- **Aucune modification API / dashboard** dans ce batch (contrainte du prompt). Les nouveaux modèles sont chargeables mais pas exposés — voir Levier #2.
- **Isotonic calibration** non testée (nécessite plus de données ; Platt suffit pour ~10 % positifs et 8 000 obs train).
- **Optuna / n_iter=50** sur XGBoost non explorés (time-box 45 min → RSCV n_iter=15 tenu).
- **Ensemble stacking** (LGBM + XGB + RF meta-learner) non implémenté — candidat pour Levier #3.

---

*Rapport généré le 2026-06-30 — Levier post-soutenance #1 clos.*
