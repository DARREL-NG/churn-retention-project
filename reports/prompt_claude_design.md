# MEGA-PROMPT — Présentation PowerPoint Projet Churn Intelligence
# À copier-coller dans Claude Design

---

```
Tu es un designer PowerPoint expert en Data Science et consulting. Ta mission est de créer une présentation professionnelle, visuellement exceptionnelle, destinée à une soutenance académique de niveau Master. Chaque slide doit être prête à l'emploi, avec visuels intégrés, speaker notes, et attribution des présentateurs.

═══════════════════════════════════════════════════════════════════
CONTEXTE DU PROJET
═══════════════════════════════════════════════════════════════════

Projet : Système Intelligent Multi-Modèles pour la Rétention Client et l'Évaluation du Risque de Revenus
École  : EFREI Paris — Master 1 Data Engineering & AI
Module : Data Science — Certification RNCP40875 (Bloc 2)
Année  : 2025-2026
Enseignante : Sarah Malaeb
Groupe : Groupe 13
Membres :
  • Darrel NGADJUI
  • Yannick ONGOLO

Format  : Soutenance orale + démonstration live du dashboard
Durée   : 15-20 minutes
Audience : Mme Malaeb + camarades de promo (profil mixte tech/business)

Posture à adopter : consultants Data Science qui pitchent une solution IA
à un comité de direction — pas un exposé académique, pas une démo
technique froide : une HISTOIRE avec un problème, une solution, des résultats.

═══════════════════════════════════════════════════════════════════
CHIFFRES RÉELS DU PROJET (extraits du code — ne rien inventer)
═══════════════════════════════════════════════════════════════════

DATASET :
  • 10 000 clients SaaS (source : Kaggle)
  • 30 variables explicatives (19 numériques, 11 catégorielles)
  • Taux de churn : 10.21% (1 021 churners / 8 979 fidèles)
  • Revenu total portefeuille : $10 570 180
  • Revenu à risque (clients qui ont churné) : $862 640 (8.2% du CA)
  • Revenu sécurisé : $9 707 540

CHURN PAR SEGMENT :
  • SME      : 10.93% de churn — revenu à risque $290 650
  • Individual: 9.98%  de churn — revenu à risque $495 820
  • Enterprise: 9.42%  de churn — revenu à risque $76 170

CHURN PAR CONTRAT :
  • Monthly   : 10.33%
  • Quarterly : 9.93%
  • Yearly    : 10.34%  ← contre-intuitif, à noter

INSIGHTS EDA CLÉS :
  • CSAT Score ≤ 2 → taux de churn 23-26% (vs 7-8% pour CSAT ≥ 3)
    - CSAT 1.0 : 23.53% churn (n=221)
    - CSAT 2.0 : 26.02% churn (n=1 322)
    - CSAT 3.0 : 7.93%  churn (n=3 380)
    - CSAT 4.0 : 6.73%  churn (n=3 523)
  • Payment Failures ≥ 2 → taux de churn 21-33%
    - 0-1 échec : ~8.7% churn (base)
    - 2 échecs  : 25.26% churn (+190%)
    - 3 échecs  : 21.54% churn
  • Corrélations les plus fortes avec churn :
    - csat_score        : -0.158 (négatif → score bas = churn)
    - tenure_months     : -0.117 (négatif → récent = churn)
    - payment_failures  : +0.113 (positif → échecs = churn)
    - monthly_logins    : -0.098 (négatif → peu actif = churn)

PERFORMANCES DES 4 MODÈLES (test set, n=2 000, seuil 0.5) :
  ┌─────────────────────┬─────────┬────────┬────────┬────────┬───────────┐
  │ Modèle              │ ROC-AUC │ PR-AUC │ Recall │ F1     │ Precision │
  ├─────────────────────┼─────────┼────────┼────────┼────────┼───────────┤
  │ Logistic Regression │  0.7248 │ 0.2432 │ 0.6471 │ 0.2851 │  0.1828   │
  │ Random Forest       │  0.8100 │ 0.3091 │ 0.3627 │ 0.3402 │  0.3203   │
  │ LightGBM            │  0.7985 │ 0.3056 │ 0.6961 │ 0.3684 │  0.2504   │
  │ MLP (Keras)         │  0.7080 │ 0.1948 │ 0.3627 │ 0.2919 │  0.2442   │
  └─────────────────────┴─────────┴────────┴────────┴────────┴───────────┘

SEUIL OPTIMAL (F1) :
  • Logistic Regression : seuil 0.62 → F1=0.328
  • Random Forest       : seuil 0.43 → F1=0.414
  • LightGBM            : seuil 0.47 → F1=0.381
  • MLP                 : seuil 0.50 → F1=0.292

MODÈLE RETENU : LightGBM
  Justification : meilleur Recall (0.696 → détecte 70% des churners),
  meilleur F1 au seuil par défaut, natif pour données tabulaires,
  TreeExplainer SHAP disponible (interprétabilité exacte et rapide).

TOP 10 FEATURES SHAP (LightGBM, n=500 observations) :
  1. csat_score           — |mean SHAP| = 0.529
  2. tenure_months        — |mean SHAP| = 0.290
  3. payment_failures     — |mean SHAP| = 0.282
  4. monthly_logins       — |mean SHAP| = 0.281
  5. total_revenue        — |mean SHAP| = 0.136
  6. last_login_days_ago  — |mean SHAP| = 0.103
  7. avg_resolution_time  — |mean SHAP| = 0.070
  8. avg_session_time     — |mean SHAP| = 0.065
  9. email_open_rate      — |mean SHAP| = 0.053
  10. nps_score           — |mean SHAP| = 0.047

LIVRABLES TECHNIQUES RÉALISÉS :
  ✅ Pipeline sklearn (ColumnTransformer + Classifier) — zéro data leakage
  ✅ 4 modèles entraînés + RandomizedSearchCV PR-AUC
  ✅ Dashboard Streamlit (4 tabs : KPIs, prédiction SHAP, comparaison, simulation)
  ✅ API REST FastAPI (4 endpoints : /health, /models, /predict, /predict/explain)
  ✅ Interprétabilité SHAP globale + locale (waterfall individuel)

═══════════════════════════════════════════════════════════════════
CONTRAINTES DE DESIGN — À RESPECTER ABSOLUMENT
═══════════════════════════════════════════════════════════════════

Style général :
  • Moderne, aéré, dynamique — posture "masterclass" et non "exposé scolaire"
  • Fond SOMBRE recommandé : deep navy (#0F1840 ou similaire) avec accents
    turquoise/indigo (#38BDF8, #818CF8) et orange (#F59E0B) pour les alertes
  • Alternative acceptable : fond blanc cassé premium avec éléments dark
  • En cas de doute : choisir le rendu le plus professionnel

Typographie :
  • Titres : Poppins Bold ou Inter Bold — taille ≥ 36pt sur les titres
  • Corps : Inter Regular 20-24pt
  • Labels/captions : Inter Light 14-16pt
  • JAMAIS de Times New Roman, Arial ou police système datée

Règle du contenu :
  • MAX 6 lignes de texte par slide, MAX 6 mots par ligne (règle 6×6)
  • Pas de bullet points classiques sur les slides de fond : préférer
    des blocs visuels, des icônes + label, des données chiffrées mises en avant
  • Les détails et explications sont dans les speaker notes — pas sur le slide

Visuels :
  • Data viz épurées, sur fond légèrement différent du fond principal (cards)
  • Icônes minimalistes (style Lucide, Heroicons, ou Feather)
  • Schémas d'architecture : clean, avec flèches nettes et couleurs cohérentes
  • Graphiques : barres horizontales, donut charts, radar chart — pas de camemberts 3D

Animations :
  • Transitions entre slides : Fade ou Morph (pas de Cube ni Wipe)
  • Apparitions des éléments : séquentiel de gauche à droite / haut en bas
  • Aucune animation "kitch" (effets de rebond, spirales, zooms violents)

Cohérence :
  • Même header/footer sur toutes les slides (logo EFREI si disponible, numéro slide)
  • Palette de couleurs strictement identique sur toutes les slides
  • Grid layout : marges uniformes, alignement pixel-perfect

═══════════════════════════════════════════════════════════════════
STRUCTURE COMPLÈTE DES 14 SLIDES
═══════════════════════════════════════════════════════════════════

────────────────────────────────────────────────────────────────
SLIDE 1 — COUVERTURE
Présentateur : les deux ensemble (ouverture)
────────────────────────────────────────────────────────────────

Titre principal (grand, centré) :
  "Churn Intelligence"

Sous-titre accrocheur :
  "Prédire, Expliquer, Agir — Avant qu'il soit trop tard"

Éléments visuels :
  • Fond dark navy avec dégradé subtil vers indigo en bas
  • Icône principale : bouclier avec IA ou graphe de réseau neuronal — style
    vectoriel épuré, couleur turquoise/indigo
  • Ligne de séparation fine entre titre et infos groupe
  • Bloc en bas à droite :
      Groupe 13 — Darrel NGADJUI & Yannick ONGOLO
      EFREI Paris — M1 Data Engineering & AI — 2025-2026
      Sarah Malaeb
  • Logo EFREI Paris en haut à gauche (ou placeholder si non disponible)

Ton : impactant, sobre, professionnel — comme une slide de présentation McKinsey

Speaker notes (Darrel + Yannick) :
  "Bonjour à toutes et à tous. Nous sommes Darrel Ngadjui et Yannick Ongolo,
  groupe 13. Aujourd'hui, on va vous parler de churn — le départ silencieux
  des clients — et de comment l'IA peut l'anticiper. En 15 minutes, on vous
  présente un système complet : des données brutes jusqu'au dashboard
  décisionnel, en passant par 4 modèles de machine learning. On commence."

────────────────────────────────────────────────────────────────
SLIDE 2 — LE PROBLÈME BUSINESS
Présentateur : Yannick
────────────────────────────────────────────────────────────────

Titre : "Un client perdu, c'est bien plus qu'une ligne dans un tableur"

Contenu (3 blocs chiffrés, style KPI cards) :
  • KPI 1 (alerte rouge) : "10.21%" — "des clients churntent chaque année"
  • KPI 2 (alerte orange) : "$862 640" — "de revenu annuel à risque"
  • KPI 3 (info bleue) : "5 à 7×" — "plus cher d'acquérir que de fidéliser"
    (source : Reichheld, 1996 — à noter en petite police)

Ligne de punch en dessous :
  "8.2% du CA de l'entreprise part sans qu'on l'ait vu venir."

Visuel complémentaire :
  • Graphe donut ou barres : $862K (rouge) vs $9.7M (vert) — revenu à risque
    vs revenu sécurisé — visuellement frappant

Ton : urgence business, pas de jargon technique

Speaker notes (Yannick) :
  "Voilà le problème. Sur 10 000 clients SaaS, 1 021 ont churné. Ça représente
  862 000 dollars de revenu perdu — 8.2% du CA total. Et selon la littérature,
  acquérir un nouveau client coûte 5 à 7 fois plus cher que d'en garder un.
  Le manque à gagner est donc bien supérieur au chiffre affiché. Notre mission :
  détecter ces départs AVANT qu'ils surviennent."

────────────────────────────────────────────────────────────────
SLIDE 3 — NOTRE APPROCHE EN UN VISUEL
Présentateur : Darrel
────────────────────────────────────────────────────────────────

Titre : "Un système end-to-end : de la donnée à la décision"

Visuel principal : schéma d'architecture horizontal (5 blocs en pipeline) :

  [📥 Données brutes]
       ↓
  [⚙️ Pipeline ML]
  (preprocessing + 4 modèles)
       ↓
  [🧠 LightGBM retenu]
  (meilleur Recall : 69.6%)
       ↓
  [🔍 Interprétabilité SHAP]
  (pourquoi ce client churne ?)
       ↓
  [📊 Dashboard + API]
  (Streamlit + FastAPI)

Chaque bloc dans une card avec icône + label + couleur distincte.
Flèches animées de gauche à droite (apparition séquentielle).

Note en bas : "Zéro data leakage · Reproductible · Déployable"

Ton : vue d'ensemble synthétique, inspirant confiance technique

Speaker notes (Darrel) :
  "Notre approche se déroule en 5 étapes. On part des données brutes, on les
  fait passer dans un pipeline sklearn qui garantit zéro data leakage. On
  entraîne 4 modèles en parallèle — Régression Logistique, Random Forest,
  LightGBM, et un réseau de neurones. On retient LightGBM, le plus performant.
  SHAP nous permet d'expliquer chaque prédiction. Et tout ça est accessible
  via un dashboard Streamlit et une API REST."

────────────────────────────────────────────────────────────────
SLIDE 4 — LE DATASET
Présentateur : Yannick
────────────────────────────────────────────────────────────────

Titre : "10 000 clients SaaS — 30 signaux à analyser"

Contenu en 3 colonnes :

  Col 1 — Chiffres clés :
    • 10 000 clients
    • 30 variables
    • 19 numériques / 11 catégorielles
    • Source : Kaggle (données réalistes simulées)

  Col 2 — Variables clés (avec icônes) :
    • ⭐ Satisfaction client (CSAT 1-5, NPS)
    • 💳 Paiement (échecs, montants)
    • 📅 Engagement (connexions, sessions)
    • 📞 Support (tickets, plaintes)
    • 💰 Valeur client (revenu, ancienneté)

  Col 3 — Défi technique :
    • Déséquilibre classes : 90% / 10%
    • Valeurs manquantes : complaint_type (20% NA → informatif)
    • Hétérogénéité : features numériques + catégorielles

Visuel : tableau simplifié des 5-6 variables les plus importantes,
avec leur type et plage de valeurs

Ton : factuel, structuré, montre la maîtrise du sujet

Speaker notes (Yannick) :
  "Le dataset contient 10 000 observations avec 30 variables — un mix de
  données comportementales, financières et relationnelles. Le principal défi :
  un fort déséquilibre — seulement 10% de churners. Ça signifie qu'un modèle
  naïf qui prédit 'jamais de churn' serait précis à 90% mais totalement
  inutile. Il faut des métriques adaptées : on reviendra là-dessus."

────────────────────────────────────────────────────────────────
SLIDE 5 — EDA : LES 3 INSIGHTS QUI ONT TOUT CHANGÉ
Présentateur : Darrel
────────────────────────────────────────────────────────────────

Titre : "Les données ne mentent pas — 3 signaux d'alarme"

Layout : 3 blocs visuels côte à côte (chacun = 1 insight clé)

  Bloc 1 — CSAT Score :
    Visuel : barres colorées CSAT 1→5, rouge sur 1-2, vert sur 3-5
    Chiffre clé en gros : "26%" de churn quand CSAT = 2
    Label : "La satisfaction client est le signal #1"

  Bloc 2 — Échecs de paiement :
    Visuel : barres simples Failures 0→3+
    Chiffre clé en gros : "×3" le risque dès 2 échecs de paiement
    Label : "2 échecs = signal d'alarme immédiat"

  Bloc 3 — Ancienneté :
    Visuel : courbe décroissante churn rate vs tenure_months
    Chiffre clé en gros : "-11.7%" corrélation ancienneté/churn
    Label : "Les premiers mois sont critiques"

Ton : storytelling data, "on a trouvé quelque chose d'important"

Speaker notes (Darrel) :
  "L'analyse exploratoire nous a révélé 3 signaux très forts. Premier signal :
  quand le CSAT tombe à 2, le churn explose à 26% — contre seulement 7% au-
  dessus de 3. C'est un basculement brutal. Deuxième : dès 2 échecs de
  paiement, le risque triple. Troisième : les clients récents churntent plus —
  l'onboarding est critique. Ces 3 insights ont directement guidé notre
  sélection de features et nos recommandations métier."

────────────────────────────────────────────────────────────────
SLIDE 6 — MÉTHODOLOGIE
Présentateur : Yannick
────────────────────────────────────────────────────────────────

Titre : "Un pipeline rigoureux — zéro compromis sur la rigueur"

Contenu en 2 colonnes :

  Col gauche — Schéma pipeline sklearn :
    X_raw → [Imputation médiane + StandardScaler] (numériques)
           → [Imputation 'no_complaint' + OneHotEncoder] (catégorielles)
           → ColumnTransformer → Classifier
    Note visuelle : "Fitté UNIQUEMENT sur le train — zéro data leakage"

  Col droite — 3 choix méthodologiques :
    ① Split stratifié 80/20 · seed=42
       → garantit même taux de churn train/test

    ② Validation croisée 5-fold StratifiedKFold
       → robustesse des hyperparamètres

    ③ Métrique d'optimisation : PR-AUC
       → ROC-AUC trop optimiste sur données déséquilibrées

    Note : gestion déséquilibre par modèle :
    • class_weight='balanced' (LogReg, MLP)
    • balanced_subsample (RF)
    • is_unbalance=True (LightGBM)

Ton : technique mais clair — montre la maîtrise des pièges classiques

Speaker notes (Yannick) :
  "La rigueur méthodologique est non négociable. Tout le preprocessing est
  encapsulé dans un Pipeline sklearn — ce qui garantit qu'aucune information
  du test set ne contaminent l'entraînement. On optimise sur le PR-AUC plutôt
  que le ROC-AUC, car avec 10% de positifs, le ROC est biaisé à la hausse.
  Et on adapte la gestion du déséquilibre à chaque algorithme — pas de
  solution unique."

────────────────────────────────────────────────────────────────
SLIDE 7 — COMPARAISON DES 4 MODÈLES
Présentateur : Darrel
────────────────────────────────────────────────────────────────

Titre : "4 modèles. Un gagnant clair sur la métrique qui compte."

Visuel 1 — Tableau des métriques (style cards colorées, une par modèle) :

  ┌──────────────────────┬─────────┬────────┬────────┬────────┐
  │ Modèle               │ ROC-AUC │ PR-AUC │ Recall │ F1     │
  ├──────────────────────┼─────────┼────────┼────────┼────────┤
  │ 🔵 Logistic Reg.     │  0.725  │  0.243 │  0.647 │  0.285 │
  │ 🟢 Random Forest     │  0.810  │  0.309 │  0.363 │  0.340 │
  │ 🟠 LightGBM ★        │  0.799  │  0.306 │  0.696 │  0.368 │
  │ 🩷 MLP (Keras)       │  0.708  │  0.195 │  0.363 │  0.292 │
  └──────────────────────┴─────────┴────────┴────────┴────────┘
  (★ = modèle retenu — cellule Recall LightGBM en surbrillance)

Visuel 2 — Radar chart (spider chart) des 4 modèles sur 4 dimensions :
  ROC-AUC · PR-AUC · Recall · F1
  Chaque modèle = une couleur distinctive
  LightGBM clairement dominant sur Recall

Mise en avant graphique de la métrique prioritaire :
  Encadré/badge : "Métrique clé : Recall — détecter le maximum de churners"

Ton : comparaison factuelle, conclusion claire

Speaker notes (Darrel) :
  "On a entraîné 4 modèles : une Régression Logistique comme baseline, un
  Random Forest, LightGBM — notre meilleur — et un réseau de neurones. Sur
  le Recall, LightGBM détecte 69.6% des churners contre 36% pour le Random
  Forest. C'est la métrique qui compte : un churner non détecté, c'est un
  client perdu pour de bon. Le MLP sous-performe — cohérent avec la
  littérature : les arbres dominent sur les données tabulaires."

────────────────────────────────────────────────────────────────
SLIDE 8 — LE MODÈLE RETENU ET POURQUOI
Présentateur : Yannick
────────────────────────────────────────────────────────────────

Titre : "LightGBM — La combinaison gagnante"

Layout : grand visuel LightGBM au centre, 3 arguments autour

  Centre : Logo/icône LightGBM (gradient orange-jaune) avec
    badge "Recall = 69.6%" en très grand

  Argument 1 (gauche) — Performance :
    Icône : graphe montant
    "Meilleur Recall (69.6%)
     Meilleur F1 (0.368)
     ROC-AUC 0.799"

  Argument 2 (haut) — Interprétabilité :
    Icône : loupe
    "SHAP TreeExplainer natif
     Explication en millisecondes
     Waterfall par client"

  Argument 3 (droite) — Efficacité :
    Icône : éclair
    "Entraînement rapide
     Gère le déséquilibre natif
     Robuste sur données hétérogènes"

  Note bas : "Seuil optimal : 0.47 → F1 = 0.381 · Recommandé en prod : 0.40"

Ton : décision argumentée de consultant, pas une opinion

Speaker notes (Yannick) :
  "On retient LightGBM pour trois raisons. La performance d'abord : meilleur
  Recall, ce qui est notre priorité — un faux négatif coûte plus cher qu'un
  faux positif. L'interprétabilité ensuite : SHAP TreeExplainer produit des
  explications exactes en quelques millisecondes. Et l'efficacité opérationnelle :
  il gère nativement le déséquilibre et se déploie facilement en production via
  notre API FastAPI."

────────────────────────────────────────────────────────────────
SLIDE 9 — INTERPRÉTABILITÉ SHAP
Présentateur : Darrel
────────────────────────────────────────────────────────────────

Titre : "SHAP — Ce que le modèle nous apprend sur le churn"

Layout : 2 colonnes

  Col gauche — Bar chart horizontal (top 5 features SHAP) :
    Visuel : barres horizontales du plus impactant au moins
      1. csat_score         ████████████████ 0.529
      2. tenure_months      █████████        0.290
      3. payment_failures   █████████        0.282
      4. monthly_logins     █████████        0.281
      5. total_revenue      ████             0.136
    Couleurs : rouge pour facteurs de churn, bleu pour facteurs protecteurs
    Titre du graphique : "|mean SHAP| — LightGBM sur 500 observations"

  Col droite — Exemple waterfall d'un churner :
    Visuel simplifié : barre de départ (base rate 10%) avec flèches
    montrant les contributions de chaque feature sur un client réel
    Exemple narratif :
      "Ce client a churné parce que :
       → CSAT = 2 (+churn)
       → 3 échecs de paiement (+churn)
       → Seulement 4 connexions/mois (+churn)"
    Conclusion : "Proba churn : 73.6%"

  Note bas (important) :
    "5/5 top features identiques entre LightGBM et Random Forest → signal robuste"

Ton : insight métier — "voici ce qui explique concrètement le churn"

Speaker notes (Darrel) :
  "SHAP nous permet de répondre à la question que tout directeur commercial
  poserait : pourquoi ce client va churner ? Ce n'est pas une boîte noire.
  Le CSAT Score est de loin le signal le plus fort, suivi de l'ancienneté,
  des échecs de paiement et de la fréquence de connexion. Et ces 5 features
  sont identiques entre LightGBM et Random Forest — ça confirme qu'on ne
  mesure pas du bruit, mais un vrai signal."

────────────────────────────────────────────────────────────────
SLIDE 10 — DÉMONSTRATION DASHBOARD
Présentateur : Yannick
────────────────────────────────────────────────────────────────

Titre : "Du modèle au décideur — le dashboard Streamlit"

Layout : grande capture d'écran du dashboard occupant 75% de la slide
  (screenshot du dashboard dark avec les 4 KPI cards + graphiques Plotly)

  Overlay annotations (petites flèches + labels) :
    → Flèche vers KPI cards : "KPIs en temps réel"
    → Flèche vers graphique segment : "Churn par segment"
    → Flèche vers onglets : "4 onglets : Vue · Prédiction · Comparaison · Simulation"

  Bloc texte à droite ou en bas :
    "4 modules en 1 dashboard :
     📊 Vue d'ensemble — KPIs & segmentation
     🔍 Prédiction individuelle + SHAP
     📈 Comparaison des 4 modèles
     🎛️ Simulation what-if"

  Badge technique en bas :
    "Streamlit · Plotly · FastAPI · sklearn · SHAP"

Ton : démo visuelle — laisser parler l'image

Speaker notes (Yannick) :
  "Voici notre dashboard, accessible depuis un navigateur. On va maintenant
  faire une démo live — [basculer sur le dashboard]. Je vais vous montrer
  comment un responsable CRM peut en 30 secondes identifier un client à
  risque, comprendre pourquoi il va churner grâce au waterfall SHAP, et
  simuler l'impact d'une action de rétention sur la probabilité de churn."
  [NB : prévoir 3-4 minutes de démo live à ce moment]

────────────────────────────────────────────────────────────────
SLIDE 11 — RECOMMANDATIONS BUSINESS
Présentateur : Darrel
────────────────────────────────────────────────────────────────

Titre : "3 actions concrètes pour votre équipe CRM"

Layout : 3 blocs verticaux, chacun = 1 recommandation

  Action 1 — CSAT Alert (icône : cloche d'alarme, couleur rouge) :
    Titre : "Alerte CSAT automatique"
    Détail : "Déclencher un contact CS dès CSAT ≤ 2
              → couvre 23-26% des churners potentiels
              → action possible : geste commercial, rappel managérial"

  Action 2 — Payment Watch (icône : carte bancaire, couleur orange) :
    Titre : "Surveillance paiements"
    Détail : "Relance proactive dès 2 échecs de paiement
              → risque ×3 vs clients sans échec
              → action : régularisation facilitée, délai de grâce"

  Action 3 — Onboarding Boost (icône : fusée/sprint, couleur turquoise) :
    Titre : "Onboarding renforcé"
    Détail : "Suivi hebdomadaire des clients < 6 mois
              → tenure_months = 2e signal SHAP le plus fort
              → action : call J+7, J+30, check engagement features"

  Note bas : "Déploiement via API : POST /predict/explain → score + top features → action CRM automatique"

Ton : consultant qui livre des livrables actionnables, pas un chercheur qui publie

Speaker notes (Darrel) :
  "Nos recommandations sont directement dérivées des features SHAP. Première
  action : une alerte automatique dès que le CSAT tombe à 2 — c'est le signal
  le plus fort. Deuxième : surveiller les échecs de paiement, le risque triple
  à partir de 2 échecs. Troisième : renforcer l'onboarding — les premiers mois
  sont critiques. Ces trois actions seules permettraient d'adresser la majorité
  des churners identifiés par le modèle."

────────────────────────────────────────────────────────────────
SLIDE 12 — LIMITES ET PERSPECTIVES
Présentateur : Yannick
────────────────────────────────────────────────────────────────

Titre : "Honnêteté intellectuelle — et suite naturelle"

Layout : 2 colonnes équilibrées

  Col gauche — Limites actuelles (icône : triangle attention) :
    • Dataset synthétique (Kaggle) — à valider sur données réelles
    • Pas de dimension temporelle (séries de comportement)
    • MLP sous-optimal — nécessiterait TabNet ou plus de données
    • Pas de monitoring de drift en production

  Col droite — Perspectives (icône : fusée) :
    • Intégration CRM réelle (Salesforce, HubSpot)
    • Ajout features de tendance (growth rate sur 3 mois glissants)
    • Monitoring Evidently AI (dérive de distribution)
    • Score de valeur vie client (LTV × churn proba = priorité)
    • MLflow pour le versioning des modèles

Ton : maturité professionnelle — on sait ce qu'on a fait ET ce qui reste à faire

Speaker notes (Yannick) :
  "Soyons honnêtes sur les limites. Le dataset est synthétique — les résultats
  doivent être validés sur de vraies données métier. Le MLP sous-performe,
  ce qui est cohérent avec la littérature de 2022 qui montre que les arbres
  dominent sur les données tabulaires à faible volume. Et on n'a pas encore
  de monitoring de drift — indispensable en production pour détecter quand
  le comportement client évolue."

────────────────────────────────────────────────────────────────
SLIDE 13 — CONCLUSION + OUVERTURE
Présentateur : les deux ensemble
────────────────────────────────────────────────────────────────

Titre : "De la donnée à la décision — en 6 semaines"

Contenu : 5 lignes maximum, chacune = un livrable fort

  ✅ Pipeline ML reproductible — zéro data leakage
  ✅ LightGBM retenu — Recall 69.6% sur 10% de positifs
  ✅ SHAP : csat_score · tenure · payment_failures = leviers d'action
  ✅ Dashboard Streamlit + API FastAPI déployables
  ✅ 3 recommandations CRM directement actionnables

Grande phrase de conclusion (centrée, grande taille, couleur accent) :
  "Anticiper le churn, c'est transformer
   une perte inévitable en opportunité de fidélisation."

Visuel : icône de bouclier lumineux ou graphe ascendant — symbole de succès

Ton : mémorable, positif, donne envie de poser des questions

Speaker notes (Darrel + Yannick) :
  "En conclusion : on a construit un système IA complet, de bout en bout,
  en adoptant les bonnes pratiques industrielles. Le modèle LightGBM détecte
  70% des churners. SHAP nous dit pourquoi. Le dashboard permet à n'importe
  quel responsable CRM d'agir sans compétence technique. Et l'API ouvre la
  porte à une intégration dans un vrai système de production. Merci pour votre
  attention — on est prêts pour vos questions."

────────────────────────────────────────────────────────────────
SLIDE 14 — QUESTIONS / REMERCIEMENTS
Présentateur : les deux ensemble
────────────────────────────────────────────────────────────────

Titre : "Merci — Place aux questions"

Contenu minimaliste :
  • Grands noms centrés : "Darrel NGADJUI — Yannick ONGOLO"
  • Sous-titre : "Groupe 13 · EFREI Paris · M1 Data Engineering & AI"
  • Icône : point d'interrogation stylisé ou bulle de dialogue

  Bloc technique en bas (petite police) :
    GitHub / Stack : Python · sklearn · LightGBM · SHAP · Streamlit · FastAPI
    "Code disponible sur demande"

Fond : même ambiance que la slide de couverture (effet de symétrie)

Ton : ouvert, accueillant, confiant

Speaker notes :
  "On reste disponibles pour toute question — technique, métier, ou sur nos
  choix de design. N'hésitez pas."

═══════════════════════════════════════════════════════════════════
RÉPARTITION DARREL / YANNICK
═══════════════════════════════════════════════════════════════════

  Slide 1  — Ensemble (ouverture)
  Slide 2  — Yannick (problème business)
  Slide 3  — Darrel (architecture)
  Slide 4  — Yannick (dataset)
  Slide 5  — Darrel (EDA insights)
  Slide 6  — Yannick (méthodologie)
  Slide 7  — Darrel (comparaison modèles)
  Slide 8  — Yannick (modèle retenu)
  Slide 9  — Darrel (SHAP)
  Slide 10 — Yannick (dashboard démo)
  Slide 11 — Darrel (recommandations)
  Slide 12 — Yannick (limites/perspectives)
  Slide 13 — Ensemble (conclusion)
  Slide 14 — Ensemble (questions)

═══════════════════════════════════════════════════════════════════
INSTRUCTIONS FINALES POUR CLAUDE DESIGN
═══════════════════════════════════════════════════════════════════

1. Créer TOUTES les 14 slides sans exception.

2. Chaque slide doit inclure :
   - Titre exact tel qu'indiqué
   - Contenu visuel (pas de listes à puces génériques — utiliser des
     cards, icônes, graphiques, schémas)
   - Speaker notes (3-4 phrases, indiquant le présentateur)
   - Indicateur "Présentateur : Darrel / Yannick / Ensemble"

3. Cohérence visuelle absolue :
   - Même palette de couleurs (dark navy + turquoise #38BDF8 + indigo
     #818CF8 + orange alerte #F59E0B + rouge danger #EF4444)
   - Même typographie (Poppins Bold titres, Inter corps)
   - Même header/footer (numéro de slide + "Groupe 13 — EFREI 2025-2026")
   - Même style de cards pour les blocs de données chiffrées

4. Sur les slides avec graphiques (7, 9) :
   - Créer de véritables data visualizations avec les chiffres fournis
   - Style Plotly/D3 épuré — pas de graphiques Excel ou LibreOffice

5. Les slides 5, 7, 9 sont les slides "données" les plus importantes —
   y consacrer le plus de soin visuel.

6. Ne PAS ajouter de slide supplémentaire non demandée.

7. Ne PAS modifier les chiffres fournis — ils sont issus du vrai code.
```
