#!/usr/bin/env python3
"""
Génère notebooks/01_eda.ipynb avec nbformat.
Lancer depuis la racine du projet : python _generate_notebook.py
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

    # ── Titre ────────────────────────────────────────────────────────────────
    M(
        "# EDA — Analyse Exploratoire des Données\n"
        "## Projet Churn Retention — EFREI M1 Data Engineering\n"
        "**Certification RNCP40875 — Bloc 2 — Projet 2**\n\n"
        "**Objectif** : Comprendre la structure du dataset client SaaS "
        "(10 000 lignes × 32 colonnes), identifier les variables discriminantes "
        "pour le churn et formuler les hypothèses métier qui guideront la modélisation.\n\n"
        "**Variable cible** : `churn` (binaire — 1 = client parti, 0 = client actif)\n\n"
        "---"
    ),

    # ── Magic commands ────────────────────────────────────────────────────────
    C(
        "%load_ext autoreload\n"
        "%autoreload 2\n"
        "%matplotlib inline\n\n"
        "import warnings\n"
        "warnings.filterwarnings('ignore')\n"
        "print('Magic commands : autoreload=2, matplotlib inline')"
    ),

    # ── sys.path ──────────────────────────────────────────────────────────────
    C(
        "import sys\n"
        "from pathlib import Path\n\n"
        "project_root = Path('..').resolve()\n"
        "if str(project_root) not in sys.path:\n"
        "    sys.path.insert(0, str(project_root))\n\n"
        "print(f'Racine projet : {project_root}')"
    ),

    # ── Imports + constantes ──────────────────────────────────────────────────
    C(
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from IPython.display import display\n\n"
        "np.random.seed(42)\n"
        "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)\n"
        "plt.rcParams['figure.dpi'] = 110\n"
        "plt.rcParams['savefig.bbox'] = 'tight'\n\n"
        "FIGURES = project_root / 'reports' / 'figures'\n"
        "FIGURES.mkdir(parents=True, exist_ok=True)\n"
        "print(f'Imports OK — figures dans : {FIGURES}')"
    ),

    # ── 1. Chargement ─────────────────────────────────────────────────────────
    M("---\n## 1. Chargement du dataset"),

    C(
        "from src.data.load import load_raw\n\n"
        "df = load_raw()\n"
        "print(f'Shape   : {df.shape[0]:,} lignes x {df.shape[1]} colonnes')\n"
        "print(f'Memoire : {df.memory_usage(deep=True).sum() / 1024**2:.2f} Mo')\n"
        "df.head(3)"
    ),

    # ── 2. Aperçu général ─────────────────────────────────────────────────────
    M("---\n## 2. Aperçu général"),

    C(
        "info = pd.DataFrame({\n"
        "    'dtype'   : df.dtypes,\n"
        "    'non_null': df.notnull().sum(),\n"
        "    'null'    : df.isnull().sum(),\n"
        "    'null_%'  : (df.isnull().sum() / len(df) * 100).round(2),\n"
        "    'n_unique': df.nunique(),\n"
        "})\n"
        "print('=== Inventaire des colonnes ===')\n"
        "display(info)"
    ),

    C(
        "print('=== Statistiques descriptives ===')\n"
        "display(df.describe().T.round(3))"
    ),

    C(
        "print(f'Doublons exacts       : {df.duplicated().sum()}')\n"
        "print(f'customer_id uniques   : {df[\"customer_id\"].nunique():,} / {len(df):,}')\n"
        "print('-> customer_id = identifiant pur (CUST_XXXXX) — exclu du modele')"
    ),

    # ── 3. Valeurs manquantes ─────────────────────────────────────────────────
    M("---\n## 3. Valeurs manquantes"),

    C(
        "missing = df.isnull().sum()\n"
        "missing = missing[missing > 0].sort_values(ascending=False)\n\n"
        "if len(missing) == 0:\n"
        "    print('Aucune valeur manquante.')\n"
        "else:\n"
        "    display(\n"
        "        missing.to_frame('nb_null')\n"
        "               .assign(pct_null=(missing / len(df) * 100).round(2))\n"
        "    )\n"
        "    fig, ax = plt.subplots(figsize=(7, 3))\n"
        "    (missing / len(df) * 100).plot.bar(ax=ax, color='#e74c3c', alpha=0.8)\n"
        "    ax.axhline(5, linestyle='--', color='orange', linewidth=1.5, label='Seuil 5%')\n"
        "    ax.set_title('Taux de valeurs manquantes par colonne', fontsize=12)\n"
        "    ax.set_ylabel('% valeurs manquantes')\n"
        "    ax.legend()\n"
        "    plt.tight_layout()\n"
        "    plt.savefig(FIGURES / '06_missing_values.png')\n"
        "    plt.show()\n"
        "    print('STRATEGIE : complaint_type NA -> no_complaint (MNAR)')\n"
        "    print('SimpleImputer(strategy=constant, fill_value=no_complaint)')"
    ),

    # ── 4. Variable cible ─────────────────────────────────────────────────────
    M("---\n## 4. Variable cible — Déséquilibre des classes"),

    C(
        "churn_counts = df['churn'].value_counts().sort_index()\n"
        "churn_pct    = churn_counts / len(df) * 100\n\n"
        "display(pd.DataFrame({'count': churn_counts, '%': churn_pct.round(2)}))\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\n"
        "colors = ['#2ecc71', '#e74c3c']\n\n"
        "axes[0].bar(['Non-churn (0)', 'Churn (1)'], churn_counts,\n"
        "            color=colors, edgecolor='white', linewidth=1.5)\n"
        "for i, (cnt, pct) in enumerate(zip(churn_counts, churn_pct)):\n"
        "    axes[0].text(i, cnt + 80, f'{cnt:,}\\n({pct:.1f}%)',\n"
        "                 ha='center', fontsize=11, fontweight='bold')\n"
        "axes[0].set_ylabel('Nombre de clients')\n"
        "axes[0].set_title('Decompte par classe')\n\n"
        "axes[1].pie(churn_counts, labels=['Non-churn', 'Churn'], colors=colors,\n"
        "            autopct='%1.1f%%', startangle=90,\n"
        "            wedgeprops={'edgecolor': 'white', 'linewidth': 2})\n"
        "axes[1].set_title('Part des churners')\n\n"
        "plt.suptitle('Desequilibre des classes — churn', fontsize=14,\n"
        "             fontweight='bold', y=1.02)\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES / '01_churn_distribution.png')\n"
        "plt.show()\n\n"
        "print(f'Churn rate = {churn_pct[1]:.2f}% -> desequilibre fort')\n"
        "print('Metriques prioritaires : Recall, F1, PR-AUC')\n"
        "print('class_weight=balanced sur tous les modeles sklearn')"
    ),

    # ── 5. Distributions numériques ──────────────────────────────────────────
    M("---\n## 5. Distributions des variables numériques"),

    C(
        "EXCLUDE  = ['customer_id', 'churn']\n"
        "num_cols = [c for c in df.columns\n"
        "            if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]\n"
        "cat_cols = [c for c in df.columns\n"
        "            if c not in EXCLUDE and not pd.api.types.is_numeric_dtype(df[c])]\n\n"
        "print(f'Numeriques   ({len(num_cols)}) : {num_cols}')\n"
        "print(f'Categorielle ({len(cat_cols)}) : {cat_cols}')"
    ),

    C(
        "n_col = 4\n"
        "n_row = (len(num_cols) + n_col - 1) // n_col\n\n"
        "fig, axes = plt.subplots(n_row, n_col, figsize=(18, n_row * 3.2))\n"
        "axes = axes.flatten()\n\n"
        "for i, col in enumerate(num_cols):\n"
        "    for val, color, label in [(0, '#2ecc71', 'Non-churn'), (1, '#e74c3c', 'Churn')]:\n"
        "        subset = df[df['churn'] == val][col].dropna()\n"
        "        axes[i].hist(subset, bins=30, alpha=0.45, color=color,\n"
        "                     label=label, density=True)\n"
        "        try:\n"
        "            subset.plot.kde(ax=axes[i], color=color, linewidth=1.8)\n"
        "        except Exception:\n"
        "            pass\n"
        "    axes[i].set_title(col, fontsize=10)\n"
        "    axes[i].legend(fontsize=7)\n\n"
        "for j in range(i + 1, len(axes)):\n"
        "    axes[j].set_visible(False)\n\n"
        "plt.suptitle('Distributions numeriques — churn vs non-churn',\n"
        "             fontsize=13, fontweight='bold', y=1.01)\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES / '02_numerical_distributions.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 02_numerical_distributions.png')"
    ),

    # ── 6. Variables catégorielles ────────────────────────────────────────────
    M("---\n## 6. Variables catégorielles — Taux de churn par modalité"),

    C(
        "mean_churn = df['churn'].mean() * 100\n"
        "n_col      = 2\n"
        "n_row      = (len(cat_cols) + n_col - 1) // n_col\n\n"
        "fig, axes = plt.subplots(n_row, n_col, figsize=(16, n_row * 4))\n"
        "axes = axes.flatten()\n\n"
        "for i, col in enumerate(cat_cols):\n"
        "    tmp = df.copy()\n"
        "    tmp[col] = tmp[col].fillna('(no_complaint)')\n"
        "    rate = (\n"
        "        tmp.groupby(col)['churn']\n"
        "           .agg(['mean', 'count'])\n"
        "           .rename(columns={'mean': 'churn_rate', 'count': 'n'})\n"
        "           .sort_values('churn_rate', ascending=False)\n"
        "    )\n"
        "    axes[i].bar(rate.index.astype(str), rate['churn_rate'] * 100,\n"
        "                color='#e74c3c', alpha=0.75, edgecolor='white')\n"
        "    axes[i].axhline(mean_churn, color='navy', linestyle='--',\n"
        "                    linewidth=1.5, label=f'Moy. ({mean_churn:.1f}%)')\n"
        "    axes[i].set_title(f'Churn — {col}', fontsize=10)\n"
        "    axes[i].set_ylabel('Taux de churn (%)')\n"
        "    axes[i].tick_params(axis='x', rotation=35)\n"
        "    axes[i].legend(fontsize=8)\n\n"
        "for j in range(i + 1, len(axes)):\n"
        "    axes[j].set_visible(False)\n\n"
        "plt.suptitle('Taux de churn par variable categorielle',\n"
        "             fontsize=14, fontweight='bold', y=1.01)\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES / '03_categorical_churn_rates.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 03_categorical_churn_rates.png')"
    ),

    # ── 7. Matrice de corrélation ─────────────────────────────────────────────
    M("---\n## 7. Matrice de corrélation"),

    C(
        "corr_cols   = num_cols + ['churn']\n"
        "corr_matrix = df[corr_cols].corr()\n"
        "mask        = np.triu(np.ones_like(corr_matrix, dtype=bool))\n\n"
        "fig, ax = plt.subplots(figsize=(14, 11))\n"
        "sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',\n"
        "            annot_kws={'size': 7}, cmap='RdBu_r', center=0,\n"
        "            vmin=-1, vmax=1, linewidths=0.5, ax=ax)\n"
        "ax.set_title('Matrice de correlation de Pearson (numeriques + cible)',\n"
        "             fontsize=14, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES / '04_correlation_matrix.png')\n"
        "plt.show()\n\n"
        "churn_corr = corr_matrix['churn'].drop('churn').abs().sort_values(ascending=False)\n"
        "print('Top 10 correlations |r| avec churn :')\n"
        "display(churn_corr.head(10).to_frame('|r|'))"
    ),

    # ── 8. Boxplots ───────────────────────────────────────────────────────────
    M("---\n## 8. Boxplots — Variables clés vs Churn"),

    C(
        "top_num = churn_corr.head(12).index.tolist()\n"
        "n_col   = 3\n"
        "n_row   = (len(top_num) + n_col - 1) // n_col\n\n"
        "df_box  = df[top_num + ['churn']].copy()\n"
        "df_box['churn_label'] = df_box['churn'].map({0: 'Non-churn', 1: 'Churn'})\n"
        "palette = {'Non-churn': '#2ecc71', 'Churn': '#e74c3c'}\n\n"
        "fig, axes = plt.subplots(n_row, n_col, figsize=(16, n_row * 3.5))\n"
        "axes = axes.flatten()\n\n"
        "for i, col in enumerate(top_num):\n"
        "    sns.boxplot(data=df_box, x='churn_label', y=col, hue='churn_label',\n"
        "                palette=palette, ax=axes[i], legend=False,\n"
        "                flierprops={'marker': 'o', 'markersize': 3, 'alpha': 0.3})\n"
        "    axes[i].set_title(col, fontsize=11)\n"
        "    axes[i].set_xlabel('')\n\n"
        "for j in range(i + 1, len(axes)):\n"
        "    axes[j].set_visible(False)\n\n"
        "plt.suptitle('Boxplots — Top variables vs Churn',\n"
        "             fontsize=14, fontweight='bold', y=1.01)\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES / '05_boxplots_churn.png')\n"
        "plt.show()\n"
        "print('Sauvegarde : 05_boxplots_churn.png')"
    ),

    # ── 9. Revenu à risque ────────────────────────────────────────────────────
    M("---\n## 9. Revenu à risque"),

    C(
        "total_rev   = df['total_revenue'].sum()\n"
        "at_risk_rev = df[df['churn'] == 1]['total_revenue'].sum()\n"
        "pct_risk    = at_risk_rev / total_rev * 100\n\n"
        "print(f'Revenu total              : ${total_rev:>12,.0f}')\n"
        "print(f'Revenu a risque (churn=1) : ${at_risk_rev:>12,.0f}  ({pct_risk:.1f}%)')\n"
        "print(f'Revenu securise           : ${total_rev - at_risk_rev:>12,.0f}  ({100-pct_risk:.1f}%)')\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(13, 4))\n\n"
        "for val, color, label in [(0, '#2ecc71', 'Non-churn'), (1, '#e74c3c', 'Churn')]:\n"
        "    d = df[df['churn'] == val]['total_revenue']\n"
        "    axes[0].hist(d, bins=40, alpha=0.55, color=color,\n"
        "                 label=f'{label} (n={len(d):,})', density=True)\n"
        "axes[0].set_xlabel('Revenu total ($)')\n"
        "axes[0].set_ylabel('Densite')\n"
        "axes[0].set_title('Distribution du revenu — Churn vs Non-churn')\n"
        "axes[0].legend()\n\n"
        "axes[1].pie(\n"
        "    [total_rev - at_risk_rev, at_risk_rev],\n"
        "    labels=['Securise', 'A risque'],\n"
        "    colors=['#2ecc71', '#e74c3c'],\n"
        "    autopct='%1.1f%%', startangle=90,\n"
        "    wedgeprops={'edgecolor': 'white', 'linewidth': 2}\n"
        ")\n"
        "axes[1].set_title('Revenu a risque')\n\n"
        "plt.suptitle('Analyse du revenu a risque', fontsize=13, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(FIGURES / '09_revenue_at_risk.png')\n"
        "plt.show()"
    ),

    # ── 10. Synthèse insights ─────────────────────────────────────────────────
    M(
        "---\n"
        "## 10. Synthèse des insights métier\n\n"
        "### Déséquilibre des classes\n"
        "- **Taux de churn = 10.21%** — fort déséquilibre (1 021 / 10 000)\n"
        "- Accuracy trompeuse (modèle naïf = 89.8%) → métriques : **Recall, F1, PR-AUC**\n"
        "- Gestion : `class_weight='balanced'` + seuil de décision ajusté (0.3–0.4)\n\n"
        "### Variables les plus discriminantes (|r| avec churn)\n"
        "| Variable | |r| | Sens |\n"
        "|---|---|---|\n"
        "| `csat_score` | 0.158 | CSAT bas → churn (–14.4% en moyenne) |\n"
        "| `tenure_months` | 0.117 | Nouveaux clients plus volatils (–21.4%) |\n"
        "| `payment_failures` | 0.112 | +55.8% d'échecs de paiement chez churners |\n"
        "| `monthly_logins` | 0.098 | –16% de connexions chez churners |\n\n"
        "### Corrélations faibles → modèles non-linéaires justifiés\n"
        "Max |r| = 0.158. Le churn est **multifactoriel non-linéaire** → Random Forest,\n"
        "XGBoost et MLP sont justifiés par cette structure.\n\n"
        "### Revenu à risque\n"
        "**$862 640 / $10 570 180** = 8.2% du revenu total.\n"
        "+10 pts de Recall ≈ $86 000 de revenu récupéré.\n\n"
        "### Décisions validées pour le preprocessing\n"
        "1. `complaint_type` NA → `no_complaint` (MNAR — valeur informative)\n"
        "2. `customer_id` → exclu (identifiant pur, leakage certain)\n"
        "3. `city` → incluse a priori (7 modalités, tranchée par SHAP en itération 2)\n"
        "4. `csat_score`, `monthly_fee` → numériques (ordre naturel préservé)\n"
        "5. Split stratifié 80/20 + `class_weight='balanced'` + seuil 0.3–0.4\n\n"
        "---\n"
        "*EDA terminée — prochaine étape : Pipeline preprocessing + Modélisation*"
    ),

    # ── Récapitulatif final ───────────────────────────────────────────────────
    C(
        "print('=' * 55)\n"
        "print('RECAPITULATIF EDA')\n"
        "print('=' * 55)\n"
        "print(f'Lignes          : {len(df):,}')\n"
        "print(f'Colonnes        : {df.shape[1]}')\n"
        "print(f'Valeurs manq.   : {df.isnull().sum().sum()} (complaint_type)')\n"
        "print(f'Doublons        : {df.duplicated().sum()}')\n"
        "print(f'Taux de churn   : {df[\"churn\"].mean()*100:.2f}%')\n"
        "print(f'Revenu a risque : ${df[df[\"churn\"]==1][\"total_revenue\"].sum():,.0f}')\n"
        "print(f'Num. features   : {len(num_cols)}')\n"
        "print(f'Cat. features   : {len(cat_cols)}')\n"
        "print(f'Figures         : {FIGURES}')\n"
        "print('=' * 55)"
    ),
]

output = Path("notebooks") / "01_eda.ipynb"
nbf.write(nb, str(output))
print(f"Notebook genere : {output}")
