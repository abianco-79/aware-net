"""
Aware-Net — Supervised Anomaly Detection
=========================================
Classificatore supervisionato: XGBoost + Random Forest
Compatibile con UNSW-NB15 e CIC-IDS-2017
Autore   : [Nome Cognome]
Tesi     : Master di II Livello in Data Science — Università di Roma Tor Vergata
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
from xgboost import XGBClassifier

# ── Configurazione via argomento ──────────────────────────────────────
# Uso: python3 train_classifier.py unsw
#      python3 train_classifier.py unsw_no_generic
#      python3 train_classifier.py cic

DATASET = sys.argv[1] if len(sys.argv) > 1 else 'unsw'

CONFIGS = {
    'unsw': {
        'data_path'    : os.path.expanduser('~/aware_net/data/raw/unsw_nb15/'),
        'output_dir'   : os.path.expanduser('~/aware_net/experiments_A/results/'),
        'model_dir'    : os.path.expanduser('~/aware_net/experiments_A/ml/'),
        'format'       : 'unsw',
        'exclude_cat'  : [],
        'label'        : 'unsw',
    },
    'unsw_no_generic': {
        'data_path'    : os.path.expanduser('~/aware_net/data/raw/unsw_nb15/'),
        'output_dir'   : os.path.expanduser('~/aware_net/experiments_B/results/'),
        'model_dir'    : os.path.expanduser('~/aware_net/experiments_B/ml/'),
        'format'       : 'unsw',
        'exclude_cat'  : ['generic'],
        'label'        : 'unsw_no_generic',
    },
    'cic': {
        'data_path'    : os.path.expanduser('~/aware_net/data/raw/cic_ids2017/combine.csv'),
        'output_dir'   : os.path.expanduser('~/aware_net/experiments_C/results/'),
        'model_dir'    : os.path.expanduser('~/aware_net/experiments_C/ml/'),
        'format'       : 'cic',
        'exclude_cat'  : [],
        'label'        : 'cic',
    },
}

if DATASET not in CONFIGS:
    print(f"Uso: python3 train_classifier.py [unsw|unsw_no_generic|cic]")
    sys.exit(1)

cfg = CONFIGS[DATASET]
os.makedirs(cfg['output_dir'], exist_ok=True)
os.makedirs(cfg['model_dir'],  exist_ok=True)

SEED = 42
np.random.seed(SEED)

print("=" * 60)
print(f"Aware-Net — Supervised Classifier ({DATASET})")
print("=" * 60)

# ── 1. Caricamento dati ───────────────────────────────────────────────
print(f"\n[1/5] Caricamento dati ({DATASET})...")

if cfg['format'] == 'unsw':
    dfs = []
    for i in range(1, 5):
        path = f"{cfg['data_path']}UNSW-NB15_{i}.csv"
        if os.path.exists(path):
            dfs.append(pd.read_csv(path, header=None, low_memory=False))
            print(f"  File {i}: {len(dfs[-1]):,} righe")
    df = pd.concat(dfs, ignore_index=True)
    n_cols        = df.shape[1]
    feature_names = [f"f{i}" for i in range(n_cols - 2)] + ['label', 'attack_cat']
    df.columns    = feature_names
    if df.iloc[:, -2].nunique() <= 2:
        LABEL_COL  = feature_names[-2]
        ATTACK_COL = feature_names[-1]
    else:
        LABEL_COL  = feature_names[-1]
        ATTACK_COL = feature_names[-2]
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors='coerce').fillna(0).astype(int)
    df['attack_cat_clean'] = df[ATTACK_COL].astype(str).str.strip().str.lower()
    df['attack_cat_clean'] = df['attack_cat_clean'].replace({'backdoors': 'backdoor'})
    FEATURE_COLS = [c for c in df.columns if c not in [LABEL_COL, ATTACK_COL,
                                                         'attack_cat_clean']]

elif cfg['format'] == 'cic':
    df = pd.read_csv(cfg['data_path'], low_memory=False)
    df.columns = df.columns.str.strip()
    LABEL_COL  = 'Label'
    df['label_bin'] = (df[LABEL_COL].astype(str).str.strip() != 'BENIGN').astype(int)
    df['attack_cat_clean'] = df[LABEL_COL].astype(str).str.strip().str.lower()
    FEATURE_COLS = [c for c in df.columns if c not in [LABEL_COL,
                                                        'label_bin',
                                                        'attack_cat_clean']]
    LABEL_COL = 'label_bin'

# Escludi categorie se richiesto (es. generic)
if cfg['exclude_cat']:
    mask_excl = ~df['attack_cat_clean'].isin(cfg['exclude_cat'])
    df = df[mask_excl].reset_index(drop=True)
    print(f"  Escluse categorie: {cfg['exclude_cat']}")

y   = df[LABEL_COL].astype(int).values
cat = df['attack_cat_clean'].values

print(f"  Totale: {len(df):,} | Normali: {(y==0).sum():,} | Anomalie: {(y==1).sum():,}")

# ── 2. Preprocessing ──────────────────────────────────────────────────
print("\n[2/5] Preprocessing...")
for col in FEATURE_COLS:
    if df[col].dtype == object:
        df[col] = pd.Categorical(df[col]).codes

X = df[FEATURE_COLS].apply(pd.to_numeric, errors='coerce')
X = X.replace([np.inf, -np.inf], np.nan).fillna(0).values

# Split stratificato
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test, cat_train, cat_test = train_test_split(
    X, y, cat, test_size=0.25, random_state=SEED, stratify=y
)

scaler  = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
joblib.dump(scaler, f"{cfg['model_dir']}scaler_clf_{cfg['label']}.pkl")

print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"  Anomalie train: {y_train.sum():,} ({y_train.mean()*100:.1f}%)")

# ── 3. Random Forest (baseline) ────────────────────────────────────────
print("\n[3/5] Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=100, max_depth=20,
    random_state=SEED, n_jobs=-1, class_weight='balanced'
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
p_rf = precision_score(y_test, y_pred_rf)
r_rf = recall_score(y_test, y_pred_rf)
f_rf = f1_score(y_test, y_pred_rf)
print(f"  Precision: {p_rf:.3f} | Recall: {r_rf:.3f} | F1: {f_rf:.3f}")
joblib.dump(rf, f"{cfg['model_dir']}rf_{cfg['label']}.pkl")

# ── 4. XGBoost ────────────────────────────────────────────────────────
print("\n[4/5] Training XGBoost...")
scale_pos = int((y_train == 0).sum() / max((y_train == 1).sum(), 1))
xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_pos,
    random_state=SEED,
    n_jobs=-1,
    eval_metric='logloss',
    verbosity=0
)
xgb.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)
y_pred_xgb = xgb.predict(X_test)
p_xgb = precision_score(y_test, y_pred_xgb)
r_xgb = recall_score(y_test, y_pred_xgb)
f_xgb = f1_score(y_test, y_pred_xgb)
auc   = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
print(f"  Precision: {p_xgb:.3f} | Recall: {r_xgb:.3f} | F1: {f_xgb:.3f} | AUC: {auc:.3f}")
joblib.dump(xgb, f"{cfg['model_dir']}xgb_{cfg['label']}.pkl")

# Per categoria
print("\n  Detection rate per categoria (XGBoost):")
cat_test_str = np.array([str(c) for c in cat_test])
for cat_name in sorted(np.unique(cat_test_str[y_test == 1])):
    mask = (cat_test_str == cat_name) & (y_test == 1)
    if mask.sum() == 0:
        continue
    dr = y_pred_xgb[mask].mean()
    print(f"    {cat_name:<30} | {dr:.3f} | N={mask.sum():,}")

# Feature importance top 10
feat_imp = pd.Series(xgb.feature_importances_,
                     index=FEATURE_COLS).sort_values(ascending=False)
print(f"\n  Top 10 feature importanti (XGBoost):")
for feat, imp in feat_imp.head(10).items():
    print(f"    {feat:<15} : {imp:.4f}")

# ── 5. Confronto finale + Grafici ─────────────────────────────────────
print("\n[5/5] Confronto finale e grafici...")
print("\n" + "=" * 58)
print(f"  CONFRONTO FINALE — {DATASET.upper()}")
print("=" * 58)
print(f"  {'Modello':<25} {'Precision':>9} {'Recall':>9} {'F1':>9}")
print("  " + "-" * 54)
print(f"  {'Random Forest':<25} {p_rf:>9.3f} {r_rf:>9.3f} {f_rf:>9.3f}")
print(f"  {'XGBoost':<25} {p_xgb:>9.3f} {r_xgb:>9.3f} {f_xgb:>9.3f}")
print("=" * 58)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Feature importance
feat_imp.head(15).plot(kind='barh', ax=axes[0], color='steelblue')
axes[0].set_title(f'Top 15 Feature Importanti — XGBoost ({DATASET})')
axes[0].set_xlabel('Importance')
axes[0].invert_yaxis()
axes[0].grid(axis='x', alpha=0.3)

# Confronto modelli
modelli = ['Random\nForest', 'XGBoost']
p_vals  = [p_rf, p_xgb]
r_vals  = [r_rf, r_xgb]
f_vals  = [f_rf, f_xgb]
x   = np.arange(2)
wid = 0.25
axes[1].bar(x - wid, p_vals, wid, label='Precision', color='steelblue')
axes[1].bar(x,       r_vals, wid, label='Recall',    color='tomato')
axes[1].bar(x + wid, f_vals, wid, label='F1-Score',  color='seagreen')
axes[1].set_xticks(x); axes[1].set_xticklabels(modelli)
axes[1].set_ylim(0.5, 1.05)
axes[1].set_ylabel('Score')
axes[1].set_title(f'Confronto Supervisionato — {DATASET}')
axes[1].legend(); axes[1].grid(axis='y', alpha=0.3)
for i, (p, r, f) in enumerate(zip(p_vals, r_vals, f_vals)):
    axes[1].text(i - wid, p + 0.005, f'{p:.3f}', ha='center', fontsize=8)
    axes[1].text(i,       r + 0.005, f'{r:.3f}', ha='center', fontsize=8)
    axes[1].text(i + wid, f + 0.005, f'{f:.3f}', ha='center', fontsize=8)

plt.tight_layout()
out_path = f"{cfg['output_dir']}classifier_{cfg['label']}_risultati.png"
plt.savefig(out_path, dpi=150)
print(f"\n  Salvato: {out_path}")
print("\nDone.")
