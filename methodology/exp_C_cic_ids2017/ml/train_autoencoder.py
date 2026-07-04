"""
Aware-Net — Anomaly Detection Pipeline
=======================================
Dataset  : CIC-IDS-2017 (Sharafaldin et al., 2018)
Modelli  : Autoencoder + Isolation Forest + Ensemble Ibrido
Autore   : [Nome Cognome]
Tesi     : Master di II Livello in Data Science — Università di Roma Tor Vergata
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score
)

# ── Configurazione ────────────────────────────────────────────────────
DATA_PATH   = os.path.expanduser('~/aware_net/data/raw/cic_ids2017/combine.csv')
OUTPUT_DIR  = os.path.expanduser('~/aware_net/experiments_C/results/')
MODEL_PATH  = os.path.expanduser('~/aware_net/experiments_C/ml/autoencoder_cic.pt')
SCALER_PATH = os.path.expanduser('~/aware_net/experiments_C/ml/scaler_cic.pkl')

SEED        = 42
BOTTLENECK  = 8
BATCH_SIZE  = 512
MAX_EPOCHS  = 100
PATIENCE    = 10
MIN_DELTA   = 1e-6
LR          = 1e-3
LR_STEP     = 20
LR_GAMMA    = 0.5
TAU_HIGH    = 99
TAU_LOW     = 85

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device('cpu')

print("=" * 60)
print("Aware-Net — Anomaly Detection Pipeline (CIC-IDS-2017)")
print("=" * 60)

# ── 1. Caricamento dati ───────────────────────────────────────────────
print("\n[1/6] Caricamento CIC-IDS-2017...")
df = pd.read_csv(DATA_PATH, low_memory=False)

# Pulizia nomi colonne (spazi extra)
df.columns = df.columns.str.strip()

# Colonna label
LABEL_COL   = 'Label'
FEATURE_COLS = [c for c in df.columns if c != LABEL_COL]

# Label binaria: BENIGN=0, tutto il resto=1
df['label_bin'] = (df[LABEL_COL].str.strip() != 'BENIGN').astype(int)
cat = df[LABEL_COL].astype(str).str.strip().str.lower().values
y   = df['label_bin'].values

n_tot  = len(df)
n_anom = int(y.sum())
print(f"  Totale: {n_tot:,} righe | Anomalie: {n_anom:,} ({n_anom/n_tot*100:.1f}%)")
print(f"  Categorie: {df[LABEL_COL].str.strip().unique()}")

# ── 2. Preprocessing ──────────────────────────────────────────────────
print("\n[2/6] Preprocessing...")

# Converti tutto a numerico, rimuovi infiniti e NaN
X = df[FEATURE_COLS].apply(pd.to_numeric, errors='coerce')
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0).values

# Split: training e validation solo su BENIGN
idx_norm = np.where(y == 0)[0]
idx_anom = np.where(y == 1)[0]
np.random.shuffle(idx_norm)

n_train = int(len(idx_norm) * 0.75)
n_val   = int(len(idx_norm) * 0.10)
idx_train     = idx_norm[:n_train]
idx_val       = idx_norm[n_train:n_train + n_val]
idx_test_norm = idx_norm[n_train + n_val:]

scaler      = MinMaxScaler()
X_train     = scaler.fit_transform(X[idx_train])
X_val       = scaler.transform(X[idx_val])
X_test_norm = scaler.transform(X[idx_test_norm])
X_anom      = scaler.transform(X[idx_anom])
y_anom      = np.array([str(c) for c in cat[idx_anom]])
joblib.dump(scaler, SCALER_PATH)

X_test = np.vstack([X_test_norm, X_anom]).astype(np.float32)
y_test = np.array([0] * len(X_test_norm) + [1] * len(X_anom))
print(f"  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

# ── 3. Modello Autoencoder ────────────────────────────────────────────
class Autoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Linear(32, 16),        nn.ReLU(), nn.BatchNorm1d(16),
            nn.Linear(16, bottleneck),nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 16),nn.ReLU(), nn.BatchNorm1d(16),
            nn.Linear(16, 32),        nn.ReLU(), nn.BatchNorm1d(32),
            nn.Linear(32, input_dim), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x):
        with torch.no_grad():
            x_t = torch.FloatTensor(x) if not isinstance(x, torch.Tensor) else x
            return torch.mean((x_t - self.forward(x_t)) ** 2, dim=1).numpy()

# ── 4. Training con early stopping ───────────────────────────────────
print(f"\n[3/6] Training Autoencoder (max {MAX_EPOCHS} epoche, patience={PATIENCE})...")

d         = X_train.shape[1]
model     = Autoencoder(input_dim=d, bottleneck=BOTTLENECK)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP, gamma=LR_GAMMA)
criterion = nn.MSELoss()

X_train_t = torch.FloatTensor(X_train)
X_val_t   = torch.FloatTensor(X_val.astype(np.float32))
loader    = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X_train_t, X_train_t),
    batch_size=BATCH_SIZE, shuffle=True
)

train_losses, val_losses = [], []
best_val, wait = float('inf'), 0

for epoch in range(MAX_EPOCHS):
    model.train()
    ep_loss = 0.0
    for xb, _ in loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), xb)
        loss.backward()
        optimizer.step()
        ep_loss += loss.item()
    ep_loss /= len(loader)
    train_losses.append(ep_loss)

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val_t), X_val_t).item()
    val_losses.append(val_loss)
    scheduler.step()

    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | Train: {ep_loss:.6f} | Val: {val_loss:.6f}")

    if val_loss < best_val - MIN_DELTA:
        best_val = val_loss
        wait = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"  Early stopping a epoch {epoch} (best val: {best_val:.6f})")
            break

model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
print(f"  Modello salvato: {MODEL_PATH}")

# ── 5. Calibrazione soglie ────────────────────────────────────────────
print("\n[4/6] Calibrazione soglie...")
scores_val = model.reconstruction_error(X_val.astype(np.float32))
tau_p95    = float(np.percentile(scores_val, 95))
tau_high   = float(np.percentile(scores_val, TAU_HIGH))
tau_low    = float(np.percentile(scores_val, TAU_LOW))
print(f"  p95: {tau_p95:.6f} | p{TAU_HIGH}: {tau_high:.6f} | p{TAU_LOW}: {tau_low:.6f}")

# ── 6. Valutazione modelli ────────────────────────────────────────────
print("\n[5/6] Valutazione modelli...")

# Autoencoder
scores_test = model.reconstruction_error(X_test.astype(np.float32))
y_pred_ae   = (scores_test > tau_p95).astype(int)
p_ae = precision_score(y_test, y_pred_ae)
r_ae = recall_score(y_test, y_pred_ae)
f_ae = f1_score(y_test, y_pred_ae)
auc  = roc_auc_score(y_test, scores_test)
print(f"  === AUTOENCODER ===")
print(f"  Precision: {p_ae:.3f} | Recall: {r_ae:.3f} | F1: {f_ae:.3f} | AUC: {auc:.3f}")

# Isolation Forest
print("  Training Isolation Forest...")
contamination = round(n_anom / n_tot, 2)
iforest = IsolationForest(n_estimators=200, contamination=contamination,
                          random_state=SEED, n_jobs=-1)
iforest.fit(X_train)
y_pred_if = (iforest.predict(X_test) == -1).astype(int)
p_if = precision_score(y_test, y_pred_if)
r_if = recall_score(y_test, y_pred_if)
f_if = f1_score(y_test, y_pred_if)
print(f"  === ISOLATION FOREST (contamination={contamination}) ===")
print(f"  Precision: {p_if:.3f} | Recall: {r_if:.3f} | F1: {f_if:.3f}")

# Ensemble Ibrido
scores_ae  = model.reconstruction_error(X_test.astype(np.float32))
if_pred    = iforest.predict(X_test)
y_ensemble              = np.zeros(len(X_test), dtype=int)
mask_blocco             = scores_ae > tau_high
mask_grigia             = (scores_ae > tau_low) & ~mask_blocco
y_ensemble[mask_blocco] = 1
y_ensemble[mask_grigia] = (if_pred[mask_grigia] == -1).astype(int)

n_b = mask_blocco.sum()
n_g = mask_grigia.sum()
n_n = (~mask_blocco & ~mask_grigia).sum()
p_ens = precision_score(y_test, y_ensemble)
r_ens = recall_score(y_test, y_ensemble)
f_ens = f1_score(y_test, y_ensemble)
print(f"  === ENSEMBLE IBRIDO ===")
print(f"  Blocco AE: {n_b:,} | Zona grigia IF: {n_g:,} | Normale: {n_n:,}")
print(f"  Precision: {p_ens:.3f} | Recall: {r_ens:.3f} | F1: {f_ens:.3f}")

# Per categoria
print("\n  Detection rate per categoria (Ensemble):")
for cat_name in np.unique(y_anom):
    mask_cat = y_anom == cat_name
    X_cat    = X_anom[mask_cat].astype(np.float32)
    sc_cat   = model.reconstruction_error(X_cat)
    if_cat   = iforest.predict(X_anom[mask_cat])
    y_ec     = np.zeros(mask_cat.sum(), dtype=int)
    mb = sc_cat > tau_high
    mg = (sc_cat > tau_low) & ~mb
    y_ec[mb] = 1
    y_ec[mg] = (if_cat[mg] == -1).astype(int)
    print(f"    {cat_name:<30} | {y_ec.mean():.3f} | N={mask_cat.sum():,}")

# Confronto finale
print("\n" + "=" * 58)
print("  CONFRONTO FINALE")
print("=" * 58)
print(f"  {'Modello':<25} {'Precision':>9} {'Recall':>9} {'F1':>9}")
print("  " + "-" * 54)
print(f"  {'Autoencoder':<25} {p_ae:>9.3f} {r_ae:>9.3f} {f_ae:>9.3f}")
print(f"  {'Isolation Forest':<25} {p_if:>9.3f} {r_if:>9.3f} {f_if:>9.3f}")
print(f"  {'Ensemble Ibrido':<25} {p_ens:>9.3f} {r_ens:>9.3f} {f_ens:>9.3f}")
print("=" * 58)

# ── 7. Grafici ────────────────────────────────────────────────────────
print("\n[6/6] Grafici...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(train_losses, label='Train', color='steelblue')
axes[0].plot(val_losses,   label='Val',   color='tomato')
axes[0].set_title("Training Loss — Autoencoder (CIC-IDS-2017)")
axes[0].set_xlabel("Epoca"); axes[0].set_ylabel("MSE Loss")
axes[0].legend(); axes[0].grid(alpha=0.3)

sc_norm = model.reconstruction_error(X_test_norm[:5000].astype(np.float32))
sc_anom_plot = model.reconstruction_error(X_anom[:5000].astype(np.float32))
axes[1].hist(sc_norm,      bins=60, alpha=0.7, label='BENIGN',  color='steelblue')
axes[1].hist(sc_anom_plot, bins=60, alpha=0.7, label='Attacchi',color='tomato')
axes[1].axvline(tau_p95,  color='black',  ls='--', lw=1.5, label='p95')
axes[1].axvline(tau_high, color='purple', ls=':',  lw=1.5, label=f'p{TAU_HIGH}')
axes[1].axvline(tau_low,  color='green',  ls=':',  lw=1.5, label=f'p{TAU_LOW}')
axes[1].set_title("Distribuzione Reconstruction Error")
axes[1].set_xlabel("Errore di ricostruzione")
axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)

modelli        = ['Autoencoder', 'Isolation\nForest', 'Ensemble\nIbrido']
precision_vals = [p_ae, p_if, p_ens]
recall_vals    = [r_ae, r_if, r_ens]
f1_vals        = [f_ae, f_if, f_ens]
x   = np.arange(3)
wid = 0.25
axes[2].bar(x - wid, precision_vals, wid, label='Precision', color='steelblue')
axes[2].bar(x,       recall_vals,    wid, label='Recall',    color='tomato')
axes[2].bar(x + wid, f1_vals,        wid, label='F1-Score',  color='seagreen')
axes[2].set_xticks(x); axes[2].set_xticklabels(modelli)
axes[2].set_ylim(0.5, 1.05)
axes[2].set_ylabel('Score')
axes[2].set_title('Confronto Modelli — CIC-IDS-2017')
axes[2].legend(); axes[2].grid(axis='y', alpha=0.3)
for i, (p, r, f) in enumerate(zip(precision_vals, recall_vals, f1_vals)):
    axes[2].text(i - wid, p + 0.005, f'{p:.3f}', ha='center', fontsize=7)
    axes[2].text(i,       r + 0.005, f'{r:.3f}', ha='center', fontsize=7)
    axes[2].text(i + wid, f + 0.005, f'{f:.3f}', ha='center', fontsize=7)

plt.tight_layout()
out_path = f"{OUTPUT_DIR}anomaly_detection_cic_risultati.png"
plt.savefig(out_path, dpi=150)
print(f"  Salvato: {out_path}")
print("\nDone.")
