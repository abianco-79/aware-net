"""
Aware-Net — Anomaly Detection Pipeline
=======================================
Dataset  : UNSW-NB15 (Moustafa & Slay, 2015)
Modelli  : Autoencoder + Isolation Forest + Ensemble Ibrido
Autore   : [Alessandro Bianco]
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
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve
)

# ════════════════════════════════════════════════════════════════════════
# CONFIGURAZIONE
# ════════════════════════════════════════════════════════════════════════
DATA_DIR    = os.path.expanduser('~/aware_net/data/raw/unsw_nb15/')
OUTPUT_DIR = os.path.expanduser('~/aware_net/experiments_B/results/')
MODEL_PATH  = os.path.expanduser('~/aware_net/ml/autoencoder.pt')
SCALER_PATH = os.path.expanduser('~/aware_net/ml/scaler.pkl')

SEED        = 42
BOTTLENECK  = 8
BATCH_SIZE  = 512
MAX_EPOCHS  = 100
PATIENCE    = 10       # early stopping: ferma se val_loss non migliora
MIN_DELTA   = 1e-6     # miglioramento minimo per considerare un'epoca utile
LR          = 1e-3
LR_STEP     = 20       # decadimento learning rate ogni N epoche
LR_GAMMA    = 0.5

# Soglie ensemble (percentili sul validation set normale)
TAU_HIGH_PERCENTILE = 99   # blocco immediato AE
TAU_LOW_PERCENTILE  = 85   # zona grigia → decide IF

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cpu')
print("=" * 60)
print("Aware-Net — Anomaly Detection Pipeline")
print("=" * 60)
print(f"Device  : {device}")
print(f"Output  : {OUTPUT_DIR}")

# ════════════════════════════════════════════════════════════════════════
# 1. CARICAMENTO DATI
# ════════════════════════════════════════════════════════════════════════
print("\n[1/6] Caricamento UNSW-NB15...")
dfs = []
for i in range(1, 5):
    path = f"{DATA_DIR}UNSW-NB15_{i}.csv"
    if os.path.exists(path):
        dfs.append(pd.read_csv(path, header=None, low_memory=False))
        print(f"  File {i}: {len(dfs[-1]):,} righe")

df = pd.concat(dfs, ignore_index=True)

# Assegna nomi colonne automatici — le ultime 2 sono sempre label e attack_cat
n_cols        = df.shape[1]
feature_names = [f"f{i}" for i in range(n_cols - 2)] + ['label', 'attack_cat']
df.columns    = feature_names

# Identifica quale delle ultime 2 colonne è la label binaria
if df.iloc[:, -2].nunique() <= 2:
    LABEL_COL  = feature_names[-2]
    ATTACK_COL = feature_names[-1]
else:
    LABEL_COL  = feature_names[-1]
    ATTACK_COL = feature_names[-2]

df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors='coerce').fillna(0).astype(int)
FEATURE_COLS  = [c for c in df.columns if c not in [LABEL_COL, ATTACK_COL]]

n_tot  = len(df)
n_feat = len(FEATURE_COLS)
n_anom = int(df[LABEL_COL].sum())
print(f"  Totale: {n_tot:,} righe | Features: {n_feat} | Anomalie: {n_anom:,}")

# ════════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ════════════════════════════════════════════════════════════════════════
print("\n[2/6] Preprocessing...")

# Encoding colonne categoriche (object → codice intero)
for col in FEATURE_COLS:
    if df[col].dtype == object:
        df[col] = pd.Categorical(df[col]).codes

X   = df[FEATURE_COLS].apply(pd.to_numeric, errors='coerce').fillna(0).values
y   = df[LABEL_COL].astype(int).values
cat = df[ATTACK_COL].fillna('Normal').str.strip().str.lower()
cat = cat.replace({'backdoors': 'backdoor'})
cat = cat.values

# Split: training e validation solo su flussi normali (label=0)
# Il modello impara esclusivamente il comportamento normale
idx_norm = np.where(y == 0)[0]
idx_anom_all = np.where(y == 1)[0]
# Escludi Generic (traffico sintetico IXIA, non rappresentativo)
mask_no_generic = np.array([
    cat[i].strip().lower() != 'generic' 
    for i in idx_anom_all
])
idx_anom = idx_anom_all[mask_no_generic]
print(f"  Anomalie dopo esclusione Generic: {len(idx_anom):,} (esclusi {(~mask_no_generic).sum():,})")

np.random.shuffle(idx_norm)

n_train = int(len(idx_norm) * 0.75)
n_val   = int(len(idx_norm) * 0.10)

idx_train     = idx_norm[:n_train]
idx_val       = idx_norm[n_train:n_train + n_val]
idx_test_norm = idx_norm[n_train + n_val:]

# Normalizzazione MinMax calibrata sul training set
scaler  = MinMaxScaler()
X_train = scaler.fit_transform(X[idx_train])
X_val   = scaler.transform(X[idx_val])
X_test_norm = scaler.transform(X[idx_test_norm])
X_anom  = scaler.transform(X[idx_anom])
y_anom  = cat[idx_anom]

joblib.dump(scaler, SCALER_PATH)

# Test set misto: normali + anomali (rispecchia la distribuzione reale)
X_test = np.vstack([X_test_norm, X_anom]).astype(np.float32)
y_test = np.array([0] * len(X_test_norm) + [1] * len(X_anom))

print(f"  Train  : {len(X_train):,} flussi normali")
print(f"  Val    : {len(X_val):,} flussi normali")
print(f"  Test   : {len(X_test_norm):,} normali + {len(X_anom):,} anomali")

# ════════════════════════════════════════════════════════════════════════
# 3. MODELLO AUTOENCODER
# ════════════════════════════════════════════════════════════════════════
class Autoencoder(nn.Module):
    """
    Autoencoder simmetrico encoder-decoder.
    Addestrato solo su flussi normali: produce errore di ricostruzione
    elevato per flussi anomali che si discostano dalla distribuzione imparata.
    """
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
        """Restituisce l'errore MSE per campione — usato come anomaly score."""
        with torch.no_grad():
            x_t = torch.FloatTensor(x) if not isinstance(x, torch.Tensor) else x
            return torch.mean((x_t - self.forward(x_t)) ** 2, dim=1).numpy()


# ════════════════════════════════════════════════════════════════════════
# 4. TRAINING CON EARLY STOPPING
# ════════════════════════════════════════════════════════════════════════
print(f"\n[3/6] Training Autoencoder (max {MAX_EPOCHS} epoche, patience={PATIENCE})...")

d     = X_train.shape[1]
model = Autoencoder(input_dim=d, bottleneck=BOTTLENECK)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP, gamma=LR_GAMMA)
criterion = nn.MSELoss()

X_train_t = torch.FloatTensor(X_train)
X_val_t   = torch.FloatTensor(X_val.astype(np.float32))

loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X_train_t, X_train_t),
    batch_size=BATCH_SIZE, shuffle=True
)

train_losses = []
val_losses   = []
best_val     = float('inf')
wait         = 0

for epoch in range(MAX_EPOCHS):
    # Training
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

    # Validation
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val_t), X_val_t).item()
    val_losses.append(val_loss)
    scheduler.step()

    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | Train Loss: {ep_loss:.6f} | Val Loss: {val_loss:.6f}")

    # Early stopping
    if val_loss < best_val - MIN_DELTA:
        best_val = val_loss
        wait     = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"  Early stopping a epoch {epoch} (best val loss: {best_val:.6f})")
            break

# Carica il miglior modello
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
print(f"  Modello salvato: {MODEL_PATH}")

# ════════════════════════════════════════════════════════════════════════
# 5. CALIBRAZIONE SOGLIE E VALUTAZIONE
# ════════════════════════════════════════════════════════════════════════
print("\n[4/6] Calibrazione soglie e valutazione modelli...")

# Soglie calibrate sul validation set normale
scores_val  = model.reconstruction_error(X_val.astype(np.float32))
tau_p95     = float(np.percentile(scores_val, 95))   # soglia AE singolo
tau_high    = float(np.percentile(scores_val, TAU_HIGH_PERCENTILE))  # p99 ensemble
tau_low     = float(np.percentile(scores_val, TAU_LOW_PERCENTILE))   # p85 ensemble

print(f"  Soglia AE (p95)         : {tau_p95:.6f}")
print(f"  Soglia alta p{TAU_HIGH_PERCENTILE} (blocco) : {tau_high:.6f}")
print(f"  Soglia bassa p{TAU_LOW_PERCENTILE} (grigia) : {tau_low:.6f}")

# Score sul test set completo
scores_test = model.reconstruction_error(X_test.astype(np.float32))
y_pred_ae   = (scores_test > tau_p95).astype(int)

p_ae = precision_score(y_test, y_pred_ae)
r_ae = recall_score(y_test, y_pred_ae)
f_ae = f1_score(y_test, y_pred_ae)
auc  = roc_auc_score(y_test, scores_test)

print(f"\n  === AUTOENCODER (soglia p95) ===")
print(f"  Precision : {p_ae:.3f}")
print(f"  Recall    : {r_ae:.3f}")
print(f"  F1-Score  : {f_ae:.3f}")
print(f"  AUC-ROC   : {auc:.3f}")

# Isolation Forest
print("\n  Training Isolation Forest (baseline)...")
iforest = IsolationForest(
    n_estimators=200,
    contamination=0.13,   # proporzione reale anomalie in UNSW-NB15
    random_state=SEED,
    n_jobs=-1
)
iforest.fit(X_train)
y_pred_if = (iforest.predict(X_test) == -1).astype(int)

p_if = precision_score(y_test, y_pred_if)
r_if = recall_score(y_test, y_pred_if)
f_if = f1_score(y_test, y_pred_if)

print(f"  === ISOLATION FOREST ===")
print(f"  Precision : {p_if:.3f}")
print(f"  Recall    : {r_if:.3f}")
print(f"  F1-Score  : {f_if:.3f}")

# ════════════════════════════════════════════════════════════════════════
# 6. ENSEMBLE IBRIDO
# ════════════════════════════════════════════════════════════════════════
print("\n[5/6] Ensemble Ibrido...")
print(f"""
  Logica:
  - score AE > p{TAU_HIGH_PERCENTILE}  → BLOCCO IMMEDIATO (AE ad alta confidenza)
  - score AE > p{TAU_LOW_PERCENTILE}   → ZONA GRIGIA → decide Isolation Forest
  - score AE <= p{TAU_LOW_PERCENTILE}  → NORMALE (passa)
""")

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

print(f"  Distribuzione decisioni:")
print(f"    Blocco immediato (AE)  : {n_b:,} flussi ({n_b/len(X_test)*100:.1f}%)")
print(f"    Zona grigia (IF decide): {n_g:,} flussi ({n_g/len(X_test)*100:.1f}%)")
print(f"    Normale                : {n_n:,} flussi ({n_n/len(X_test)*100:.1f}%)")

p_ens = precision_score(y_test, y_ensemble)
r_ens = recall_score(y_test, y_ensemble)
f_ens = f1_score(y_test, y_ensemble)

print(f"\n  === ENSEMBLE IBRIDO ===")
print(f"  Precision : {p_ens:.3f}")
print(f"  Recall    : {r_ens:.3f}")
print(f"  F1-Score  : {f_ens:.3f}")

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
    print(f"    {cat_name:<22} | {y_ec.mean():.3f} | N={mask_cat.sum():,}")

# ════════════════════════════════════════════════════════════════════════
# 7. TABELLA COMPARATIVA E GRAFICI
# ════════════════════════════════════════════════════════════════════════
print("\n[6/6] Grafici...")

print("\n" + "=" * 58)
print(f"  CONFRONTO FINALE")
print("=" * 58)
print(f"  {'Modello':<25} {'Precision':>9} {'Recall':>9} {'F1':>9}")
print("  " + "-" * 54)
print(f"  {'Autoencoder':<25} {p_ae:>9.3f} {r_ae:>9.3f} {f_ae:>9.3f}")
print(f"  {'Isolation Forest':<25} {p_if:>9.3f} {r_if:>9.3f} {f_if:>9.3f}")
print(f"  {'Ensemble Ibrido':<25} {p_ens:>9.3f} {r_ens:>9.3f} {f_ens:>9.3f}")
print("=" * 58)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Training loss curve
axes[0].plot(train_losses, label='Train', color='steelblue')
axes[0].plot(val_losses,   label='Val',   color='tomato')
axes[0].set_title("Training Loss — Autoencoder")
axes[0].set_xlabel("Epoca"); axes[0].set_ylabel("MSE Loss")
axes[0].legend(); axes[0].grid(alpha=0.3)

# 2. Distribuzione anomaly score
sc_norm = model.reconstruction_error(X_test_norm[:5000].astype(np.float32))
sc_anom = model.reconstruction_error(X_anom[:5000].astype(np.float32))
axes[1].hist(sc_norm, bins=60, alpha=0.7, label='Normali',  color='steelblue')
axes[1].hist(sc_anom, bins=60, alpha=0.7, label='Anomali',  color='tomato')
axes[1].axvline(tau_p95,  color='black',  ls='--', lw=1.5, label=f'p95={tau_p95:.4f}')
axes[1].axvline(tau_high, color='purple', ls=':',  lw=1.5, label=f'p99={tau_high:.4f}')
axes[1].axvline(tau_low,  color='green',  ls=':',  lw=1.5, label=f'p85={tau_low:.4f}')
axes[1].set_title("Distribuzione Reconstruction Error")
axes[1].set_xlabel("Errore di ricostruzione")
axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)

# 3. Confronto modelli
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
axes[2].set_ylim(0.7, 1.05)
axes[2].set_ylabel('Score')
axes[2].set_title('Confronto Modelli')
axes[2].legend(); axes[2].grid(axis='y', alpha=0.3)
for i, (p, r, f) in enumerate(zip(precision_vals, recall_vals, f1_vals)):
    axes[2].text(i - wid, p + 0.005, f'{p:.3f}', ha='center', fontsize=7)
    axes[2].text(i,       r + 0.005, f'{r:.3f}', ha='center', fontsize=7)
    axes[2].text(i + wid, f + 0.005, f'{f:.3f}', ha='center', fontsize=7)

plt.tight_layout()
out_path = f"{OUTPUT_DIR}anomaly_detection_risultati.png"
plt.savefig(out_path, dpi=150)
print(f"\n  Grafici salvati: {out_path}")
print("\nDone.")
