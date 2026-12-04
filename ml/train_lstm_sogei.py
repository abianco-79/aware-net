"""
Aware-Net — Traffic Forecasting LSTM (dati sintetici Sogei)
============================================================
Variante del forecaster LSTM addestrata su dati sintetici
calibrati sui volumi «I numeri di Sogei» (gennaio 2025).
Produce pattern stagionali fiscali realistici (picchi 12.6x).
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ── Configurazione ────────────────────────────────────────────────────
DATA_PATH   = os.path.expanduser(
    '~/aware_net/data/raw/metriche_sintetiche_ade.csv')
OUTPUT_DIR  = os.path.expanduser('~/aware_net/results/')
MODEL_PATH  = os.path.expanduser('~/aware_net/ml/lstm_sogei.pt')
SCALER_PATH = os.path.expanduser('~/aware_net/ml/lstm_sogei_scaler.pkl')

SEED       = 42
W          = 96   # finestra: 96 step da 15 min (dati campionati 1 su 3) = 24h
H          = 12    # orizzonte: 12 step da 15 min = 3h
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE   = 8
MIN_DELTA  = 1e-6
LR         = 1e-3
LR_STEP    = 20
LR_GAMMA   = 0.5

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 60)
print("Aware-Net — LSTM Forecaster (dati Sogei)")
print(f"Finestra input: {W} step ({W*15//60}h) | Orizzonte: {H} step ({H*15}min)")
print("=" * 60)

# ── 1. Caricamento e preprocessing ────────────────────────────────────
print("\n[1/5] Caricamento dati sintetici Sogei...")
df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
df = df.sort_values('timestamp').reset_index(drop=True)

# Aggrega per timestamp (tutti gli host)
ts = df.groupby('timestamp').agg(
    tx_bytes    = ('tx_bytes',    'sum'),
    rx_bytes    = ('rx_bytes',    'sum'),
    tx_dropped  = ('tx_dropped',  'sum'),
    tipo_giornata = ('tipo_giornata', 'first'),
).reset_index()

# Feature engineering
ts['total_bytes'] = ts['tx_bytes'] + ts['rx_bytes']
ts['bw_util']     = ts['total_bytes'] / ts['total_bytes'].max()
ts['drop_rate']   = ts['tx_dropped'] / ts['total_bytes'].clip(lower=1)

# Feature temporali cicliche
ts['ora']         = ts['timestamp'].dt.hour
ts['ora_sin']     = np.sin(2 * np.pi * ts['ora'] / 24)
ts['ora_cos']     = np.cos(2 * np.pi * ts['ora'] / 24)
ts['giorno_sin']  = np.sin(2 * np.pi * ts['timestamp'].dt.dayofweek / 7)
ts['giorno_cos']  = np.cos(2 * np.pi * ts['timestamp'].dt.dayofweek / 7)
ts['mese_sin']    = np.sin(2 * np.pi * ts['timestamp'].dt.month / 12)
ts['mese_cos']    = np.cos(2 * np.pi * ts['timestamp'].dt.month / 12)

# Feature fiscale: is_scadenza
ts['is_scadenza'] = (ts['tipo_giornata'] == 'scadenza').astype(float)
ts['is_pre_sc']   = ts['tipo_giornata'].isin(
    ['pre_scadenza_1g', 'pre_scadenza_3g']).astype(float)

FEATURES = ['bw_util', 'drop_rate', 'ora_sin', 'ora_cos',
            'giorno_sin', 'giorno_cos', 'mese_sin', 'mese_cos',
            'is_scadenza', 'is_pre_sc']
TARGET_IDX = 0  # bw_util

print(f"  Timestep totali: {len(ts):,}")
print(f"  Feature: {len(FEATURES)}")
print(f"  Range: {ts['timestamp'].min()} → {ts['timestamp'].max()}")
print(f"  Giorni scadenza: {ts['is_scadenza'].sum():.0f} timestep")

# ── 2. Sequenze e split ───────────────────────────────────────────────
print("\n[2/5] Creazione sequenze...")
data_arr = ts[FEATURES].values.astype(np.float32)

# Normalizzazione
scaler   = MinMaxScaler()
data_norm = scaler.fit_transform(data_arr)
# Campiona 30.000 timestep per velocizzare il training
# mantenendo la distribuzione temporale
if len(data_norm) > 30_000:
    step = len(data_norm) // 30_000
    data_norm = data_norm[::step]
    print(f"  Dataset ridotto a {len(data_norm):,} timestep")
joblib.dump(scaler, SCALER_PATH)

# Sliding window
X, y = [], []
for i in range(len(data_norm) - W - H):
    X.append(data_norm[i:i+W])
    y.append(data_norm[i+W:i+W+H, TARGET_IDX])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# Split temporale (no data leakage)
split_tr = int(len(X) * 0.70)
split_vl = int(len(X) * 0.85)

X_tr = torch.FloatTensor(X[:split_tr])
y_tr = torch.FloatTensor(y[:split_tr])
X_vl = torch.FloatTensor(X[split_tr:split_vl])
y_vl = torch.FloatTensor(y[split_tr:split_vl])
X_te = torch.FloatTensor(X[split_vl:])
y_te = torch.FloatTensor(y[split_vl:])

print(f"  Train: {len(X_tr):,} | Val: {len(X_vl):,} | Test: {len(X_te):,}")

# ── 3. Modello LSTM ───────────────────────────────────────────────────
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, hidden=128, layers=2,
                 dropout=0.2, horizon=H):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, layers,
                            batch_first=True, dropout=dropout)
        self.fc   = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, horizon)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

d     = X_tr.shape[2]
model = LSTMForecaster(input_dim=d)

# ── 4. Training con early stopping ────────────────────────────────────
print(f"\n[3/5] Training LSTM (max {MAX_EPOCHS} epoche, patience={PATIENCE})...")

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=LR_STEP, gamma=LR_GAMMA)
criterion = nn.MSELoss()

loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X_tr, y_tr),
    batch_size=BATCH_SIZE, shuffle=True
)

train_losses, val_losses = [], []
best_val, wait = float('inf'), 0

for epoch in range(MAX_EPOCHS):
    model.train()
    ep_loss = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ep_loss += loss.item()
    ep_loss /= len(loader)
    train_losses.append(ep_loss)

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_vl), y_vl).item()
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

# ── 5. Valutazione ────────────────────────────────────────────────────
print("\n[4/5] Valutazione...")
with torch.no_grad():
    y_pred = model(X_te).numpy()
y_true = y_te.numpy()

rmse  = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
mae   = mean_absolute_error(y_true.flatten(), y_pred.flatten())
nrmse = rmse / (y_true.max() - y_true.min() + 1e-8)

print(f"\n{'='*40}")
print(f"  RISULTATI LSTM (dati Sogei)")
print(f"{'='*40}")
print(f"  RMSE  : {rmse:.4f}")
print(f"  NRMSE : {nrmse:.4f} ({nrmse*100:.2f}%)")
print(f"  MAE   : {mae:.4f}")
print(f"{'='*40}")

# ── 6. Grafici ────────────────────────────────────────────────────────
print("\n[5/5] Grafici...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(train_losses, label='Train', color='steelblue')
axes[0].plot(val_losses,   label='Val',   color='tomato')
axes[0].set_title("Training Loss — LSTM Sogei")
axes[0].set_xlabel("Epoca"); axes[0].set_ylabel("MSE Loss")
axes[0].legend(); axes[0].grid(alpha=0.3)

n_plot = min(200, len(y_true))
axes[1].plot(y_true[:n_plot, 0], label='Reale',   color='steelblue', lw=1.5)
axes[1].plot(y_pred[:n_plot, 0], label='Previsto', color='tomato',
             ls='--', lw=1.5)
axes[1].set_title(f"Predicted vs Actual — primi {n_plot} step")
axes[1].set_xlabel("Timestep"); axes[1].set_ylabel("bw_util (normalizzato)")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
out_path = f"{OUTPUT_DIR}lstm_sogei_risultati.png"
plt.savefig(out_path, dpi=150)
print(f"  Salvato: {out_path}")
print("\nDone.")
