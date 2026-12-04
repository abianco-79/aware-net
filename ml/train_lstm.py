# ml/train_lstm.py
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import os, joblib

DATA_PATH   = os.path.expanduser('~/aware_net/data/raw/metriche_rete.csv')
OUTPUT_DIR  = os.path.expanduser('~/aware_net/results/')
MODEL_PATH  = os.path.expanduser('~/aware_net/ml/lstm.pt')

W  = 12   # finestra input: 12 righe (una per risposta di switch)
H  = 12   # orizzonte previsione: 12 righe avanti

# ── Caricamento e preprocessing ──────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
df = df.sort_values(['timestamp','datapath_id','port_no'])

# Aggrega per timestamp: media di tutte le porte/switch
ts = df.groupby('timestamp').agg(
    tx_bytes   = ('tx_bytes',   'sum'),
    rx_bytes   = ('rx_bytes',   'sum'),
    tx_errors  = ('tx_errors',  'sum'),
    rx_dropped = ('rx_dropped', 'sum'),
).reset_index().sort_values('timestamp')

# Feature derivate
ts['total_bytes'] = ts['tx_bytes'] + ts['rx_bytes']
ts['bw_util']     = ts['total_bytes'] / ts['total_bytes'].max()
ts['error_rate']  = (ts['tx_errors'] + ts['rx_dropped']) / \
                     ts['total_bytes'].clip(lower=1)

features = ['bw_util', 'error_rate']
target   = 'bw_util'

scaler = MinMaxScaler()
data   = scaler.fit_transform(ts[features].values)
joblib.dump(scaler, MODEL_PATH.replace('.pt','_scaler.pkl'))

# ── Sequenze sliding window ───────────────────────────────────────────
def make_sequences(data, w, h, target_idx=0):
    X, y = [], []
    for i in range(len(data) - w - h):
        X.append(data[i:i+w])
        y.append(data[i+w:i+w+h, target_idx])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X, y = make_sequences(data, W, H)
split_tr = int(len(X) * 0.70)
split_vl = int(len(X) * 0.85)

X_tr, y_tr = torch.FloatTensor(X[:split_tr]),   torch.FloatTensor(y[:split_tr])
X_vl, y_vl = torch.FloatTensor(X[split_tr:split_vl]), torch.FloatTensor(y[split_tr:split_vl])
X_te, y_te = torch.FloatTensor(X[split_vl:]),   torch.FloatTensor(y[split_vl:])
print(f"Sequenze: train={len(X_tr)} | val={len(X_vl)} | test={len(X_te)}")

# ── Modello LSTM ──────────────────────────────────────────────────────
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, hidden=128, layers=2, dropout=0.2, horizon=H):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, layers,
                            batch_first=True, dropout=dropout)
        self.fc   = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(),
                                   nn.Linear(64, horizon))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model     = LSTMForecaster(input_dim=len(features))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=0.7)
criterion = nn.MSELoss()

loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X_tr, y_tr),
    batch_size=32, shuffle=True
)

# ── Training ──────────────────────────────────────────────────────────
print("Training LSTM...")
best_val, patience, wait = float('inf'), 15, 0
train_losses, val_losses = [], []

for epoch in range(100):
    model.train()
    tl = sum(
        (optimizer.zero_grad(),
         (l := criterion(model(xb), yb)),
         l.backward(), optimizer.step(), l.item())[4]
        for xb, yb in loader
    ) / len(loader)
    model.eval()
    with torch.no_grad():
        vl = criterion(model(X_vl), y_vl).item()
    scheduler.step()
    train_losses.append(tl); val_losses.append(vl)
    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | Train: {tl:.6f} | Val: {vl:.6f}")
    if vl < best_val:
        best_val, wait = vl, 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        wait += 1
        if wait >= patience:
            print(f"  Early stopping a epoch {epoch}")
            break

# ── Valutazione ───────────────────────────────────────────────────────
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()
with torch.no_grad():
    y_pred = model(X_te).numpy()
y_true = y_te.numpy()

rmse = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
mae  = mean_absolute_error(y_true.flatten(), y_pred.flatten())
nrmse = rmse / (y_true.max() - y_true.min() + 1e-8)

print(f"\n=== RISULTATI LSTM ===")
print(f"RMSE  : {rmse:.4f}")
print(f"NRMSE : {nrmse:.4f} ({nrmse*100:.2f}%)")
print(f"MAE   : {mae:.4f}")

# ── Grafici ───────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses, label='Train'); ax1.plot(val_losses, label='Val')
ax1.set_title("Loss curve LSTM"); ax1.legend()
ax2.plot(y_true[:50, 0], label='Reale', color='steelblue')
ax2.plot(y_pred[:50, 0], label='Previsto', color='tomato', ls='--')
ax2.set_title("Predicted vs Actual (primi 50 step)"); ax2.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}lstm_risultati.png", dpi=150)
print(f"Grafici salvati in {OUTPUT_DIR}")
