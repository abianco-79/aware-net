"""
Aware-Net — Resource Forecaster
================================
Loop di inferenza LSTM che legge le metriche di rete ogni 5 minuti
e manda azioni proattive al controller Ryu via REST API.
"""

import os
import time
import json
import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from datetime import datetime
from features import build_rate_series, add_features

# ── Configurazione ────────────────────────────────────────────────────
METRICS_PATH  = os.path.expanduser('~/aware_net/data/raw/metriche_rete.csv')
MODEL_PATH    = os.path.expanduser('~/aware_net/ml/lstm.pt')
SCALER_PATH   = os.path.expanduser('~/aware_net/ml/lstm_scaler.pkl')
META_PATH     = os.path.expanduser('~/aware_net/ml/lstm_meta.pkl')
RYU_API       = 'http://localhost:8080/aware'
POLL_INTERVAL = 30        # secondi tra un'inferenza e la successiva
W             = 12        # finestra input LSTM (12 × 5s = 60s)
SOGLIA_QOS    = 0.80      # se bw_util prevista > 80% → attiva QoS
LOG_PATH      = os.path.expanduser('~/aware_net/results/forecaster_log.csv')

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
if not os.path.exists(META_PATH):
    raise SystemExit("ERRORE: ml/lstm_meta.pkl non trovato. Esegui prima: python3 ml/train_lstm.py")
RATE_MAX = joblib.load(META_PATH)['rate_max']

# ── Modello LSTM ──────────────────────────────────────────────────────
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, hidden=128, layers=2, dropout=0.2, horizon=12):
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

def load_model():
    scaler = joblib.load(SCALER_PATH)
    d      = scaler.n_features_in_
    model  = LSTMForecaster(input_dim=d)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model, scaler

def get_latest_window():
    """Legge le ultime W righe dal CSV delle metriche."""
    df = pd.read_csv(METRICS_PATH, parse_dates=['timestamp'])
    df = df.sort_values('timestamp')

    # Serie di carico (byte/s da differenze dei contatori cumulativi),
    # identica a quella usata in addestramento (ml/features.py)
    ts = build_rate_series(df)
    ts = add_features(ts, RATE_MAX)
    ts = ts[ts['sess'] == ts['sess'].iloc[-1]]      # solo l'ultima sessione continua

    features = ['bw_util', 'error_rate']
    if len(ts) < W:
        return None, None
    return ts[features].values[-W:], ts['bw_util'].values[-1]

def send_qos(confidence, reason):
    """Manda l'azione QoS preventiva al controller Ryu (POST /aware/qos)."""
    try:
        r = requests.post(f"{RYU_API}/qos",
                          json={'priority': 80, 'reason': reason,
                                'confidence': confidence},
                          timeout=3)
        return r.json()
    except Exception as e:
        return {'error': str(e)}


def log_action(bw_current, bw_predicted, action, response):
    """Aggiunge una riga al log del forecaster."""
    response = str(response).replace(',', ';').replace('\n', ' ')
    with open(LOG_PATH, 'a') as f:
        f.write(f"{datetime.now().isoformat()},{bw_current:.4f},"
                f"{bw_predicted:.4f},{action},{response}\n")


def main():
    print("=" * 50)
    print("Aware-Net — Resource Forecaster")
    print(f"Poll interval: {POLL_INTERVAL}s")
    print(f"Soglia QoS: {SOGLIA_QOS*100:.0f}%")
    print("=" * 50)

    # Inizializza log
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, 'w') as f:
            f.write("timestamp,bw_current,bw_predicted,action,response\n")

    # Carica modello
    try:
        model, scaler = load_model()
        print("Modello LSTM caricato.")
    except FileNotFoundError:
        print("ERRORE: modello LSTM non trovato.")
        print("Esegui prima: python3 ml/train_lstm.py")
        return

    print("\nForecaster attivo. Ctrl+C per fermare.\n")

    while True:
        try:
            window, bw_current = get_latest_window()

            if window is None:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                      f"Dati insufficienti, attendo...")
                time.sleep(POLL_INTERVAL)
                continue

            # Normalizza e inferenza
            window_norm = scaler.transform(window)
            x = torch.FloatTensor(window_norm).unsqueeze(0)
            with torch.no_grad():
                pred = model(x).numpy()[0]

            bw_predicted = float(pred.max())

            # Decisione
            if bw_predicted > SOGLIA_QOS:
                action   = 'QOS_PREEMPTIVE'
                response = send_qos(
                    confidence=float(bw_predicted),
                    reason=f'lstm_forecast_peak_{bw_predicted:.2f}'
                )
                print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                      f"⚠ PICCO PREVISTO: {bw_predicted*100:.1f}% → QoS attivata")
            else:
                action   = 'NO_ACTION'
                response = {}
                print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                      f"✓ Carico normale: corrente={bw_current*100:.1f}% "
                      f"previsto={bw_predicted*100:.1f}%")

            log_action(bw_current, bw_predicted, action, str(response))

        except KeyboardInterrupt:
            print("\nForecaster fermato.")
            break
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ERRORE: {e}")

        time.sleep(POLL_INTERVAL)

if __name__ == '__main__':
    main()
