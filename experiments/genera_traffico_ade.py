"""
Aware-Net — Generatore traffico sintetico calibrato Sogei
==========================================================
Genera dati di traffico sintetico con pattern fiscali realistici
calibrati sui dati «I numeri di Sogei» (gennaio 2025).
Output: CSV compatibile con train_lstm.py
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

# ── Dati Sogei (I numeri di Sogei, gennaio 2025) ───────────────────────────────
DICHIARAZIONI_ANNO     = 47_500_000
GIORNI_LAVORATIVI      = 252
dichiarazioni_media_g  = DICHIARAZIONI_ANNO / GIORNI_LAVORATIVI
dichiarazioni_picco_g  = (DICHIARAZIONI_ANNO * 0.25) / 5  # ipotesi: 25% delle dichiarazioni in 5 giorni (non dato Sogei)
FATTORE_PICCO          = dichiarazioni_picco_g / dichiarazioni_media_g  # 12.6x

OUTPUT_PATH = os.path.expanduser(
    '~/aware_net/data/raw/metriche_sintetiche_ade.csv'
)
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

SEED = 42
np.random.seed(SEED)

# Profilo orario normalizzato (calibrato su pattern PA italiana)
PROFILO_ORARIO = {
    0:0.02, 1:0.01, 2:0.01, 3:0.01, 4:0.01, 5:0.02,
    6:0.04, 7:0.06, 8:0.09, 9:0.11, 10:0.12, 11:0.11,
    12:0.07, 13:0.08, 14:0.10, 15:0.09, 16:0.07, 17:0.05,
    18:0.03, 19:0.02, 20:0.02, 21:0.02, 22:0.02, 23:0.01
}

MOLTIPLICATORI = {
    'normale':          1.0,
    'pre_scadenza_3g':  FATTORE_PICCO * 0.5,
    'pre_scadenza_1g':  FATTORE_PICCO * 0.8,
    'scadenza':         FATTORE_PICCO,
    'post_scadenza':    0.6,
    'weekend':          0.3,
}

# Calendario scadenze fiscali
SCADENZE = [
    '2024-03-18',  # CU
    '2024-05-16',  # IVA trimestrale
    '2024-08-20',  # IVA trimestrale
    '2024-09-30',  # 730
    '2024-11-18',  # IVA trimestrale
]

def tipo_giornata(data):
    ds = data.strftime('%Y-%m-%d')
    dw = data.weekday()
    if dw >= 5:
        return 'weekend'
    if ds in SCADENZE:
        return 'scadenza'
    # Giorni pre-scadenza
    for sc in SCADENZE:
        sc_dt = datetime.strptime(sc, '%Y-%m-%d')
        delta = (sc_dt - data).days
        if delta == 1:
            return 'pre_scadenza_1g'
        if delta <= 3:
            return 'pre_scadenza_3g'
    return 'normale'

print("Generazione traffico sintetico calibrato Sogei...")
print(f"Fattore picco: {FATTORE_PICCO:.1f}x")

records = []
start   = datetime(2024, 1, 1)
N_GIORNI = 365
GRANULARITA_MIN = 5
N_HOST = 16

for day_offset in range(N_GIORNI):
    data = start + timedelta(days=day_offset)
    tipo = tipo_giornata(data)
    molt = MOLTIPLICATORI.get(tipo, 1.0)

    n_step = (24 * 60) // GRANULARITA_MIN
    for step in range(n_step):
        ts  = data + timedelta(minutes=step * GRANULARITA_MIN)
        ora = ts.hour
        peso = PROFILO_ORARIO[ora]

        for host_id in range(N_HOST):
            bw = peso * molt * np.random.normal(1.0, 0.15)
            bw = float(np.clip(bw, 0.01, 1.0))

            # Simula bytes come nel CSV reale di Mininet
            tx_bytes   = int(bw * 1e8 * np.random.uniform(0.8, 1.2))
            rx_bytes   = int(bw * 0.3e8 * np.random.uniform(0.8, 1.2))
            tx_packets = int(tx_bytes / 1500)
            rx_packets = int(rx_bytes / 1500)

            # Packet loss aumenta con il carico
            tx_dropped = int(max(0, (bw - 0.8) * 100)) if bw > 0.8 else 0

            records.append({
                'timestamp':   ts.isoformat(),
                'datapath_id': host_id % 6 + 1,
                'port_no':     host_id % 4 + 1,
                'rx_bytes':    rx_bytes,
                'tx_bytes':    tx_bytes,
                'rx_packets':  rx_packets,
                'tx_packets':  tx_packets,
                'rx_errors':   0,
                'tx_errors':   0,
                'rx_dropped':  0,
                'tx_dropped':  tx_dropped,
                'tipo_giornata': tipo,
            })

df = pd.DataFrame(records)
df.to_csv(OUTPUT_PATH, index=False)

print(f"Generati {len(df):,} record")
print(f"Range: {df['timestamp'].min()} → {df['timestamp'].max()}")
print(f"Distribuzione tipo_giornata:")
print(df.drop_duplicates('timestamp').groupby('tipo_giornata').size())
print(f"\nSalvato: {OUTPUT_PATH}")
