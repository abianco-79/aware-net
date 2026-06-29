"""
Aware-Net — Scaling volumi traffico su dati Sogei
==================================================
Calibra i volumi di traffico simulati sul fattore moltiplicativo 12.6x
derivato dal Report Integrato Sogei 2023.
Fonte: Sogei S.p.A. (2023). Report Integrato 2023.
"""

import pandas as pd
import numpy as np
import os

# ── Dati Sogei ufficiali (Report Integrato 2023) ──────────────────────
DICHIARAZIONI_ANNO     = 47_500_000
SDI_TRANSAZIONI_GIORNO = 6_500_000
F24_ANNO               = 200_000_000
VISITE_PORTALI_ANNO    = 300_000_000
GIORNI_LAVORATIVI      = 252

# ── Calcolo fattore di picco ──────────────────────────────────────────
dichiarazioni_media_g = DICHIARAZIONI_ANNO / GIORNI_LAVORATIVI
dichiarazioni_picco_g = (DICHIARAZIONI_ANNO * 0.25) / 5
FATTORE_PICCO         = dichiarazioni_picco_g / dichiarazioni_media_g

print(f"Media giornaliera dichiarazioni : {dichiarazioni_media_g:,.0f}")
print(f"Picco giornaliero dichiarazioni : {dichiarazioni_picco_g:,.0f}")
print(f"Fattore moltiplicativo picco    : {FATTORE_PICCO:.1f}x")

# ── Carica e scala il CSV Mininet ─────────────────────────────────────
INPUT_PATH  = os.path.expanduser('~/aware_net/data/raw/metriche_rete.csv')
OUTPUT_PATH = os.path.expanduser('~/aware_net/data/processed/metriche_scalate.csv')
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

df = pd.read_csv(INPUT_PATH, parse_dates=['timestamp'])
df = df.sort_values('timestamp').reset_index(drop=True)

if 'tipo_giornata' not in df.columns:
    n = len(df)
    df['tipo_giornata'] = 'normale'
    idx_start = int(n * (1800 / (1800 + 600 + 1800)))
    idx_end   = int(n * ((1800 + 600) / (1800 + 600 + 1800)))
    df.loc[idx_start:idx_end, 'tipo_giornata'] = 'scadenza'

df['fattore_scaling'] = df['tipo_giornata'].map({
    'normale':          1.0,
    'pre_scadenza_3g':  FATTORE_PICCO * 0.5,
    'pre_scadenza_1g':  FATTORE_PICCO * 0.8,
    'scadenza':         FATTORE_PICCO,
    'post_scadenza':    0.6,
    'weekend':          0.3,
    'manutenzione':     0.1,
}).fillna(1.0)

for col in ['tx_bytes', 'rx_bytes', 'tx_packets', 'rx_packets']:
    if col in df.columns:
        df[f'{col}_scaled'] = (df[col] * df['fattore_scaling']).astype(int)

df['fonte_calibrazione']  = 'Sogei_Report_Integrato_2023'
df['fattore_picco_sogei'] = round(FATTORE_PICCO, 1)

df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSalvato: {OUTPUT_PATH}")
print(f"Righe: {len(df):,}")
