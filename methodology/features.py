# ml/features.py
"""
Costruzione della serie temporale di carico usata da LSTM e forecaster.

I contatori OpenFlow (tx_bytes, rx_bytes, ...) sono CUMULATIVI: il carico
istantaneo va calcolato come differenza tra due letture successive dello
stesso switch, divisa per il tempo trascorso (byte/s).
"""
import numpy as np
import pandas as pd

DT_MIN, DT_MAX = 1, 15     # secondi: intervalli validi tra due letture
BIN            = '5s'      # passo della serie
MIN_SWITCH     = 5         # switch minimi (su 6) per accettare un campione
MAX_GAP        = 10        # secondi: oltre, la serie si spezza in sessioni


def build_rate_series(df):
    """DataFrame grezzo (una riga per porta) -> serie [bin, rate, erate, sess]."""
    sw = df.groupby(['datapath_id', 'timestamp']).agg(
        byt=('tx_bytes', 'sum'), rxb=('rx_bytes', 'sum'),
        err=('tx_errors', 'sum'), drp=('rx_dropped', 'sum')).reset_index()
    sw['byt'] = sw['byt'] + sw['rxb']
    sw = sw.sort_values(['datapath_id', 'timestamp'])
    g = sw.groupby('datapath_id')
    sw['dt'] = g.timestamp.diff().dt.total_seconds()
    sw['db'] = g.byt.diff()
    sw['de'] = g.err.diff() + g.drp.diff()
    # scarta reset dei contatori (diff < 0) e buchi di raccolta
    sw = sw[(sw.db >= 0) & (sw.dt >= DT_MIN) & (sw.dt <= DT_MAX)].copy()
    sw['rate']  = sw.db / sw.dt
    sw['erate'] = sw.de.clip(lower=0) / sw.dt
    sw['bin']   = sw.timestamp.dt.floor(BIN)
    per = sw.groupby(['bin', 'datapath_id']).agg(
        rate=('rate', 'mean'), erate=('erate', 'mean')).reset_index()
    ts = per.groupby('bin').agg(
        rate=('rate', 'sum'), erate=('erate', 'sum'),
        n=('datapath_id', 'nunique')).reset_index()
    ts = ts[ts.n >= MIN_SWITCH].reset_index(drop=True)
    ts['sess'] = (ts['bin'].diff().dt.total_seconds() > MAX_GAP).cumsum()
    return ts


def add_features(ts, rate_max):
    """bw_util = velocita' aggregata / massimo di training; error_rate = errori/byte."""
    ts = ts.copy()
    ts['bw_util']    = ts['rate'] / rate_max
    ts['error_rate'] = ts['erate'] / ts['rate'].clip(lower=1)
    return ts
