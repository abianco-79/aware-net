# Percorso Metodologico

Questa cartella documenta il percorso di raffinamento metodologico
che ha portato alle scelte finali del framework Aware-Net.

## Esperimenti dataset anomaly detection

### exp_A_unsw_completo/
UNSW-NB15 completo (con categoria Generic/IXIA).
- Autoencoder Ensemble: F1=0.909 (gonfiato da Generic al 67%)
- XGBoost supervisionato: F1=0.965

### exp_B_unsw_no_generic/
UNSW-NB15 senza categoria Generic (risultati più onesti).
- Autoencoder Ensemble: F1=0.717
- XGBoost supervisionato: F1=0.881

### exp_C_cic_ids2017/
CIC-IDS-2017 — approccio non supervisionato (confronto).
- Autoencoder Ensemble: F1=0.621

## Modelli LSTM intermedi

### train_lstm.py
LSTM addestrato su dati Mininet reali (iperf3).
NRMSE: 29-36% — insoddisfacente per mancanza di struttura temporale.

### train_autoencoder.py
Autoencoder non supervisionato su UNSW-NB15 (versione base).
Superato dal classificatore XGBoost supervisionato su CIC-IDS-2017.

## Scelte finali adottate
- Anomaly Detection: XGBoost su CIC-IDS-2017 (F1=0.998) → ml/train_classifier.py
- Traffic Forecasting: LSTM su dati Sogei (NRMSE=2.60%) → ml/train_lstm_sogei.py
