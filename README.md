# Aware-Net

Framework di Intent-Based Networking con controllo predittivo basato su Machine Learning
per la Data Governance del Virtual Data Center dell'Agenzia delle Entrate.

## Tesi
Master di II Livello in Data Science per il Processo Decisionale Pubblico
Universita degli Studi di Roma "Tor Vergata" - A.A. 2024/2025

## Struttura del progetto

    aware_net/
    ├── topology/
    │   └── ade_topology.py              # Topologia Mininet VDC AdE (3 livelli, 16 host)
    ├── ryu_apps/
    │   ├── aware_monitor.py             # Raccolta statistiche OpenFlow ogni 5s
    │   └── aware_enforcer.py            # API REST QoS enforcement + audit trail
    ├── ml/
    │   ├── train_classifier.py          # FINALE: XGBoost + RF su CIC-IDS-2017
    │   ├── train_lstm_sogei.py          # FINALE: LSTM forecasting su dati Sogei
    │   └── resource_forecaster.py       # Loop inferenza LSTM → Ryu ogni 30s
    ├── experiments/
    │   ├── run_baseline.py              # 10 run baseline senza ML
    │   ├── run_awarenet.py              # 10 run con differenziazione flussi tc netem
    │   ├── evaluate.py                  # Confronto statistico + grafici Cap. 6.2
    │   ├── genera_traffico.py           # Generatore traffico Mininet
    │   ├── genera_traffico_ade.py       # Generatore sintetico calibrato Sogei 2023
    │   └── scala_volumi_ade.py          # Scaling volumi su dati Sogei 2023
    ├── methodology/                     # Percorso metodologico (documentazione)
    │   ├── exp_A_unsw_completo/         # UNSW-NB15 completo: Ensemble F1=0.909
    │   ├── exp_B_unsw_no_generic/       # UNSW-NB15 senza Generic: F1=0.717
    │   ├── exp_C_cic_ids2017/           # CIC-IDS-2017 non supervisionato: F1=0.621
    │   ├── train_autoencoder.py         # Autoencoder non supervisionato (superato)
    │   └── train_lstm.py                # LSTM su dati Mininet (NRMSE 29-36%, superato)
    └── results/
        ├── baseline/                    # JSON risultati baseline (10 run)
        ├── awarenet/                    # JSON risultati Aware-Net (10 run)
        └── confronto_baseline_awarenet.png

## Dataset
- Anomaly Detection (finale): CIC-IDS-2017 (Sharafaldin et al., 2018)
  https://www.kaggle.com/datasets/sweety18/cicids2017-full-dataset
- Anomaly Detection (confronto metodologico): UNSW-NB15 (Moustafa & Slay, 2015)
  https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Traffic Forecasting: dati sintetici calibrati su Sogei Report Integrato 2023
- Dati SDN: metriche OpenFlow raccolte da Mininet tramite aware_monitor.py

## Requisiti

    pip install torch scikit-learn xgboost pandas numpy matplotlib seaborn joblib requests

    Mininet 2.3.1
    Ryu SDN Framework
    Python 3.12
    Ubuntu 22.04 (WSL2 su Windows 11)

## Esecuzione

### 1. Topologia Mininet

    # Terminale 1
    ryu-manager ryu.app.simple_switch_13 ~/aware_net/ryu_apps/aware_monitor.py

    # Terminale 2 (solo dopo che Ryu e avviato)
    sudo python3 topology/ade_topology.py

    mininet> pingall

### 2. Raccolta dati traffico (per training LSTM)

    mininet> py exec(open('/home/USERNAME/aware_net/experiments/genera_traffico.py').read())
    mininet> py traffico_normale(net, 7200)
    mininet> py traffico_picco_scadenza(net, 3600)

### 3. Anomaly Detection supervisionato (modello finale)

    # Scarica CIC-IDS-2017 in data/raw/cic_ids2017/ poi:
    python3 ml/train_classifier.py cic

### 4. Traffic Forecasting LSTM

    python3 ml/train_lstm_sogei.py

### 5. Esperimenti SDN — Baseline vs Aware-Net

    # Ryu con enforcer
    ryu-manager ryu.app.simple_switch_13 ~/aware_net/ryu_apps/aware_enforcer.py

    # Topologia
    sudo python3 topology/ade_topology.py

    # Esperimenti
    python3 experiments/run_baseline.py
    python3 experiments/run_awarenet.py
    python3 experiments/evaluate.py

## Risultati finali

### Esperimenti SDN — Scenario S2 (Picco Fiscale, 10 run)

| Configurazione | Latenza app_730 | PLR app_730  | p-value  |
|----------------|-----------------|--------------|----------|
| Baseline       | 398.2ms (±0.6)  | 28.0% (±6.0) | —        |
| Aware-Net      | 1.2ms (±0.09)   | 0.0% (±0.0)  | <0.001   |
| Miglioramento  | -99.7%          | -100%        | ***      |

api_gw (degradato intenzionalmente): latenza 201.7ms, PLR 27.5%

### Anomaly Detection — CIC-IDS-2017

| Modello          | Precision | Recall | F1    | AUC   |
|------------------|-----------|--------|-------|-------|
| Random Forest    | 0.996     | 0.998  | 0.997 | —     |
| XGBoost (finale) | 0.996     | 1.000  | 0.998 | 1.000 |

Confronto approcci metodologici:

| Approccio             | Dataset               | F1    |
|-----------------------|-----------------------|-------|
| Ensemble non sup.     | UNSW-NB15 completo    | 0.909 |
| Ensemble non sup.     | UNSW-NB15 no Generic  | 0.717 |
| Ensemble non sup.     | CIC-IDS-2017          | 0.621 |
| XGBoost supervisionato| CIC-IDS-2017          | 0.998 |

### Traffic Forecasting LSTM

| Dataset               | NRMSE  | Note                              |
|-----------------------|--------|-----------------------------------|
| Mininet reale (iperf3)| 29-36% | Struttura temporale insufficiente |
| Sogei sintetico       | 2.60%  | Pattern fiscali calibrati         |

## Riferimenti
- Sharafaldin, I. et al. (2018). CIC-IDS-2017. ICISSP 2018.
- Moustafa, N., & Slay, J. (2015). UNSW-NB15. MilCIS 2015, IEEE.
- Sogei S.p.A. (2023). Report Integrato 2023.
- McKeown, N. et al. (2008). OpenFlow. ACM SIGCOMM, 38(2), 69-74.
- Chen, T., & Guestrin, C. (2016). XGBoost. KDD 2016.
- Hochreiter, S., & Schmidhuber, J. (1997). LSTM. Neural Computation.
- Liu, F. T. et al. (2008). Isolation Forest. ICDM 2008.
