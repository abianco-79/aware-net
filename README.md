# Aware-Net

Framework di Intent-Based Networking con controllo predittivo basato su Machine Learning
per la Data Governance del Virtual Data Center dell'Agenzia delle Entrate.

## Tesi
Master di II Livello in Data Science per il Processo Decisionale Pubblico
Universita degli Studi di Roma "Tor Vergata" — A.A. 2024/2025

## Struttura del progetto

    aware_net/
    ├── topology/
    │   └── ade_topology.py              # Topologia Mininet VDC AdE (3 livelli, 16 host)
    ├── ryu_apps/
    │   └── aware_monitor.py             # Raccolta statistiche OpenFlow ogni 5s
    ├── ml/
    │   ├── train_autoencoder.py         # Anomaly Detection non supervisionato
    │   ├── train_classifier.py          # Anomaly Detection supervisionato (XGBoost + RF)
    │   └── train_lstm.py                # Traffic Forecasting LSTM multi-variato
    ├── experiments_A/                   # UNSW-NB15 completo
    │   ├── ml/
    │   │   ├── train_autoencoder.py
    │   │   └── train_classifier.py
    │   └── results/
    ├── experiments_B/                   # UNSW-NB15 senza categoria Generic
    │   ├── ml/
    │   │   ├── train_autoencoder.py
    │   │   └── train_classifier.py
    │   └── results/
    ├── experiments_C/                   # CIC-IDS-2017 (dataset finale)
    │   ├── ml/
    │   │   ├── train_autoencoder.py
    │   │   └── train_classifier.py
    │   └── results/
    ├── experiments/
    │   ├── genera_traffico.py           # Generatore traffico Mininet
    │   └── scala_volumi_ade.py          # Scaling volumi su dati Sogei 2023
    └── results/

## Dataset
- Anomaly Detection (finale): CIC-IDS-2017 (Sharafaldin et al., 2018)
  https://www.kaggle.com/datasets/sweety18/cicids2017-full-dataset
- Anomaly Detection (confronto): UNSW-NB15 (Moustafa & Slay, 2015)
  https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Traffic Forecasting: metriche Mininet calibrate su Sogei Report Integrato 2023

## Requisiti

    pip install torch scikit-learn xgboost pandas numpy matplotlib seaborn joblib

    Mininet 2.3.1
    Ryu SDN Framework
    Python 3.12
    Ubuntu 22.04 (WSL2 su Windows 11)

## Esecuzione

### 1. Topologia Mininet

    # Terminale 1: Ryu con forwarding + monitor
    ryu-manager ryu.app.simple_switch_13 ~/aware_net/ryu_apps/aware_monitor.py

    # Terminale 2: topologia (solo dopo che Ryu e avviato)
    sudo python3 topology/ade_topology.py

    # Verifica connettivita dentro la CLI Mininet
    mininet> pingall

### 2. Raccolta dati traffico

    mininet> py exec(open('/home/USERNAME/aware_net/experiments/genera_traffico.py').read())
    mininet> py traffico_normale(net, 3600)
    mininet> py traffico_picco_scadenza(net, 1800)
    mininet> exit

### 3. Anomaly Detection supervisionato (dataset finale: CIC-IDS-2017)

    python3 ml/train_classifier.py cic

### 4. Anomaly Detection confronto (UNSW-NB15)

    python3 ml/train_classifier.py unsw
    python3 ml/train_classifier.py unsw_no_generic

### 5. Anomaly Detection non supervisionato (confronto metodologico)

    python3 ml/train_autoencoder.py          # UNSW-NB15 completo
    python3 experiments_C/ml/train_autoencoder.py  # CIC-IDS-2017

### 6. Traffic Forecasting

    python3 ml/train_lstm.py

### 7. Scaling volumi su dati Sogei

    python3 experiments/scala_volumi_ade.py

## Risultati Anomaly Detection

### Confronto dataset e approcci (modello finale: XGBoost su CIC-IDS-2017)

| Dataset          | Approccio        | Modello       | Precision | Recall | F1    |
|------------------|------------------|---------------|-----------|--------|-------|
| UNSW completo    | Non supervisionato | Ensemble AE+IF | 0.952   | 0.871  | 0.909 |
| UNSW completo    | Supervisionato   | Random Forest | 0.934     | 0.998  | 0.965 |
| UNSW completo    | Supervisionato   | XGBoost       | 0.932     | 0.999  | 0.964 |
| UNSW no Generic  | Non supervisionato | Ensemble AE+IF | 0.825   | 0.635  | 0.717 |
| UNSW no Generic  | Supervisionato   | Random Forest | 0.789     | 0.999  | 0.881 |
| UNSW no Generic  | Supervisionato   | XGBoost       | 0.783     | 0.999  | 0.878 |
| CIC-IDS-2017     | Non supervisionato | Ensemble AE+IF | 0.889   | 0.477  | 0.621 |
| CIC-IDS-2017     | Supervisionato   | Random Forest | 0.996     | 0.998  | 0.997 |
| **CIC-IDS-2017** | **Supervisionato** | **XGBoost** | **0.996** | **1.000** | **0.998** |

### Detection rate per categoria — XGBoost su CIC-IDS-2017

| Categoria      | Detection Rate | N eventi |
|----------------|---------------|----------|
| bot            | 0.939         | 510      |
| ddos           | 1.000         | 31,830   |
| dos goldeneye  | 1.000         | 2,538    |
| dos hulk       | 1.000         | 57,764   |
| dos slowhttptest | 1.000       | 1,352    |
| dos slowloris  | 0.997         | 1,455    |
| heartbleed     | 1.000         | 1        |
| infiltration   | 1.000         | 4        |
| portscan       | 1.000         | 39,953   |

## Feature importanti — XGBoost su CIC-IDS-2017

| Feature | Importance |
|---------|-----------|
| Average Packet Size | 0.3311 |
| Bwd Packet Length Std | 0.2390 |
| Bwd Header Length | 0.1676 |
| Bwd Packet Length Min | 0.0934 |
| Max Packet Length | 0.0272 |

## Note sui dati
I volumi di traffico simulati sono calibrati sul fattore moltiplicativo 12.6x derivato
dai dati Sogei Report Integrato 2023: 47.5 milioni di dichiarazioni annue con picco
stimato di 2.3 milioni di transazioni nel giorno di scadenza fiscale (30 settembre).

## Riferimenti
- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward Generating a
  New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP 2018.
- Moustafa, N., & Slay, J. (2015). UNSW-NB15. MilCIS 2015, IEEE.
- Sogei S.p.A. (2023). Report Integrato 2023.
  https://www.sogei.it/it/sogei-homepage/sala-stampa/pubblicazioni.html
- McKeown, N. et al. (2008). OpenFlow. ACM SIGCOMM, 38(2), 69-74.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD 2016.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
- Liu, F. T. et al. (2008). Isolation Forest. ICDM 2008, IEEE.
