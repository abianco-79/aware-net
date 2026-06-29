# Aware-Net

Framework di Intent-Based Networking con controllo predittivo basato su Machine Learning
per la Data Governance del Virtual Data Center dell'Agenzia delle Entrate.

## Tesi
Master di II Livello in Data Science per il Processo Decisionale Pubblico
Universita degli Studi di Roma "Tor Vergata" — A.A. 2024/2025

## Struttura del progetto

    aware_net/
    ├── topology/
    │   └── ade_topology.py         # Topologia Mininet VDC AdE (3 livelli, 16 host)
    ├── ryu_apps/
    │   └── aware_monitor.py        # Raccolta statistiche OpenFlow ogni 5s
    ├── ml/
    │   ├── train_autoencoder.py    # Anomaly Detection: AE + IF + Ensemble Ibrido
    │   └── train_lstm.py           # Traffic Forecasting: LSTM multi-variato
    ├── experiments/
    │   ├── genera_traffico.py      # Generatore traffico Mininet (normale/picco/anomalo)
    │   └── scala_volumi_ade.py     # Scaling volumi su dati Sogei Report Integrato 2023
    └── results/                    # Grafici e metriche output

## Dataset
- Anomaly Detection: UNSW-NB15 (Moustafa & Slay, 2015)
  https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Traffic Forecasting: metriche raccolte da Mininet, calibrate su Sogei Report Integrato 2023

## Requisiti

    pip install torch scikit-learn pandas numpy matplotlib seaborn joblib

    Mininet 2.3.1
    Ryu SDN Framework
    Python 3.12
    Ubuntu 22.04 (WSL2 su Windows 11)

## Esecuzione

### Passo 1 — Avvia la topologia Mininet

    # Terminale 1: Ryu con forwarding + monitor
    ryu-manager ryu.app.simple_switch_13 ~/aware_net/ryu_apps/aware_monitor.py

    # Terminale 2: topologia (solo dopo che Ryu e avviato)
    sudo python3 topology/ade_topology.py

    # Verifica connettivita dentro la CLI Mininet
    mininet> pingall

### Passo 2 — Raccogli dati di traffico

    # Dentro la CLI Mininet
    mininet> py exec(open('/home/USERNAME/aware_net/experiments/genera_traffico.py').read())
    mininet> py traffico_normale(net, 3600)
    mininet> py traffico_picco_scadenza(net, 1800)
    mininet> py traffico_normale(net, 3600)
    mininet> exit

    # Verifica raccolta dati
    wc -l ~/aware_net/data/raw/metriche_rete.csv

### Passo 3 — Anomaly Detection (UNSW-NB15)

    # Scarica UNSW-NB15 in data/raw/unsw_nb15/ poi:
    python3 ml/train_autoencoder.py

### Passo 4 — Traffic Forecasting (dati Mininet)

    python3 ml/train_lstm.py

### Passo 5 — Scaling volumi su dati Sogei

    python3 experiments/scala_volumi_ade.py

## Risultati Anomaly Detection (UNSW-NB15)

| Modello          | Precision | Recall | F1    |
|------------------|-----------|--------|-------|
| Autoencoder      | 0.938     | 0.783  | 0.854 |
| Isolation Forest | 0.880     | 0.995  | 0.934 |
| Ensemble Ibrido  | 0.952     | 0.871  | 0.909 |

## Detection rate per categoria (Ensemble Ibrido)

| Categoria      | Detection Rate | N eventi |
|----------------|---------------|----------|
| analysis       | 0.650         | 2,677    |
| backdoor       | 0.705         | 2,329    |
| dos            | 0.636         | 16,353   |
| exploits       | 0.780         | 44,525   |
| fuzzers        | 0.476         | 24,246   |
| generic        | 0.987         | 215,481  |
| reconnaissance | 0.395         | 13,987   |
| shellcode      | 0.946         | 1,511    |
| worms          | 0.868         | 174      |

## Note sui dati
I volumi di traffico simulati sono calibrati sul fattore moltiplicativo 12.6x derivato
dai dati Sogei Report Integrato 2023: 47.5 milioni di dichiarazioni annue con picco
stimato di 2.3 milioni di transazioni nel giorno di scadenza fiscale (30 settembre).

## Riferimenti
- Moustafa, N., & Slay, J. (2015). UNSW-NB15: A Comprehensive Data Set for Network
  Intrusion Detection Systems. MilCIS 2015, IEEE.
- Sogei S.p.A. (2023). Report Integrato 2023.
  https://www.sogei.it/it/sogei-homepage/sala-stampa/pubblicazioni.html
- McKeown, N. et al. (2008). OpenFlow: Enabling Innovation in Campus Networks.
  ACM SIGCOMM Computer Communication Review, 38(2), 69-74.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory.
  Neural Computation, 9(8), 1735-1780.
- Liu, F. T. et al. (2008). Isolation Forest. ICDM 2008, IEEE.
