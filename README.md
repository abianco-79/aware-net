# Aware-Net

Prototipo di framework SDN + Machine Learning per la gestione della rete di un data center (tesi di Master, Università di Roma Tor Vergata). Topologia emulata con Mininet, controller Ryu (OpenFlow 1.3).

La versione che corrisponde ai risultati della tesi è il tag `v1.0-tesi`.

## Stato del progetto

| Componente | Stato |
|---|---|
| Topologia Mininet (16 host, 6 switch) | funzionante |
| Esperimento Scenario 2 (congestione + auto-rilevamento nel controller (soglia o albero appreso) + meter OpenFlow) | validato, 10 run per configurazione |
| Monitor Ryu (`aware_monitor.py`) e enforcer REST (`aware_enforcer.py`) | implementati |
| Classificatori XGBoost/RF su CIC-IDS-2017 | valutati solo offline, non integrati nel controller |
| LSTM Sogei (dati sintetici) | addestrato offline, NRMSE 2,60% |
| LSTM Mininet + forecaster | prototipo, mai eseguito end-to-end; NRMSE 6,3% (baseline «ripeti l'ultimo valore»: 7,3%) |

## Struttura

    topology/ade_topology.py     Topologia Mininet
    ryu_apps/                    aware_monitor.py (raccolta metriche), aware_enforcer.py (REST su 8080)
    experiments/
        run_experiment.py        Scenario 2: check | baseline | awarenet
        evaluate.py              Statistiche e boxplot dai risultati
        genera_traffico*.py, scala_volumi_ade.py   Generazione traffico
    ml/                          Addestramento (classificatore, LSTM, autoencoder) e resource_forecaster.py
    methodology/                 Esperimenti A/B/C sui classificatori e relativi README
    results/                     Output degli esperimenti (risultati grezzi Scenario 2 in s2_*)

Dati grezzi (`data/raw/`) e modelli (`ml/*.pt`, `ml/*.pkl`) non sono versionati (vedi `.gitignore`). Gli script Ryu e di addestramento usano percorsi fissi `~/aware_net/...`: il repo va clonato in `~/aware_net`.

## Requisiti e ambiente

Testato su Ubuntu 24.04 (WSL2), Python 3.12, Mininet 2.3.0, Open vSwitch 3.3.4, iperf3 3.16, Ryu 4.34 (da GitHub), eventlet 0.41.0.

Pacchetti di sistema (Mininet e Open vSwitch vengono da apt, non dal venv):

    sudo apt install mininet openvswitch-switch iperf3 python3-venv git

Ambiente virtuale Python (su Ubuntu 24.04 `pip install` fuori da un venv è bloccato). Ryu da PyPI non funziona su Python 3.12 con eventlet recente: si installa dal repository GitHub con un setuptools più vecchio, poi si aggiorna eventlet:

    python3 -m venv ~/mininet_env
    source ~/mininet_env/bin/activate
    pip install setuptools==67.8.0 wheel
    git clone https://github.com/faucetsdn/ryu.git ~/ryu
    git -C ~/ryu checkout d6cda4f4
    pip install --no-build-isolation ~/ryu
    pip install -U eventlet==0.41.0 dnspython
    pip install numpy scipy matplotlib requests
    # solo per la parte ML:
    pip install torch scikit-learn xgboost pandas joblib

Dopo l'ultimo `pip install` di eventlet, pip avvisa che ryu richiede `eventlet==0.31.1`: l'avviso è atteso (quella versione non funziona su Python 3.12).

`ryu-manager` esiste solo nel venv: va attivato (`source ~/mininet_env/bin/activate`) in ogni terminale che lancia Ryu, gli script di `experiments/` o quelli di `ml/`. La topologia si avvia invece con `sudo python3 topology/ade_topology.py` (Python di sistema, che contiene il modulo `mininet` installato con apt).

## Topologia

- Core: s1 e s2 (s2 collegato solo a s1, 10 Gbps)
- Aggregazione: s3 Controllo Fiscale, s4 Servizi Cittadino, s5 Sistemi Interni, s6 DMZ, tutti collegati a s1 a 1 Gbps
- 16 host (4 per switch di aggregazione), link host a 100 Mbps
- `db_fiscale` (10.0.1.1, su s3) limitato a 30 Mbps: collo di bottiglia intenzionale

## Avvio

Terminale 1 (controller, con `source ~/mininet_env/bin/activate`):

    ryu-manager ryu.app.simple_switch_13

Terminale 2 (dalla radice del repo):

    sudo python3 topology/ade_topology.py
    mininet> pingall

Per usare monitor o enforcer al posto di quello generico:

    ryu-manager ryu.app.simple_switch_13 ~/aware_net/ryu_apps/aware_monitor.py
    ryu-manager ryu.app.simple_switch_13 ~/aware_net/ryu_apps/aware_enforcer.py

## Esperimento Scenario 2

Con la topologia attiva e Ryu avviato con l'enforcer (`ryu-manager ryu.app.simple_switch_13 ryu_apps/aware_enforcer.py`, REST su 8080) e `pingall` eseguito in Mininet (il controller impara dai packet-in dove sono gli host), in un terzo terminale con venv attivo:

    cd experiments
    python3 run_experiment.py check
    python3 run_experiment.py baseline 10 20
    python3 run_experiment.py awarenet 10 20
    python3 evaluate.py

Un flood UDP da 80 Mbps (`api_gw`) satura il collegamento da 30 Mbps verso `db_fiscale`; si misura il ping da `app_730`. Nella configurazione awarenet l'auto-rilevamento dell'enforcer è attivo: il controller legge i contatori di porta, vede il tx della porta di `s3` verso `db_fiscale` sopra l'80% di 30 Mbps, sceglie la sorgente con più traffico in ingresso (`api_gw`) e installa su `s6` un meter OpenFlow da 10 Mbps. Lo script non interviene e misura il tempo di reazione (mediana 1.5 s). Il rilevamento è a soglia, senza ML. Non cancellare i qdisc su `s3-eth2`: il collo di bottiglia si ripristina solo riavviando la topologia. Una run è valida solo se collo di bottiglia, flood e (per awarenet) limite risultano verificati (per awarenet: regola e meter presenti su s6, controllati con ovs-ofctl).

## Risultati (N=10 run valide per configurazione)

Mediana [Q1–Q3]:

| Metrica | Baseline | Aware-Net |
|---|---|---|
| Latenza ping (ms) | 399.0 [398.8–399.3] | 2.24 [2.22–2.25] |
| Packet loss (%) | 73.3 [56.7–85.8] | 0 |
| Throughput flood ricevuto (Mbps) | 29.1 [29.1–29.1] | 11.7 [11.5–11.9] |
| Tempo di reazione del controller (s) | - | 1.48 [1.32–1.60] |

Mann-Whitney p < 0.001 su tutte le metriche. La latenza di baseline (~399 ms) coincide con la profondità della coda del link shapato (1000 pacchetti a 30 Mbps); la run 1 (899 ms) è un valore anomalo di causa non verificata.

## Dati e addestramento

Dati attesi in `data/raw/` (non versionati):

- `cic_ids2017/combine.csv`: dataset pubblico CIC-IDS-2017, da scaricare a parte
- `metriche_rete.csv`: scritto in append da `aware_monitor.py` mentre la topologia è attiva
- `metriche_sintetiche_ade.csv`: generato da `experiments/genera_traffico_ade.py` (seed 42)

Comandi (venv attivo, dalla radice del repo):

    python3 experiments/genera_traffico_ade.py   # dati sintetici
    python3 ml/train_lstm_sogei.py               # produce ml/lstm_sogei.pt (NRMSE 2,60%)
    python3 ml/train_lstm.py                     # produce ml/lstm.pt, ml/lstm_scaler.pkl e ml/lstm_meta.pkl (NRMSE 6,3%)
    python3 ml/train_classifier.py cic           # classificatori su CIC-IDS-2017 (senza argomento usa UNSW-NB15)

Il forecaster (`ml/resource_forecaster.py`) richiede l'enforcer attivo (REST 8080) e i file prodotti da `ml/train_lstm.py` (`lstm.pt`, `lstm_scaler.pkl`, `lstm_meta.pkl`); non è stato validato end-to-end.

## Limiti noti

- Il classificatore non è integrato: le feature CICFlowMeter non corrispondono ai contatori OpenFlow.
- La mitigazione di S2 è un rilevamento a soglia fissa nel controller (80% di 30 Mbps) che sceglie la sorgente per volume in ingresso; i modelli ML (forecaster, classificatore) non sono nel ciclo. La regola QoS generica `/aware/qos` non differenzia i flussi.
- LSTM Mininet: NRMSE 6.3% contro 7.3% della baseline di persistenza (ripete l'ultimo valore); il test set ha un solo episodio di traffico, quindi il vantaggio non è statisticamente solido.
- Un solo scenario di congestione validato; risultati ottenuti in emulazione.
- La mitigazione dello Scenario 2 è applicata dallo script dell'esperimento, non decisa dal sistema.

## Rilevatore appreso e confronto con la soglia (S6)

Tre rilevatori nel controller (soglia sul carico, albero di decisione appreso, regola a mano) in cinque situazioni di traffico verso db_fiscale. 120 run in due serie.

Modalita' selezionabili: `POST /aware/autodetect {"enabled": true, "mode": "threshold" | "ml" | "rule"}`.
Quella appresa e' un albero di decisione sui contatori di porta (`ml/port_detector.json`), eseguito in puro Python nel controller.

```bash
python3 experiments/collect_port_data.py     # dati etichettati (~15 min) -> data/raw/port_samples.csv
python3 ml/train_port_detector.py            # -> ml/port_detector.json, results/port_detector_report.json
```

| Situazione | Soglia | Albero appreso | Regola a mano |
|---|---|---|---|
| (b) TCP legittimo, host limitato | 10/10 | 0/10 | 0/10 |
| (c) flood + TCP, TCP limitato | 10/10 | 0/10 | 0/10 |
| (d) UDP legittimo 50 Mbps, host limitato | 5/5 | 5/5 | 5/5 |
| (e) flood con 2 Mbps di ritorno, non rilevato | 0/5 | 5/5 | 5/5 |
| (a, c) api_gw limitato | 20/20 | 20/20 | 20/20 |
| Banda TCP, solo TCP (Mbps) | 9.8 [9.3-10.3] | 28.7 [28.6-28.7] | 28.7 [28.6-28.7] |
| Banda TCP, flood + TCP (Mbps) | 7.9 [7.4-8.4] | 17.3 [16.5-18.1] | 17.4 [16.6-17.8] |
| Banda UDP legittimo (Mbps) | 11.6 [11.5-11.8] | 11.7 [11.7-11.9] | 11.8 [11.7-11.9] |
| Reazione, solo flood (s) | 1.43 [1.33-1.62] | 1.30 [1.12-1.47] | 1.45 [1.31-1.60] |
| Reazione, flood + TCP (s) | 1.60 [1.50-1.65] | 1.28 [1.04-1.39] | 1.40 [1.27-1.60] |
| Reazione, flood con ritorno (s) | 1.51 [1.38-1.67] | - | - |

Mediana [IC 95% bootstrap per le reazioni; min-max per la banda].

Reazione mediana 1,3-1,6 s per tutti. L'albero equivale a una regola scritta a mano (rx >= 40 Mbps e tx < 0,1 Mbps), scritta dopo aver visto l'albero: non e' una prova indipendente. Nessun rilevatore domina: la soglia limita il TCP legittimo; albero e regola limitano un UDP legittimo unidirezionale e non vedono un flood con traffico di ritorno. Solo testbed Mininet; scenari ed etichette definiti da noi; (d) ed (e) hanno solo 5 run. Pacchetti/s e dimensione media dei pacchetti sono esclusi dalle feature perche' il TSO/GSO di Mininet li falsa. Etichetta di addestramento: flood = UDP >= 40 Mbps a senso unico.

Riproduzione:

```bash
python3 experiments/run_s6.py          # prima serie (a, b, c; soglia e albero)
python3 experiments/run_s6.py extra    # serie estesa (d, e, regola a mano)
python3 experiments/run_s6.py summary  # tabella e p-value
```

Dati: `results/s6/s6_runs.csv` (120 run), `results/s6/s6_runs_part1.csv` (prima serie), `results/s6/s6_summary.json`.
