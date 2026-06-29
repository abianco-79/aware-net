#!/bin/bash
# run_baseline.sh
# Esegue 10 run dello scenario S2 (picco fiscale) SENZA ML
# Misura: packet loss rate, latenza, throughput
# Prerequisito: topologia Mininet attiva + Ryu simple_switch_13

RESULTS_DIR="$HOME/aware_net/results/baseline"
mkdir -p "$RESULTS_DIR"
N_RUNS=10
DURATA_PICCO=300   # 5 minuti di picco per run

echo "================================================"
echo "Aware-Net — Esperimento Baseline (senza ML)"
echo "Run: $N_RUNS | Durata picco: ${DURATA_PICCO}s"
echo "================================================"

for i in $(seq 1 $N_RUNS); do
    echo ""
    echo "--- RUN $i/$N_RUNS ---"
    OUTFILE="$RESULTS_DIR/run_${i}.json"

    # Misura latenza prima del picco (baseline)
    echo "Misura latenza pre-picco..."
    LATENZA_PRE=$(python3 -c "
import subprocess, re, json
result = subprocess.run(
    ['sudo', 'mn', '--test', 'pingall', '--topo', 'single,4'],
    capture_output=True, text=True, timeout=60
)
# Estrai RTT medio dall'output
lines = result.stdout + result.stderr
rtts = re.findall(r'rtt.*?=.*?([\d.]+)/([\d.]+)/([\d.]+)', lines)
if rtts:
    print(rtts[0][1])  # RTT medio
else:
    print('0')
" 2>/dev/null)

    # Genera traffico di picco via mnexec sugli host Mininet
    echo "Generazione traffico picco (${DURATA_PICCO}s)..."
    START_TIME=$(date +%s%N)

    # Lancia iperf3 da più host verso db_fiscale simultaneamente
    sudo mnexec -a $(pgrep -f "mininet:app_730") \
        iperf3 -c 10.0.1.1 -t $DURATA_PICCO -b 80M -J \
        > "$RESULTS_DIR/iperf_run_${i}.json" 2>/dev/null &

    sudo mnexec -a $(pgrep -f "mininet:cassetto") \
        iperf3 -c 10.0.1.1 -t $DURATA_PICCO -b 80M \
        >> /dev/null 2>&1 &

    sudo mnexec -a $(pgrep -f "mininet:api_gw") \
        iperf3 -c 10.0.1.1 -t $DURATA_PICCO -b 80M \
        >> /dev/null 2>&1 &

    wait
    END_TIME=$(date +%s%N)
    ELAPSED=$(( (END_TIME - START_TIME) / 1000000 ))

    # Estrai metriche dall'iperf3 JSON
    python3 -c "
import json, sys, os

iperf_file = '$RESULTS_DIR/iperf_run_${i}.json'
out_file   = '$OUTFILE'
run_num    = $i

try:
    with open(iperf_file) as f:
        data = json.load(f)
    end = data['end']
    bits_per_sec = end['sum_received']['bits_per_second']
    lost_pct     = end['sum'].get('lost_percent', 0)
    latenza_ms   = end['streams'][0]['receiver'].get('mean_rtt', 0) / 1000
except Exception as e:
    bits_per_sec = 0
    lost_pct     = 100
    latenza_ms   = 999

result = {
    'run': run_num,
    'configurazione': 'baseline',
    'scenario': 'S2_picco_scadenza',
    'throughput_mbps': round(bits_per_sec / 1e6, 2),
    'packet_loss_pct': round(lost_pct, 4),
    'latenza_ms':      round(latenza_ms, 2),
    'durata_s':        $DURATA_PICCO
}
with open(out_file, 'w') as f:
    json.dump(result, f, indent=2)
print(f'Run $i: PLR={lost_pct:.2f}% | Latenza={latenza_ms:.1f}ms | Throughput={bits_per_sec/1e6:.1f}Mbps')
"
    sleep 10  # pausa tra un run e il successivo
done

# Aggrega risultati
echo ""
echo "Aggregazione risultati..."
python3 -c "
import json, glob, numpy as np, os

files = sorted(glob.glob('$RESULTS_DIR/run_*.json'))
plr, lat, thr = [], [], []

for f in files:
    with open(f) as fp:
        d = json.load(fp)
    plr.append(d['packet_loss_pct'])
    lat.append(d['latenza_ms'])
    thr.append(d['throughput_mbps'])

summary = {
    'configurazione': 'baseline',
    'n_runs': len(files),
    'packet_loss_pct': {'mean': round(np.mean(plr),4), 'std': round(np.std(plr),4)},
    'latenza_ms':      {'mean': round(np.mean(lat),2),  'std': round(np.std(lat),2)},
    'throughput_mbps': {'mean': round(np.mean(thr),2),  'std': round(np.std(thr),2)},
}
with open('$RESULTS_DIR/summary_baseline.json', 'w') as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
"

echo ""
echo "Risultati salvati in: $RESULTS_DIR"
echo "Done."
