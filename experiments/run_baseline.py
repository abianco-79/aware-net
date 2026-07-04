"""
Aware-Net — Esperimento Baseline
==================================
Scenario S2: picco fiscale con traffico UDP saturante.
Configurazione: SENZA ML, SENZA QoS proattiva.
"""
import subprocess
import json
import time
import os
import sys
import numpy as np

RESULTS_DIR = os.path.expanduser('~/aware_net/results/baseline')
N_RUNS      = 10
DURATA      = 60
os.makedirs(RESULTS_DIR, exist_ok=True)

def get_pid(host_name):
    result = subprocess.run(
        ['pgrep', '-f', f'mininet:{host_name}'],
        capture_output=True, text=True
    )
    pids = result.stdout.strip().split('\n')
    return pids[0] if pids and pids[0] else None

def mnexec_run(pid, cmd_list):
    return subprocess.run(
        ['sudo', 'mnexec', '-a', pid] + cmd_list,
        capture_output=True, text=True
    )

def mnexec_bg(pid, cmd_list):
    return subprocess.Popen(
        ['sudo', 'mnexec', '-a', pid] + cmd_list,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

def misura_latenza(pid_src, dst_ip, n_ping=20):
    result = mnexec_run(pid_src, ['ping', '-c', str(n_ping), '-i', '0.1', dst_ip])
    latenza_ms = 999.0
    plr_ping   = 100.0
    stdout_pulito = result.stdout.replace('\r', '')
    for line in stdout_pulito.split('\n'):
        if 'avg' in line:
            try:
                latenza_ms = float(line.split('/')[4])
            except:
                pass
        if 'packet loss' in line:
            try:
                plr_ping = float(line.split('%')[0].split()[-1])
            except:
                pass
    return latenza_ms, plr_ping

def stampa_dritta(testo):
    """Scrive direttamente sullo stdout forzando CR+LF per evitare le scalinate."""
    linee = str(testo).replace('\r', '').split('\n')
    for linea in linee:
        sys.stdout.write(linea + '\r\n')
    sys.stdout.flush()

# Reset iniziale della shell host
subprocess.run(['stty', 'sane'])

stampa_dritta("=" * 60)
stampa_dritta(f"Aware-Net — BASELINE ({N_RUNS} run x {DURATA}s)")
stampa_dritta("Configurazione: SENZA ML, SENZA QoS")
stampa_dritta("Traffico: 80Mbps UDP su link 30Mbps → congestione reale")
stampa_dritta("=" * 60)

pid_db  = get_pid('db_fiscale')
pid_api = get_pid('api_gw')
pid_730 = get_pid('app_730')
pid_cas = get_pid('cassetto')

if not pid_db:
    stampa_dritta("ERRORE: Mininet non attivo.")
    exit(1)

stampa_dritta(f"Host: db_fiscale={pid_db}, api_gw={pid_api}, app_730={pid_730}")

stampa_dritta("\nMisura latenza di riferimento (no carico)...")
lat_ref, _ = misura_latenza(pid_730, '10.0.1.1', n_ping=10)
stampa_dritta(f"  app_730 ref: {lat_ref:.1f}ms")

lat_list, plr_list = [], []

for i in range(1, N_RUNS + 1):
    stampa_dritta(f"\n--- RUN {i}/{N_RUNS} ---")

    subprocess.run(['sudo', 'pkill', '-9', 'iperf3'], capture_output=True)
    for pid_clean in [pid_db, pid_api, pid_730, pid_cas]:
        if pid_clean:
            subprocess.run(['sudo', 'mnexec', '-a', pid_clean, 'pkill', '-9', 'iperf3'], capture_output=True)
            
    if pid_api:
        subprocess.run(['sudo', 'mnexec', '-a', pid_api, 'tc', 'qdisc', 'del', 'dev', 'api_gw-eth0', 'root'], capture_output=True)
        
    time.sleep(4)

    mnexec_bg(pid_db, ['iperf3', '-s'])
    time.sleep(2)

    mnexec_bg(pid_api, [
        'iperf3', '-c', '10.0.1.1',
        '-t', str(DURATA), '-b', '80M', '-u'
    ])
    time.sleep(3)

    latenza_ms, plr_ping = misura_latenza(pid_730, '10.0.1.1', n_ping=20)

    time.sleep(DURATA - 3)

    lat_list.append(latenza_ms)
    plr_list.append(plr_ping)

    result = {
        'run':            i,
        'configurazione': 'baseline',
        'scenario':       'S2_UDP_saturante',
        'latenza_ms':      round(latenza_ms, 2),
        'plr_ping_pct':    round(plr_ping, 2),
    }
    with open(f'{RESULTS_DIR}/run_{i}.json', 'w') as f:
        json.dump(result, f, indent=2)

    stampa_dritta(f"  Latenza={latenza_ms:.1f}ms | PLR={plr_ping:.0f}%")
    time.sleep(10)

stampa_dritta("\n" + "=" * 60)
stampa_dritta("RISULTATI BASELINE")
stampa_dritta("=" * 60)
summary = {
    'configurazione': 'baseline',
    'latenza_ref_ms': lat_ref,
    'n_runs':         N_RUNS,
    'latenza_ms':     {'mean': round(float(np.mean(lat_list)), 2), 'std': round(float(np.std(lat_list)), 2)},
    'plr_ping_pct':   {'mean': round(float(np.mean(plr_list)), 2), 'std': round(float(np.std(plr_list)), 2)},
}

for riga in json.dumps(summary, indent=2).split('\n'):
    stampa_dritta(riga)

with open(f'{RESULTS_DIR}/summary_baseline.json', 'w') as f:
    json.dump(summary, f, indent=2)

subprocess.run(['stty', 'sane'])
