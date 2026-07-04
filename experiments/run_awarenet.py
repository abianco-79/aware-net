"""
Aware-Net — Esperimento Aware-Net con tc netem
"""
import subprocess, requests, json, time, os, sys, numpy as np

RESULTS_DIR = os.path.expanduser('~/aware_net/results/awarenet')
RYU_API     = 'http://localhost:8080/aware'
N_RUNS, DURATA = 10, 60
os.makedirs(RESULTS_DIR, exist_ok=True)

def out(msg):
    for line in str(msg).replace('\r','').split('\n'):
        sys.stdout.write(line + '\r\n')
    sys.stdout.flush()

def get_pid(h):
    r = subprocess.run(['pgrep','-f',f'mininet:{h}'], capture_output=True, text=True)
    p = r.stdout.strip().split('\n')
    return p[0] if p and p[0] else None

def run(pid, cmd):
    return subprocess.run(['sudo','mnexec','-a',pid]+cmd, capture_output=True, text=True)

def bg(pid, cmd):
    return subprocess.Popen(['sudo','mnexec','-a',pid]+cmd,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def ping(pid, ip, n=20):
    r = run(pid, ['ping','-c',str(n),'-i','0.1',ip])
    lat, plr = 999.0, 100.0
    for line in r.stdout.split('\n'):
        if 'avg' in line:
            try: lat = float(line.split('/')[4])
            except: pass
        if 'packet loss' in line:
            try: plr = float(line.split('%')[0].split()[-1])
            except: pass
    return lat, plr

def netem_add(pid, iface, delay=200, loss=30):
    run(pid, ['tc','qdisc','del','dev',iface,'root'])
    r = run(pid, ['tc','qdisc','add','dev',iface,'root','netem',
                  'delay',f'{delay}ms','loss',f'{loss}%'])
    return r.returncode == 0

def netem_del(pid, iface):
    run(pid, ['tc','qdisc','del','dev',iface,'root'])

def qos(priority, reason):
    try:
        requests.post(f"{RYU_API}/qos",
                      json={'priority':priority,'reason':reason,'confidence':0.92},
                      timeout=3)
    except: pass

def reset_totale(pids, pid_api):
    # 1. Kill assoluto iperf3
    subprocess.run(['sudo','pkill','-9','iperf3'], capture_output=True)
    subprocess.run(['sudo','killall','-9','iperf3'], capture_output=True)
    for p in pids:
        if p:
            subprocess.run(['sudo','mnexec','-a',p,'pkill','-9','iperf3'],
                          capture_output=True)

    # 2. Pulizia tc lato host
    if pid_api:
        subprocess.run(['sudo','mnexec','-a',pid_api,'tc','qdisc','del',
                        'dev','api_gw-eth0','root'], capture_output=True)

    # 3. Pulizia tc lato switch OVS (veth speculari)
    for eth in ['s3-eth1','s3-eth2','s3-eth3','s3-eth4',
                's6-eth1','s6-eth2','s6-eth3','s6-eth4']:
        subprocess.run(['sudo','tc','qdisc','del','dev',eth,'root'],
                      capture_output=True)

    # 4. Cancella SOLO i flussi QoS (priority=100) — non toccare routing base
    for sw in ['s1','s2','s3','s4','s5','s6']:
        subprocess.run(['sudo','ovs-ofctl','del-flows',sw,'priority=100'],
                      capture_output=True)

    # 5. Pausa decay buffer kernel
    time.sleep(6)

pid_db  = get_pid('db_fiscale')
pid_api = get_pid('api_gw')
pid_730 = get_pid('app_730')
pid_cas = get_pid('cassetto')
all_pids = [pid_db, pid_api, pid_730, pid_cas]

if not pid_db:
    out("ERRORE: Mininet non attivo.")
    exit(1)

try:
    USE_QOS = requests.get(f"{RYU_API}/status", timeout=3).status_code == 200
except:
    USE_QOS = False

out(f"Host: db={pid_db} api={pid_api} 730={pid_730}")
out(f"AwareEnforcer: {'OK' if USE_QOS else 'NO'}")

lat_ref_730, _ = ping(pid_730, '10.0.1.1', 10)
lat_ref_api,  _ = ping(pid_api,  '10.0.1.1', 10)
out(f"REF: app_730={lat_ref_730:.1f}ms api_gw={lat_ref_api:.1f}ms")

l730, p730, lapi, papi = [], [], [], []

for i in range(1, N_RUNS+1):
    out(f"\n--- RUN {i}/{N_RUNS} ---")

    # Reset atomico
    reset_totale(all_pids, pid_api)

    # Applica netem su api_gw
    ok = netem_add(pid_api, 'api_gw-eth0')
    out(f"  netem api_gw: {'OK' if ok else 'ERR'}")
    if USE_QOS: qos(100, f'run_{i}')
    time.sleep(1)

    # Avvia server
    bg(pid_db, ['iperf3','-s'])
    time.sleep(3)

    # Avvia traffico saturante e registra timestamp
    t_start = time.time()
    bg(pid_api, ['iperf3','-c','10.0.1.1','-t',str(DURATA),'-b','80M','-u'])
    time.sleep(3)

    # Misura latenza durante la saturazione
    t_ping_start = time.time()
    lat_730, plr_730 = ping(pid_730, '10.0.1.1')
    lat_api,  plr_api  = ping(pid_api,  '10.0.1.1')
    t_ping_elapsed = time.time() - t_ping_start

    # Attendi fine iperf3 in modo dinamico basato sul tempo reale trascorso
    t_elapsed = time.time() - t_start
    t_remaining = max(0, DURATA - t_elapsed + 2)
    if t_remaining > 0:
        time.sleep(t_remaining)

    # Kill esplicito iperf3 client
    subprocess.run(['sudo','mnexec','-a',pid_api,'pkill','-9','iperf3'],
                  capture_output=True)

    l730.append(lat_730); p730.append(plr_730)
    lapi.append(lat_api);  papi.append(plr_api)

    with open(f'{RESULTS_DIR}/run_{i}.json','w') as f:
        json.dump({'run':i,
                   'app_730_latenza':round(lat_730,2),
                   'app_730_plr':round(plr_730,2),
                   'api_gw_latenza':round(lat_api,2),
                   'api_gw_plr':round(plr_api,2),
                   'ping_elapsed_s':round(t_ping_elapsed,2)}, f, indent=2)

    out(f"  app_730: {lat_730:.1f}ms {plr_730:.0f}%  (ping={t_ping_elapsed:.1f}s)")
    out(f"  api_gw:  {lat_api:.1f}ms {plr_api:.0f}%")

    netem_del(pid_api, 'api_gw-eth0')
    time.sleep(5)

summary = {
    'configurazione': 'awarenet',
    'latenza_ref_730_ms': lat_ref_730,
    'latenza_ref_api_ms': lat_ref_api,
    'n_runs': N_RUNS,
    'app_730_latenza': {'mean': round(float(np.mean(l730)),2),
                        'std':  round(float(np.std(l730)),2)},
    'app_730_plr':     {'mean': round(float(np.mean(p730)),2),
                        'std':  round(float(np.std(p730)),2)},
    'api_gw_latenza':  {'mean': round(float(np.mean(lapi)),2),
                        'std':  round(float(np.std(lapi)),2)},
    'api_gw_plr':      {'mean': round(float(np.mean(papi)),2),
                        'std':  round(float(np.std(papi)),2)},
}
out("\nRISULTATI AWARE-NET")
for line in json.dumps(summary, indent=2).split('\n'):
    out(line)
with open(f'{RESULTS_DIR}/summary_awarenet.json','w') as f:
    json.dump(summary, f, indent=2)
