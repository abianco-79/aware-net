#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_port_data.py - raccolta di dati ETICHETTATI dai contatori di porta OpenFlow

Prerequisiti: Ryu con ryu_apps/aware_enforcer.py + topologia Mininet attiva + `pingall` fatto.

Uso:   python3 collect_port_data.py            (circa 15 minuti)
       python3 collect_port_data.py quick      (prova rapida: 1 scenario per tipo)

Genera traffico nel testbed (scenari noti allo script, quindi con etichetta certa) e, ogni 0,5 s,
legge dal controller (GET /aware/ports) le feature di ogni porta di accesso.
Etichetta per riga (una riga = una porta di accesso a un istante):
  1  = la porta e' quella di un host che sta inviando un FLOOD UDP (>= 40 Mbps)
  0  = qualsiasi altra cosa: porta a riposo, ping, TCP (anche a piena velocita'), UDP moderato (<= 20 Mbps),
       porta di destinazione di un flusso
 -1  = campione ambiguo (transitori di avvio/fine di uno scenario): escluso dall'addestramento
Output: data/raw/port_samples.csv
"""
import csv
import os
import random
import sys
import time

from run_experiment import host_pid, ns, ns_popen, rest, die   # stesse utilita' dell'esperimento S2

HOSTS = {'db_fiscale': '10.0.1.1', 'app_730': '10.0.1.2', 'app_iva': '10.0.1.3', 'app_cu': '10.0.1.4',
         'web_prec': '10.0.2.1', 'cassetto': '10.0.2.2', 'fatture': '10.0.2.3', 'pagamenti': '10.0.2.4',
         'hr_system': '10.0.3.1', 'contab': '10.0.3.2', 'doc_mgr': '10.0.3.3', 'monitoring': '10.0.3.4',
         'api_gw': '10.0.4.1', 'proxy': '10.0.4.2', 'vpn_gw': '10.0.4.3', 'honeypot': '10.0.4.4'}
NAMES = list(HOSTS)
DUR = 15          # secondi di traffico per scenario
PAUSE = 3         # pausa tra scenari
SAMPLE_S = 0.5
EDGE_AMBIG_START = 1.5   # s dopo l'avvio dei client: transitorio
EDGE_AMBIG_END = 1.0     # s prima/dopo la fine dei client: transitorio
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "data", "raw", "port_samples.csv"))

FIELDS = ['scenario', 'kind', 'run', 't_rel', 'ip', 'dpid', 'port',
          'rx_mbps', 'tx_mbps', 'rx_kpps', 'ack_ratio', 'avg_pkt_b', 'd_rx_mbps', 'label']


def build_scenarios(quick=False):
    """Lista di scenari. Ogni scenario: dict(kind, flows=[(proto, src, dst, rate, label_src)])"""
    rnd = random.Random(7)
    sc = []

    def pair(avoid=()):
        while True:
            a, b = rnd.sample(NAMES, 2)
            if a not in avoid and b not in avoid:
                return a, b

    def add(kind, flows, ping=False):
        sc.append({'kind': kind, 'flows': flows, 'ping': ping})

    n = (lambda k: 1) if quick else (lambda k: k)
    for _ in range(n(2)):
        add('idle', [])
    for _ in range(n(3)):
        a, b = pair(); add('ping', [], ping=(a, b))
    for _ in range(n(8)):
        a, b = pair(); add('tcp_bulk', [('tcp', a, b, '0', 0)])
    for r in (['10M', '30M'] * n(2)):
        a, b = pair(); add('tcp_lim', [('tcp', a, b, r, 0)])
    for r in (['2M', '5M', '10M', '20M'] * n(2)):
        a, b = pair(); add('udp_mod', [('udp', a, b, r, 0)])
    for r in (['40M', '60M', '80M', '100M'] * n(3)):
        a, b = pair(); add('flood', [('udp', a, b, r, 1)])
    for r in (['60M', '80M', '100M', '80M'] * n(2)):
        a, b = pair()
        c, d = pair(avoid=(a, b))
        add('mixed', [('udp', a, b, r, 1), ('tcp', c, d, '0', 0)])
    rnd.shuffle(sc)
    return sc


def get_ports():
    code, js = rest("GET", "/aware/ports")
    return js["ports"] if code == 200 and js else None


def run_scenario(idx, sc, pids, writer):
    kind, flows = sc['kind'], sc['flows']
    base_port = 5300 + 10 * (idx % 50)
    procs = []
    flooders = {HOSTS[f[1]] for f in flows if f[4] == 1}
    for i, (proto, src, dst, rate, lab) in enumerate(flows):          # server
        procs.append(ns_popen(pids[dst], ["iperf3", "-s", "-1", "-p", str(base_port + i)], capture=False))
    if flows:
        time.sleep(0.8)
    t0 = time.time()
    for i, (proto, src, dst, rate, lab) in enumerate(flows):          # client
        cmd = ["iperf3", "-c", HOSTS[dst], "-p", str(base_port + i), "-t", str(DUR)]
        if proto == "udp":
            cmd += ["-u", "-b", rate]
        elif rate != "0":
            cmd += ["-b", rate]
        procs.append(ns_popen(pids[src], cmd, capture=False))
    if sc['ping']:
        a, b = sc['ping']
        procs.append(ns_popen(pids[a], ["ping", "-i", "0.2", "-c", str(int(DUR / 0.2)), HOSTS[b]], capture=False))
    rows, last_t = 0, {}
    while time.time() - t0 < DUR + 1.0:
        ports = get_ports()
        t_rel = time.time() - t0
        if ports:
            ambiguous = (kind != 'idle' and (t_rel < EDGE_AMBIG_START or t_rel > DUR - EDGE_AMBIG_END))
            for p in ports:
                if p['t'] < time.time() - 2 * SAMPLE_S:
                    continue                                          # campione vecchio
                if p['t'] <= last_t.get(p['ip'], 0):
                    continue                                          # stesso campione gia' registrato
                last_t[p['ip']] = p['t']
                active = (p['rx_mbps'] + p['tx_mbps']) > 0.05
                if not active and kind not in ('idle', 'ping'):
                    continue                                          # porte a riposo: le teniamo solo in idle/ping
                label = 1 if p['ip'] in flooders else 0
                if ambiguous:
                    label = -1
                writer.writerow([idx, kind, 0, round(t_rel, 2), p['ip'], p['dpid'], p['port']] +
                                [round(p[f], 4) for f in ['rx_mbps', 'tx_mbps', 'rx_kpps', 'ack_ratio',
                                                          'avg_pkt_b', 'd_rx_mbps']] + [label])
                rows += 1
        time.sleep(SAMPLE_S)
    for pr in procs:
        try:
            pr.kill()
        except Exception:
            pass
    for h in set([f[1] for f in flows] + [f[2] for f in flows] + list(sc['ping'] or [])):
        ns(pids[h], ["pkill", "-9", "iperf3"])
        ns(pids[h], ["pkill", "-9", "ping"])
    return rows


def main():
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    code, st = rest("GET", "/aware/status")
    if code != 200:
        die("Enforcer REST non raggiungibile: Ryu e' avviato con ryu_apps/aware_enforcer.py?")
    # solo polling dei contatori: detector spento (non deve agire durante la raccolta)
    if not rest("POST", "/aware/autodetect", {"enabled": False, "poll": True, "reset": True})[0] == 200:
        die("Impossibile attivare il polling dei contatori.")
    time.sleep(2)
    ports = get_ports()
    if not ports or len(ports) < 10:
        die("Il controller non vede le porte di accesso (%s): esegui pingall in Mininet dopo aver avviato Ryu." %
            (len(ports) if ports else 0))
    pids = {n: host_pid(n) for n in NAMES}
    scs = build_scenarios(quick)
    print("%d scenari da %ds (circa %.0f minuti)" % (len(scs), DUR, len(scs) * (DUR + PAUSE + 2) / 60))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tot = 0
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i, sc in enumerate(scs):
            desc = ", ".join("%s %s->%s %s" % (p, s, d, r) for p, s, d, r, _ in sc['flows']) or (
                "ping %s->%s" % sc['ping'] if sc['ping'] else "nessun traffico")
            print("[%02d/%02d] %-9s %s" % (i + 1, len(scs), sc['kind'], desc))
            tot += run_scenario(i, sc, pids, w)
            f.flush()
            time.sleep(PAUSE)
    rest("POST", "/aware/autodetect", {"enabled": False, "poll": False, "reset": True})
    print("\nFatto: %d righe in %s" % (tot, OUT))


if __name__ == "__main__":
    main()
