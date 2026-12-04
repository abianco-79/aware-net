#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiment.py - Scenario 2 (flood UDP verso db_fiscale): baseline vs Aware-Net

Prerequisiti: topologia Mininet attiva + Ryu attivo (altri terminali).

Uso:
    python3 run_experiment.py check
    python3 run_experiment.py baseline [n_runs=10] [durata_s=20]
    python3 run_experiment.py awarenet [n_runs=10] [durata_s=20]

Misura identica nei due bracci (stesso codice, stessi tempi):
  - flood UDP 80 Mbps da api_gw verso db_fiscale (collo di bottiglia: 30 Mbps su s3-eth2)
  - dopo T_BEFORE_ACTION secondi: [solo awarenet] limitazione di banda dell'host api_gw
  - dopo altri T_AFTER_ACTION secondi: ping da app_730 verso db_fiscale (RTT e perdita)

NOTA: nessun comando tc / ovs-ofctl sugli switch. L'unica modifica allo stato di rete
e' la classe htb 5:1 di api_gw-eth0 (solo awarenet), ripristinata a fine run.
La mitigazione e' una limitazione di banda al bordo dell'host, NON un flusso OpenFlow.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
from datetime import datetime

DB_IP = "10.0.1.1"
BOTTLENECK_IF = "s3-eth2"
BOTTLENECK_MARK = "rate 30Mbit"
API_IF = "api_gw-eth0"
FLOOD_RATE = "80M"
LIMIT = "10mbit"          # limite imposto ad api_gw nel braccio awarenet
T_BEFORE_ACTION = 4       # secondi di flood prima dell'azione
T_AFTER_ACTION = 2        # secondi di assestamento dopo l'azione (anche nel baseline)
PING_COUNT = 30
PING_INTERVAL = 0.2
PAUSE_BETWEEN_RUNS = 4

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))


# ---------------------------------------------------------------- utilita'
def die(msg):
    print("\n[ERRORE] " + msg)
    sys.exit(1)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def host_pid(host):
    r = subprocess.run(["pgrep", "-f", "mininet:" + host],
                       capture_output=True, text=True)
    pids = r.stdout.split()
    if not pids:
        die("Host '%s' non trovato: Mininet e' attivo?" % host)
    return pids[0]


def ns(pid, args, timeout=30):
    return sh(["sudo", "mnexec", "-a", pid] + args, timeout)


def ns_popen(pid, args, capture=True):
    return subprocess.Popen(
        ["sudo", "mnexec", "-a", pid] + args,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.STDOUT if capture else subprocess.DEVNULL,
        text=True)


def get_pids():
    return {"db": host_pid("db_fiscale"),
            "api": host_pid("api_gw"),
            "730": host_pid("app_730")}


def kill_iperf(pids):
    for k in ("db", "api", "730"):
        ns(pids[k], ["pkill", "-9", "iperf3"])


# ------------------------------------------------------------ stato di rete
def bottleneck_ok():
    """La classe htb di s3-eth2 deve essere a 30 Mbit (root namespace)."""
    rc, out = sh(["sudo", "tc", "class", "show", "dev", BOTTLENECK_IF])
    return (BOTTLENECK_MARK in out), out.strip()


def api_class(pid_api):
    """Ritorna (rate, ceil) della classe htb 5:1 di api_gw-eth0, o None."""
    rc, out = ns(pid_api, ["tc", "class", "show", "dev", API_IF])
    m = re.search(r"class htb 5:1\b.*?rate (\S+) ceil (\S+)", out)
    return (m.group(1), m.group(2)) if m else None


def set_api_rate(pid_api, rate, ceil):
    """Modifica la classe 5:1 e verifica rileggendola. True se applicata."""
    ns(pid_api, ["tc", "class", "change", "dev", API_IF, "parent", "5:",
                 "classid", "5:1", "htb", "rate", rate, "ceil", ceil])
    now = api_class(pid_api)
    return bool(now) and now[0].lower() == rate.lower()


# ---------------------------------------------------------------- parser
def parse_ping(txt):
    """-> (replies, loss_pct, avg_ms|None). Se non c'e' la riga di sommario: (None,None,None)."""
    m = re.search(r"(\d+) packets transmitted, (\d+) received.*?([\d.]+)% packet loss", txt)
    if not m:
        return None, None, None
    replies, loss = int(m.group(2)), float(m.group(3))
    r = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", txt)
    return replies, loss, (float(r.group(1)) if r else None)


def parse_iperf_udp(txt):
    """Riga receiver di iperf3 UDP -> (mbps, loss_pct) oppure (None, None)."""
    m = re.search(r"([\d.]+) ([KMG])bits/sec\s+[\d.]+ ms\s+(\d+)/(\d+) \(([\d.e+-]+)%\)\s+receiver", txt)
    if not m:
        return None, None
    mult = {"K": 1e-3, "M": 1.0, "G": 1e3}[m.group(2)]
    return float(m.group(1)) * mult, float(m.group(5))


# ------------------------------------------------------------- preflight
def preflight(pids, need_api_class):
    checks = []
    ok, out = bottleneck_ok()
    checks.append(("collo di bottiglia %s a 30Mbit" % BOTTLENECK_IF, ok, out[:90]))
    cls = api_class(pids["api"])
    checks.append(("classe htb 5:1 su %s" % API_IF,
                   (cls is not None) or not need_api_class, str(cls)))
    rc, out = ns(pids["730"], ["ping", "-c", "3", "-W", "2", DB_IP], timeout=20)
    replies, loss, avg = parse_ping(out)
    checks.append(("ping app_730 -> db_fiscale (Ryu connesso)",
                   bool(replies), "%s risposte su 3" % replies))
    return checks


def print_checks(checks):
    allok = True
    for name, ok, det in checks:
        print("  [%s] %s   (%s)" % ("OK" if ok else "KO", name, det))
        allok = allok and ok
    return allok


# ------------------------------------------------------------------ run
def one_run(mode, i, pids, durata, orig):
    rec = {"run": i, "mode": mode, "durata_s": durata, "limit": None,
           "timestamp": datetime.now().isoformat(timespec="seconds")}
    b0, _ = bottleneck_ok()
    kill_iperf(pids)
    time.sleep(1)
    srv = ns_popen(pids["db"], ["iperf3", "-s", "-1"], capture=False)
    time.sleep(1)
    flood = ns_popen(pids["api"], ["iperf3", "-c", DB_IP, "-u", "-b", FLOOD_RATE,
                                   "-t", str(durata)])
    ping_txt, flood_txt, limit_ok = "", "", True
    try:
        time.sleep(T_BEFORE_ACTION)
        if mode == "awarenet":
            limit_ok = set_api_rate(pids["api"], LIMIT, LIMIT)
            rec["limit"] = LIMIT
        time.sleep(T_AFTER_ACTION)
        rc, ping_txt = ns(pids["730"],
                          ["ping", "-c", str(PING_COUNT), "-i", str(PING_INTERVAL),
                           "-W", "2", DB_IP], timeout=90)
        try:
            flood_txt, _ = flood.communicate(timeout=durata + 25)
        except subprocess.TimeoutExpired:
            flood.kill()
            flood_txt = flood.communicate()[0] or ""
    finally:
        if mode == "awarenet":
            if not set_api_rate(pids["api"], orig[0], orig[1]):
                die("Impossibile ripristinare la banda di api_gw (%s/%s). "
                    "Riavvia la topologia." % orig)
        srv.kill()
        kill_iperf(pids)
    b1, _ = bottleneck_ok()
    replies, loss, avg = parse_ping(ping_txt)
    mbps, floss = parse_iperf_udp(flood_txt)
    rec.update({
        "bottleneck_ok": bool(b0 and b1),
        "limit_applied": bool(limit_ok),
        "flood_ok": mbps is not None,
        "ping_replies": replies,
        "ping_loss_pct": loss,
        "ping_avg_ms": avg,
        "flood_recv_mbps": mbps,
        "flood_loss_pct": floss,
    })
    rec["valid"] = bool(rec["bottleneck_ok"] and rec["flood_ok"]
                        and rec["limit_applied"] and loss is not None)
    return rec, ping_txt, flood_txt


def mean_std(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def fmt(m, s, unit=""):
    return "n/d" if m is None else "%.2f +/- %.2f%s" % (m, s, unit)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("check", "baseline", "awarenet"):
        print(__doc__)
        sys.exit(1)
    mode = sys.argv[1]
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    durata = int(sys.argv[3]) if len(sys.argv) > 3 else 20

    pids = get_pids()
    print("Preflight:")
    allok = print_checks(preflight(pids, need_api_class=(mode != "baseline")))
    if mode == "check":
        sys.exit(0 if allok else 1)
    if not allok:
        die("Preflight fallito: non lancio gli esperimenti.")

    orig = api_class(pids["api"]) or ("100Mbit", "100Mbit")
    outdir = os.path.join(RESULTS, "s2_" + mode)
    if os.path.isdir(outdir) and any(f.startswith("run_") for f in os.listdir(outdir)):
        bak = outdir + ".old_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        os.rename(outdir, bak)
        print("Risultati precedenti spostati in", bak)
    os.makedirs(outdir, exist_ok=True)

    print("\n== %s: %d run, flood %ds ==" % (mode, n_runs, durata))
    recs = []
    for i in range(1, n_runs + 1):
        rec, ping_txt, flood_txt = one_run(mode, i, pids, durata, orig)
        recs.append(rec)
        with open(os.path.join(outdir, "run_%02d.json" % i), "w") as f:
            json.dump(rec, f, indent=2)
        with open(os.path.join(outdir, "raw_run_%02d.txt" % i), "w") as f:
            f.write("### ping\n" + ping_txt + "\n### iperf3 flood\n" + flood_txt)
        print("run %02d  %s  ping=%s ms  perdita=%s%%  flood_rx=%s Mbps" % (
            i, "VALIDA " if rec["valid"] else "NON VALIDA",
            rec["ping_avg_ms"], rec["ping_loss_pct"],
            None if rec["flood_recv_mbps"] is None else round(rec["flood_recv_mbps"], 1)))
        time.sleep(PAUSE_BETWEEN_RUNS)

    valid = [r for r in recs if r["valid"]]
    lat = mean_std([r["ping_avg_ms"] for r in valid])
    los = mean_std([r["ping_loss_pct"] for r in valid])
    summary = {"mode": mode, "n_runs": n_runs, "n_valid": len(valid),
               "durata_s": durata, "flood_rate": FLOOD_RATE,
               "limit": LIMIT if mode == "awarenet" else None,
               "ping_avg_ms_mean": lat[0], "ping_avg_ms_std": lat[1],
               "ping_loss_pct_mean": los[0], "ping_loss_pct_std": los[1],
               "timestamp": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nRun valide: %d/%d" % (len(valid), n_runs))
    print("Latenza ping : " + fmt(lat[0], lat[1], " ms"))
    print("Perdita ping : " + fmt(los[0], los[1], " %"))
    if len(valid) < n_runs:
        print("ATTENZIONE: ci sono run NON valide, guarda raw_run_*.txt in", outdir)


if __name__ == "__main__":
    main()
