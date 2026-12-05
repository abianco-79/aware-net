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
  - dopo T_BEFORE_ACTION secondi: [solo awarenet] il controller Ryu installa su s6 (switch di
    api_gw) un OpenFlow meter a LIMIT_KBPS con il flow che lo applica ai pacchetti con
    ipv4_src = api_gw. La richiesta passa dall'API REST dell'enforcer (POST /aware/ratelimit).
  - dopo altri T_AFTER_ACTION secondi: ping da app_730 verso db_fiscale (RTT e perdita)

NOTA: nessun comando tc sull'host sorgente. Lo stato di rete cambia solo tramite
l'API REST del controller; ovs-ofctl e' usato in sola lettura (dump-flows, meter-stats)
per verificare che regola e meter siano installati e per contare i pacchetti scartati.
A fine run la regola e il meter vengono rimossi (DELETE /aware/ratelimit).
La DECISIONE di attivare la mitigazione e' scriptata (dopo T_BEFORE_ACTION secondi):
non e' presa dal sistema.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

DB_IP = "10.0.1.1"
BOTTLENECK_IF = "s3-eth2"
BOTTLENECK_MARK = "rate 30Mbit"
API_IP = "10.0.4.1"       # api_gw
API_SW = "s6"             # switch di accesso di api_gw (dpid 6)
API_DPID = 6
REST = "http://127.0.0.1:8080"
FLOOD_RATE = "80M"
LIMIT_KBPS = 10000        # meter OpenFlow installato dal controller (braccio awarenet)
LIMIT = "%d kbit/s (OpenFlow meter su %s)" % (LIMIT_KBPS, API_SW)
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


def rest(method, path, body=None, timeout=5):
    """Chiamata all'API REST dell'enforcer Ryu. -> (status_http, json|None)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(REST + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return None, None


def switch_flows():
    rc, out = sh(["sudo", "ovs-ofctl", "-O", "OpenFlow13", "dump-flows", API_SW])
    return out


def ratelimit_installed():
    """True se su s6 c'e' il flow con ipv4_src=api_gw che applica il meter."""
    return any(("nw_src=%s" % API_IP) in l and "meter:" in l
               for l in switch_flows().splitlines())


def meter_drops():
    """Pacchetti scartati dalla banda del meter (da 'meter-stats'), o None."""
    rc, out = sh(["sudo", "ovs-ofctl", "-O", "OpenFlow13", "meter-stats", API_SW])
    m = re.search(r"packet_count:(\d+)", out)
    return int(m.group(1)) if m else None


def apply_limit():
    """Chiede al controller il rate-limit su api_gw e verifica che sia installato."""
    code, _ = rest("POST", "/aware/ratelimit",
                   {"src_ip": API_IP, "rate_kbps": LIMIT_KBPS, "dpid": API_DPID,
                    "confidence": 1.0, "reason": "esperimento_S2"})
    time.sleep(0.5)
    return code == 200 and ratelimit_installed()


def clear_limit():
    """Rimuove regola e meter; verifica che la regola sia sparita."""
    rest("DELETE", "/aware/ratelimit", {"src_ip": API_IP, "dpid": API_DPID})
    time.sleep(0.5)
    return not ratelimit_installed()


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
    if need_api_class:       # braccio awarenet: serve l'API REST con s6 connesso
        code, st_ = rest("GET", "/aware/status")
        sw = (st_ or {}).get("switches", [])
        checks.append(("enforcer REST (8080) con switch s6 connesso",
                       code == 200 and API_DPID in sw, "http=%s switches=%s" % (code, sw)))
        checks.append(("nessun rate-limit residuo su %s" % API_SW,
                       clear_limit(), ""))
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
def one_run(mode, i, pids, durata):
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
            limit_ok = apply_limit()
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
        if mode == "awarenet":
            rec["meter_drop_packets"] = meter_drops()   # prima di rimuovere il meter
    finally:
        if mode == "awarenet":
            if not clear_limit():
                die("Impossibile rimuovere il rate-limit da %s: "
                    "controlla con 'sudo ovs-ofctl -O OpenFlow13 dump-flows %s'."
                    % (API_SW, API_SW))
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

    outdir = os.path.join(RESULTS, "s2_" + mode)
    if os.path.isdir(outdir) and any(f.startswith("run_") for f in os.listdir(outdir)):
        bak = outdir + ".old_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        os.rename(outdir, bak)
        print("Risultati precedenti spostati in", bak)
    os.makedirs(outdir, exist_ok=True)

    print("\n== %s: %d run, flood %ds ==" % (mode, n_runs, durata))
    recs = []
    for i in range(1, n_runs + 1):
        rec, ping_txt, flood_txt = one_run(mode, i, pids, durata)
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
               "meter_drop_packets_mean": (st.mean([r["meter_drop_packets"] for r in valid
                                                    if r.get("meter_drop_packets") is not None])
                                           if mode == "awarenet" and any(
                                               r.get("meter_drop_packets") is not None
                                               for r in valid) else None),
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
