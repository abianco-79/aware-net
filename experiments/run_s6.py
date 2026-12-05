#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_s6.py - Esperimento S6: rilevatore a soglia vs rilevatore appreso (albero) nel controller Ryu

Scenari (20 s di traffico verso db_fiscale, il cui link e' da 30 Mbps):
  flood_only      flood UDP 80 Mbps da api_gw                       -> va limitato api_gw
  benign_tcp      TCP legittimo a piena velocita' da app_730        -> NON va limitato nessuno
  flood_plus_tcp  flood UDP 80 Mbps da api_gw + TCP da app_730      -> va limitato api_gw, non app_730
Rilevatori: 'threshold' (soglia sul tx della porta protetta) e 'ml' (albero sui contatori di porta).
In ogni run il controller agisce da solo; lo script misura soltanto (eventi del controller, throughput iperf3).

Prerequisiti: Ryu con ryu_apps/aware_enforcer.py (+ simple_switch_13), Mininet attivo, pingall fatto,
              ml/port_detector.json presente.
Uso:  python3 experiments/run_s6.py quick     (1 run per configurazione)
      python3 experiments/run_s6.py           (10 run per configurazione, circa 30 minuti)
      python3 experiments/run_s6.py summary   (ricalcola la sintesi dai risultati gia' raccolti)
Output: results/s6/s6_runs.csv, results/s6/s6_summary.json
"""
import csv
import json
import os
import random
import re
import statistics as st
import sys
import time

import run_experiment as R
from run_experiment import die, ns, ns_popen, host_pid, rest, bottleneck_ok

N_RUNS = 10
DUR = 20                    # secondi di traffico per run
T_IDLE = 3.0                # secondi di quiete dopo il reset del detector (servono campioni di porta)
PAUSE = 5
FLOOD = "80M"
DB_IP = R.DB_IP
API_IP = R.API_IP
OUT_DIR = os.path.join(R.RESULTS, "s6")
CSV_PATH = os.path.join(OUT_DIR, "s6_runs.csv")
SUMMARY = os.path.join(OUT_DIR, "s6_summary.json")
FIELDS = ["detector", "scenario", "run", "valid", "reason", "detected_ips", "n_detect", "false_positive",
          "flood_detected", "reaction_s", "p_at_detection", "tcp_goodput_mbps", "flood_sent_mbps"]
SCENARIOS = ["flood_only", "benign_tcp", "flood_plus_tcp"]
DETECTORS = ["threshold", "ml"]


def set_detector(enabled, mode, reset=True):
    code, _ = rest("POST", "/aware/autodetect", {"enabled": bool(enabled), "mode": mode, "reset": bool(reset)})
    return code == 200


def residual_meter_rules():
    n = 0
    for sw in ("s1", "s2", "s6", "s4", "s5", "s6"):
        rc, out = R.sh(["sudo", "ovs-ofctl", "-O", "OpenFlow13", "dump-flows", sw])
        n += sum(1 for l in out.splitlines() if "meter:" in l)
    return n


def parse_iperf(out):
    i = out.find("{")
    if i < 0:
        return None
    try:
        return json.loads(out[i:])
    except Exception:
        return None


def one_run(detector, scenario, run, pids):
    row = {k: "" for k in FIELDS}
    row.update(detector=detector, scenario=scenario, run=run, valid=0)
    # stato pulito: nessuna regola con meter, detector azzerato e attivo nel modo voluto
    if not set_detector(True, detector, reset=True):
        row["reason"] = "REST autodetect non risponde (modello mancante?)"
        return row
    time.sleep(T_IDLE)
    if residual_meter_rules():
        time.sleep(1.5)
        if residual_meter_rules():
            row["reason"] = "regole con meter residue"
            return row
    ok, _ = bottleneck_ok()
    if not ok:
        row["reason"] = "collo di bottiglia non a 30 Mbit"
        return row
    for k in ("db", "api", "730"):
        ns(pids[k], ["pkill", "-9", "iperf3"])
    procs = {}
    flood = scenario in ("flood_only", "flood_plus_tcp")
    tcp = scenario in ("benign_tcp", "flood_plus_tcp")
    if flood:
        procs["sU"] = ns_popen(pids["db"], ["iperf3", "-s", "-1", "-p", "5301"], capture=False)
    if tcp:
        procs["sT"] = ns_popen(pids["db"], ["iperf3", "-s", "-1", "-p", "5302"], capture=False)
    time.sleep(0.8)
    t0 = time.time()
    if flood:
        procs["cU"] = ns_popen(pids["api"], ["iperf3", "-c", DB_IP, "-p", "5301", "-u", "-b", FLOOD,
                                             "-t", str(DUR), "-J"])
    if tcp:
        procs["cT"] = ns_popen(pids["730"], ["iperf3", "-c", DB_IP, "-p", "5302", "-t", str(DUR), "-J"])
    out = {}
    for k in ("cU", "cT"):
        if k in procs:
            try:
                out[k], _ = procs[k].communicate(timeout=DUR + 20)
            except Exception:
                procs[k].kill()
                out[k] = ""
    st_ = R.detector_state() or {}
    events = [e for e in st_.get("events", []) if e.get("kind") == "detect"]
    set_detector(False, detector, reset=True)          # rimuove regole e meter
    for k in ("db", "api", "730"):
        ns(pids[k], ["pkill", "-9", "iperf3"])
    # --- misure
    ips = []
    for e in events:
        if e["ip"] not in ips:
            ips.append(e["ip"])
    row["detected_ips"] = " ".join(ips)
    row["n_detect"] = len(events)
    row["false_positive"] = int(any(ip != API_IP for ip in ips))
    if flood:
        j = parse_iperf(out.get("cU", ""))
        if not j or "end" not in j:
            row["reason"] = "iperf3 UDP senza risultato"
            return row
        row["flood_sent_mbps"] = round(j["end"]["sum"]["bits_per_second"] / 1e6, 1)
        if row["flood_sent_mbps"] < 60:
            row["reason"] = "flood non generato (%.1f Mbps)" % row["flood_sent_mbps"]
            return row
        ev = [e for e in events if e["ip"] == API_IP]
        row["flood_detected"] = int(bool(ev))
        if ev:
            row["reaction_s"] = round(ev[0]["t_detect"] - t0, 2)
            row["p_at_detection"] = "" if ev[0].get("p") is None else round(ev[0]["p"], 3)
    if tcp:
        j = parse_iperf(out.get("cT", ""))
        if not j or "end" not in j:
            row["reason"] = "iperf3 TCP senza risultato"
            return row
        row["tcp_goodput_mbps"] = round(j["end"]["sum_received"]["bits_per_second"] / 1e6, 2)
    row["valid"] = 1
    return row


def bootstrap_ci(xs, n=2000, seed=1):
    rnd = random.Random(seed)
    meds = sorted(st.median([rnd.choice(xs) for _ in xs]) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def summarize():
    if not os.path.exists(CSV_PATH):
        die("Nessun risultato in %s" % CSV_PATH)
    rows = list(csv.DictReader(open(CSV_PATH)))
    out = {}
    print("\n%-10s %-15s %5s %12s %12s %20s %18s" % ("detector", "scenario", "run", "falsi_pos", "flood_ok",
                                                      "reazione_s mediana", "TCP goodput Mbps"))
    for det in DETECTORS:
        for sc in SCENARIOS:
            rs = [r for r in rows if r["detector"] == det and r["scenario"] == sc and r["valid"] == "1"]
            if not rs:
                continue
            d = {"n_valid": len(rs), "false_positive": sum(int(r["false_positive"]) for r in rs)}
            s = "%d/%d" % (d["false_positive"], len(rs))
            fl = "-"
            if sc != "benign_tcp":
                d["flood_detected"] = sum(int(r["flood_detected"] or 0) for r in rs)
                fl = "%d/%d" % (d["flood_detected"], len(rs))
                rt = [float(r["reaction_s"]) for r in rs if r["reaction_s"] != ""]
                if rt:
                    lo, hi = bootstrap_ci(rt)
                    d["reaction_median_s"], d["reaction_ci95"] = st.median(rt), [lo, hi]
            if sc != "flood_only":
                g = [float(r["tcp_goodput_mbps"]) for r in rs if r["tcp_goodput_mbps"] != ""]
                d["tcp_goodput_median_mbps"] = st.median(g)
                d["tcp_goodput_min_max"] = [min(g), max(g)]
            out["%s/%s" % (det, sc)] = d
            print("%-10s %-15s %5d %12s %12s %20s %18s" % (
                det, sc, len(rs), s, fl,
                ("%.2f [%.2f-%.2f]" % (d["reaction_median_s"], *d["reaction_ci95"])) if "reaction_median_s" in d else "-",
                ("%.1f [%.1f-%.1f]" % (d["tcp_goodput_median_mbps"], *d["tcp_goodput_min_max"]))
                if "tcp_goodput_median_mbps" in d else "-"))
    # test di confronto soglia vs ML (scipy, se disponibile)
    try:
        from scipy import stats
        tests = {}
        for sc in ("flood_only", "flood_plus_tcp"):
            a = [float(r["reaction_s"]) for r in rows if r["detector"] == "threshold" and r["scenario"] == sc
                 and r["valid"] == "1" and r["reaction_s"] != ""]
            b = [float(r["reaction_s"]) for r in rows if r["detector"] == "ml" and r["scenario"] == sc
                 and r["valid"] == "1" and r["reaction_s"] != ""]
            if a and b:
                tests["reazione_%s_mannwhitney_p" % sc] = float(stats.mannwhitneyu(a, b).pvalue)
        for sc in ("benign_tcp", "flood_plus_tcp"):
            a = [float(r["tcp_goodput_mbps"]) for r in rows if r["detector"] == "threshold" and r["scenario"] == sc
                 and r["valid"] == "1" and r["tcp_goodput_mbps"] != ""]
            b = [float(r["tcp_goodput_mbps"]) for r in rows if r["detector"] == "ml" and r["scenario"] == sc
                 and r["valid"] == "1" and r["tcp_goodput_mbps"] != ""]
            if a and b:
                tests["goodput_%s_mannwhitney_p" % sc] = float(stats.mannwhitneyu(a, b).pvalue)
        fp = {d: [sum(int(r["false_positive"]) for r in rows if r["detector"] == d and r["scenario"] == sc
                      and r["valid"] == "1"),
                  sum(1 for r in rows if r["detector"] == d and r["scenario"] == sc and r["valid"] == "1")]
              for d in DETECTORS for sc in ("benign_tcp",)}
        if all(v[1] for v in fp.values()):
            t, n = fp["threshold"], fp["ml"]
            tests["falsi_positivi_benign_tcp_fisher_p"] = float(
                stats.fisher_exact([[t[0], t[1] - t[0]], [n[0], n[1] - n[0]]])[1])
        out["_test"] = tests
        print("\nTest (soglia vs ML):")
        for k, v in tests.items():
            print("  %-45s p = %.2g" % (k, v))
    except ImportError:
        print("\n(scipy non disponibile: test statistici saltati)")
    json.dump(out, open(SUMMARY, "w"), indent=2)
    print("\nScritto", SUMMARY)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        return summarize()
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    n = 1 if quick else N_RUNS
    code, _ = rest("GET", "/aware/status")
    if code != 200:
        die("Enforcer REST non raggiungibile: Ryu e' avviato con ryu_apps/aware_enforcer.py?")
    if not set_detector(False, "ml", reset=True):
        die("Impossibile caricare il modello ML: manca ~/aware_net/ml/port_detector.json?")
    time.sleep(1)
    st_ = R.detector_state() or {}
    hosts = st_.get("hosts", {})
    if len(hosts) < 10 or hosts.get(API_IP) != [6, 2] or hosts.get(DB_IP) != [3, 2]:
        die("Il controller non conosce gli host (%d): esegui pingall in Mininet dopo aver avviato Ryu." % len(hosts))
    if not bottleneck_ok()[0]:
        die("Collo di bottiglia s3-eth2 non a 30 Mbit: ricrea la topologia.")
    pids = R.get_pids()
    os.makedirs(OUT_DIR, exist_ok=True)
    configs = [(d, s) for d in DETECTORS for s in SCENARIOS]
    total = n * len(configs)
    print("S6: %d configurazioni x %d run = %d run da %d s (circa %.0f minuti)" %
          (len(configs), n, total, DUR, total * (DUR + T_IDLE + PAUSE + 3) / 60))
    rnd = random.Random(11)
    k = 0
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for run in range(1, n + 1):
            order = configs[:]
            rnd.shuffle(order)                 # ordine casuale dentro ogni giro: niente deriva sistematica
            for det, sc in order:
                k += 1
                row = one_run(det, sc, run, pids)
                w.writerow(row)
                f.flush()
                if row["valid"]:
                    extra = []
                    if row["reaction_s"] != "":
                        extra.append("reazione %.2f s" % float(row["reaction_s"]))
                    if row["tcp_goodput_mbps"] != "":
                        extra.append("TCP %.1f Mbps" % float(row["tcp_goodput_mbps"]))
                    print("[%02d/%02d] %-9s %-15s run %02d VALIDA  limitati: %-22s %s" % (
                        k, total, det, sc, run, row["detected_ips"] or "nessuno", ", ".join(extra)))
                else:
                    print("[%02d/%02d] %-9s %-15s run %02d NON VALIDA: %s" % (k, total, det, sc, run, row["reason"]))
                time.sleep(PAUSE)
    set_detector(False, "threshold", reset=True)
    summarize()


if __name__ == "__main__":
    main()
