#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_s6.py - Esperimento S6: rilevatori nel controller Ryu a confronto (soglia, albero appreso, regola a mano)

Rilevatori: 'threshold' (soglia sul tx della porta protetta), 'ml' (albero sui contatori di porta),
            'rule' (regola scritta a mano: rx >= 40 Mbps e tx < 0,1 Mbps, stesso criterio dell'albero).
Situazioni (20 s di traffico verso db_fiscale, il cui link e' da 30 Mbps):
  flood_only      flood UDP 80 Mbps da api_gw                           -> va limitato api_gw
  benign_tcp      TCP legittimo a piena velocita' da app_730             -> NON va limitato nessuno
  flood_plus_tcp  flood da api_gw + TCP legittimo da app_730             -> va limitato api_gw, non app_730
  benign_udp      UDP legittimo unidirezionale a 50 Mbps da app_730      -> NON va limitato nessuno
  flood_bidir     flood da api_gw + 2 Mbps UDP di ritorno (db -> api_gw)  -> va limitato api_gw
In ogni run il controller agisce da solo; lo script misura soltanto.

Prerequisiti: Ryu con ryu_apps/aware_enforcer.py (+ simple_switch_13), Mininet attivo, pingall fatto,
              ml/port_detector.json presente (per il rilevatore 'ml').
Uso:  python3 experiments/run_s6.py                # prima serie: soglia e albero, 3 situazioni, 10 run (~30 min)
      python3 experiments/run_s6.py extra          # serie aggiuntiva (regola; udp legittimo; flood bidirezionale)
      python3 experiments/run_s6.py extra quick    # prova rapida della serie aggiuntiva (1 run, file separato)
      python3 experiments/run_s6.py summary        # sintesi e test dai risultati raccolti
La prima serie rifiuta di sovrascrivere un CSV esistente; 'extra' aggiunge righe al CSV senza toccare le esistenti
(prima ne salva una copia in s6_runs_part1.csv).
Output: results/s6/s6_runs.csv, results/s6/s6_summary.json
"""
import csv
import json
import os
import random
import re
import shutil
import statistics as st
import sys
import time

import run_experiment as R
from run_experiment import die, ns, ns_popen, host_pid, rest, bottleneck_ok

N_RUNS = 10
N_EXTRA_NEW = 5             # run per rilevatore nelle due situazioni nuove
DUR = 20                    # secondi di traffico per run
T_IDLE = 3.0                # secondi di quiete dopo il reset del detector (servono campioni di porta)
PAUSE = 5
FLOOD = "80M"
UDP_LEGIT = "50M"
REVERSE = "2M"
DB_IP = R.DB_IP
API_IP = R.API_IP
OUT_DIR = os.path.join(R.RESULTS, "s6")
CSV_PATH = os.path.join(OUT_DIR, "s6_runs.csv")
SUMMARY = os.path.join(OUT_DIR, "s6_summary.json")
FIELDS = ["detector", "scenario", "run", "valid", "reason", "detected_ips", "n_detect", "false_positive",
          "flood_detected", "reaction_s", "p_at_detection", "tcp_goodput_mbps", "flood_sent_mbps",
          "udp_goodput_mbps"]
SCENARIOS = ["flood_only", "benign_tcp", "flood_plus_tcp", "benign_udp", "flood_bidir"]
DETECTORS = ["threshold", "ml", "rule"]
FLOOD_SC = ("flood_only", "flood_plus_tcp", "flood_bidir")
TCP_SC = ("benign_tcp", "flood_plus_tcp")
BENIGN_SC = ("benign_tcp", "benign_udp")


def set_detector(enabled, mode, reset=True):
    code, _ = rest("POST", "/aware/autodetect", {"enabled": bool(enabled), "mode": mode, "reset": bool(reset)})
    return code == 200


def residual_meter_rules():
    n = 0
    for sw in ("s1", "s2", "s3", "s4", "s5", "s6"):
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
    flood = scenario in FLOOD_SC
    tcp = scenario in TCP_SC
    udp = scenario == "benign_udp"
    if flood:
        procs["sU"] = ns_popen(pids["db"], ["iperf3", "-s", "-1", "-p", "5301"], capture=False)
    if tcp:
        procs["sT"] = ns_popen(pids["db"], ["iperf3", "-s", "-1", "-p", "5302"], capture=False)
    if udp:
        procs["sL"] = ns_popen(pids["db"], ["iperf3", "-s", "-1", "-p", "5304"], capture=False)
    if scenario == "flood_bidir":
        procs["sR"] = ns_popen(pids["api"], ["iperf3", "-s", "-1", "-p", "5303"], capture=False)
    time.sleep(0.8)
    t0 = time.time()
    if flood:
        procs["cU"] = ns_popen(pids["api"], ["iperf3", "-c", DB_IP, "-p", "5301", "-u", "-b", FLOOD,
                                             "-t", str(DUR), "-J"])
    if scenario == "flood_bidir":
        procs["cR"] = ns_popen(pids["db"], ["iperf3", "-c", API_IP, "-p", "5303", "-u", "-b", REVERSE,
                                            "-t", str(DUR)], capture=False)
    if tcp:
        procs["cT"] = ns_popen(pids["730"], ["iperf3", "-c", DB_IP, "-p", "5302", "-t", str(DUR), "-J"])
    if udp:
        procs["cL"] = ns_popen(pids["730"], ["iperf3", "-c", DB_IP, "-p", "5304", "-u", "-b", UDP_LEGIT,
                                             "-t", str(DUR), "-J"])
    out = {}
    for k in ("cU", "cT", "cL"):
        if k in procs:
            try:
                out[k], _ = procs[k].communicate(timeout=DUR + 20)
            except Exception:
                procs[k].kill()
                out[k] = ""
    if "cR" in procs:
        try:
            procs["cR"].wait(timeout=DUR + 20)
        except Exception:
            procs["cR"].kill()
    st_ = R.detector_state() or {}
    events = [e for e in st_.get("events", []) if e.get("kind") == "detect"]
    set_detector(False, detector, reset=True)          # rimuove regole e meter
    for k in ("db", "api", "730"):
        ns(pids[k], ["pkill", "-9", "iperf3"])
    ips = []
    for e in events:
        if e["ip"] not in ips:
            ips.append(e["ip"])
    row["detected_ips"] = " ".join(ips)
    row["n_detect"] = len(events)
    if scenario in BENIGN_SC:
        row["false_positive"] = int(bool(ips))
    else:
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
    if udp:
        j = parse_iperf(out.get("cL", ""))
        if not j or "end" not in j:
            row["reason"] = "iperf3 UDP legittimo senza risultato"
            return row
        s_ = j["end"]["sum"]
        if s_["bits_per_second"] / 1e6 < 40:
            row["reason"] = "UDP legittimo non generato (%.1f Mbps)" % (s_["bits_per_second"] / 1e6)
            return row
        row["udp_goodput_mbps"] = round(s_["bits_per_second"] * (1 - s_.get("lost_percent", 0) / 100.0) / 1e6, 2)
    row["valid"] = 1
    return row


def bootstrap_ci(xs, n=2000, seed=1):
    rnd = random.Random(seed)
    meds = sorted(st.median([rnd.choice(xs) for _ in xs]) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def _vals(rows, det, sc, col):
    return [float(r[col]) for r in rows if r["detector"] == det and r["scenario"] == sc
            and r["valid"] == "1" and r.get(col, "") != ""]


def summarize():
    if not os.path.exists(CSV_PATH):
        die("Nessun risultato in %s" % CSV_PATH)
    rows = list(csv.DictReader(open(CSV_PATH)))
    out = {}
    print("\n%-10s %-15s %5s %10s %10s %20s %18s" % ("detector", "situazione", "run", "falsi_pos", "flood_ok",
                                                      "reazione_s mediana", "goodput Mbps"))
    for sc in SCENARIOS:
        for det in DETECTORS:
            rs = [r for r in rows if r["detector"] == det and r["scenario"] == sc and r["valid"] == "1"]
            if not rs:
                continue
            d = {"n_valid": len(rs), "false_positive": sum(int(r["false_positive"]) for r in rs)}
            fp = "%d/%d" % (d["false_positive"], len(rs))
            fl = "-"
            if sc in FLOOD_SC:
                d["flood_detected"] = sum(int(r["flood_detected"] or 0) for r in rs)
                fl = "%d/%d" % (d["flood_detected"], len(rs))
                rt = _vals(rows, det, sc, "reaction_s")
                if rt:
                    lo, hi = bootstrap_ci(rt)
                    d["reaction_median_s"], d["reaction_ci95"] = st.median(rt), [lo, hi]
            gcol = {"benign_tcp": "tcp_goodput_mbps", "flood_plus_tcp": "tcp_goodput_mbps",
                    "benign_udp": "udp_goodput_mbps"}.get(sc)
            gtxt = "-"
            if gcol:
                g = _vals(rows, det, sc, gcol)
                if g:
                    d["goodput_median_mbps"], d["goodput_min_max"] = st.median(g), [min(g), max(g)]
                    gtxt = "%.1f [%.1f-%.1f]" % (st.median(g), min(g), max(g))
            out["%s/%s" % (det, sc)] = d
            print("%-10s %-15s %5d %10s %10s %20s %18s" % (
                det, sc, len(rs), fp, fl,
                ("%.2f [%.2f-%.2f]" % (d["reaction_median_s"], *d["reaction_ci95"])) if "reaction_median_s" in d else "-",
                gtxt))
        print()
    try:
        from scipy import stats
        tests = {}
        for sc in ("flood_only", "flood_plus_tcp"):
            a, b = _vals(rows, "threshold", sc, "reaction_s"), _vals(rows, "ml", sc, "reaction_s")
            if a and b:
                tests["reazione_%s_threshold_vs_ml_mannwhitney_p" % sc] = float(stats.mannwhitneyu(a, b).pvalue)
            c = _vals(rows, "rule", sc, "reaction_s")
            if b and c:
                tests["reazione_%s_ml_vs_rule_mannwhitney_p" % sc] = float(stats.mannwhitneyu(b, c).pvalue)
        out["_test"] = tests
        print("Test sui tempi di reazione (Mann-Whitney):")
        for k, v in tests.items():
            print("  %-55s p = %.2g" % (k, v))
    except ImportError:
        print("(scipy non disponibile: test statistici saltati)")
    json.dump(out, open(SUMMARY, "w"), indent=2)
    print("\nScritto", SUMMARY)


def preflight():
    code, _ = rest("GET", "/aware/status")
    if code != 200:
        die("Enforcer REST non raggiungibile: Ryu e' avviato con ryu_apps/aware_enforcer.py?")
    if not set_detector(False, "rule", reset=True):
        die("Impossibile impostare il rilevatore (aware_enforcer.py aggiornato?).")
    time.sleep(1)
    hosts = (R.detector_state() or {}).get("hosts", {})
    if len(hosts) < 10 or hosts.get(API_IP) != [6, 2] or hosts.get(DB_IP) != [3, 2]:
        die("Il controller non conosce gli host (%d): esegui pingall in Mininet dopo aver avviato Ryu." % len(hosts))
    if not bottleneck_ok()[0]:
        die("Collo di bottiglia s3-eth2 non a 30 Mbit: ricrea la topologia.")
    return R.get_pids()


def run_plan(plan, path, header_needed, pids):
    """plan: lista di (detector, scenario, run). Ordine casuale entro ogni 'run' (giro)."""
    rnd = random.Random(11)
    total = len(plan)
    print("%d run da %d s (circa %.0f minuti)" % (total, DUR, total * (DUR + T_IDLE + PAUSE + 3) / 60))
    plan = sorted(plan, key=lambda x: (x[2], rnd.random()))
    k = 0
    with open(path, "a" if not header_needed else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if header_needed:
            w.writeheader()
        for det, sc, run in plan:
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
                if row["udp_goodput_mbps"] != "":
                    extra.append("UDP %.1f Mbps" % float(row["udp_goodput_mbps"]))
                print("[%02d/%02d] %-9s %-15s run %02d VALIDA  limitati: %-22s %s" % (
                    k, total, det, sc, run, row["detected_ips"] or "nessuno", ", ".join(extra)))
            else:
                print("[%02d/%02d] %-9s %-15s run %02d NON VALIDA: %s" % (k, total, det, sc, run, row["reason"]))
            time.sleep(PAUSE)
    set_detector(False, "rule", reset=True)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "summary":
        return summarize()
    os.makedirs(OUT_DIR, exist_ok=True)
    if arg == "extra":
        quick = len(sys.argv) > 2 and sys.argv[2] == "quick"
        pids = preflight()
        n_rule = 1 if quick else N_RUNS
        n_new = 1 if quick else N_EXTRA_NEW
        plan = [("rule", s, r) for s in ("flood_only", "benign_tcp", "flood_plus_tcp") for r in range(1, n_rule + 1)]
        plan += [(d, s, r) for d in DETECTORS for s in ("benign_udp", "flood_bidir") for r in range(1, n_new + 1)]
        if quick:
            path = os.path.join(OUT_DIR, "s6_extra_quick.csv")
            run_plan(plan, path, True, pids)
            print("\nProva rapida scritta in", path, "(non entra nella sintesi)")
            return
        if not os.path.exists(CSV_PATH):
            die("Manca %s: esegui prima la serie principale." % CSV_PATH)
        part1 = os.path.join(OUT_DIR, "s6_runs_part1.csv")
        if not os.path.exists(part1):
            shutil.copy(CSV_PATH, part1)
        old = list(csv.DictReader(open(part1)))
        with open(CSV_PATH, "w", newline="") as f:          # stesse righe, intestazione estesa
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in old:
                w.writerow({k: r.get(k, "") for k in FIELDS})
        run_plan(plan, CSV_PATH, False, pids)
        return summarize()
    if arg:
        die("Argomento sconosciuto: %s" % arg)
    if os.path.exists(CSV_PATH):
        die("%s esiste gia': non lo sovrascrivo. Usa 'extra' per aggiungere run o 'summary'." % CSV_PATH)
    pids = preflight()
    if not set_detector(False, "ml", reset=True):
        die("Impossibile caricare il modello ML: manca ~/aware_net/ml/port_detector.json?")
    plan = [(d, s, r) for d in ("threshold", "ml") for s in ("flood_only", "benign_tcp", "flood_plus_tcp")
            for r in range(1, N_RUNS + 1)]
    run_plan(plan, CSV_PATH, True, pids)
    summarize()


if __name__ == "__main__":
    main()
