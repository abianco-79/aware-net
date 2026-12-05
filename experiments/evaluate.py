#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py - confronto baseline vs Aware-Net (Scenario 2)
Legge results/s2_baseline/run_*.json e results/s2_awarenet/run_*.json,
usa solo le run con "valid": true.

Uso:  python3 evaluate.py
Dipendenze opzionali: scipy (test statistici), matplotlib (boxplot)
    pip install scipy matplotlib
"""
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))


def load(mode):
    runs = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "s2_" + mode, "run_*.json"))):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def col(runs, key):
    return [r[key] for r in runs if r.get("valid") and r.get(key) is not None]


def ms(v):
    if not v:
        return "n/d"
    return "%.2f +/- %.2f" % (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)


def med(v):
    if len(v) < 2:
        return "n/d"
    q = st.quantiles(v, n=4, method="inclusive")
    return "%.2f [%.2f-%.2f]" % (st.median(v), q[0], q[2])


def main():
    base, awr = load("baseline"), load("awarenet")
    if not base or not awr:
        print("Mancano i risultati (results/s2_baseline e/o results/s2_awarenet).")
        return
    out = {}
    print("%-28s %-20s %-20s" % ("", "baseline", "aware-net"))
    print("%-28s %-20s %-20s" % ("run valide / totali",
          "%d/%d" % (len([r for r in base if r.get("valid")]), len(base)),
          "%d/%d" % (len([r for r in awr if r.get("valid")]), len(awr))))
    metrics = [("ping_avg_ms", "latenza ping (ms)"),
               ("ping_loss_pct", "perdita ping (%)"),
               ("flood_recv_mbps", "flood ricevuto (Mbps)")]
    try:
        from scipy import stats
    except ImportError:
        stats = None
        print("(scipy non installato: salto i test statistici)")
    for key, label in metrics:
        b, a = col(base, key), col(awr, key)
        print("%-28s %-20s %-20s" % (label, ms(b), ms(a)))
        print("%-28s %-20s %-20s" % ("  mediana [Q1-Q3]", med(b), med(a)))
        out[key] = {"baseline": b, "awarenet": a}
        if stats and len(b) > 1 and len(a) > 1:
            t = stats.ttest_ind(b, a, equal_var=False)
            try:
                u = stats.mannwhitneyu(b, a, alternative="two-sided")
                pu = u.pvalue
            except ValueError:
                pu = float("nan")
            print("%-28s Welch p=%.3g   Mann-Whitney p=%.3g" % ("", t.pvalue, pu))
            out[key]["welch_p"] = float(t.pvalue)
            out[key]["mannwhitney_p"] = float(pu)
    # tempo di reazione del controller (solo awarenet, auto-rilevamento)
    for key, label in (("detect_s", "decisione del controller (s)"),
                       ("action_s", "regola inviata (s)"),
                       ("visible_s", "meter visibile su s6 (s)")):
        a = col(awr, key)
        if a:
            print("%-28s %-20s %-20s" % ("reazione: " + label, "-", med(a)))
            out.setdefault("reazione", {})[key] = a
    drops = col(awr, "meter_drop_packets")
    if drops:
        print("%-28s %-20s %-20s" % ("pacchetti scartati dal meter", "-", med(drops)))
    with open(os.path.join(RESULTS, "s2_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
        for ax, (key, label) in zip(axs, metrics[:2]):
            ax.boxplot([out[key]["baseline"], out[key]["awarenet"]])
            ax.set_xticklabels(["baseline", "Aware-Net"])
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        png = os.path.join(RESULTS, "s2_boxplot.png")
        fig.savefig(png, dpi=200)
        print("Grafico:", png)
    except ImportError:
        print("(matplotlib non installato: salto il grafico)")


if __name__ == "__main__":
    main()
