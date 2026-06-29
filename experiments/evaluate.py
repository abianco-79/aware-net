"""
Aware-Net — Valutazione comparativa Baseline vs Aware-Net
==========================================================
Legge i risultati degli esperimenti e produce tabella + grafici
per il Cap. 6.2 della tesi.
"""

import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os

BASE_DIR   = os.path.expanduser('~/aware_net/results/baseline/')
AWARE_DIR  = os.path.expanduser('~/aware_net/results/awarenet/')
OUTPUT_DIR = os.path.expanduser('~/aware_net/results/')

def load_results(directory):
    files = sorted(glob.glob(f"{directory}run_*.json"))
    plr, lat, thr = [], [], []
    for f in files:
        with open(f) as fp:
            d = json.load(fp)
        plr.append(d['packet_loss_pct'])
        lat.append(d['latenza_ms'])
        thr.append(d['throughput_mbps'])
    return np.array(plr), np.array(lat), np.array(thr)

print("=" * 60)
print("Aware-Net — Confronto Baseline vs Aware-Net")
print("=" * 60)

plr_b, lat_b, thr_b = load_results(BASE_DIR)
plr_a, lat_a, thr_a = load_results(AWARE_DIR)

# T-test per significatività statistica
_, p_plr = stats.ttest_ind(plr_b, plr_a)
_, p_lat = stats.ttest_ind(lat_b, lat_a)
_, p_thr = stats.ttest_ind(thr_b, thr_a)

print(f"\n{'Metrica':<25} {'Baseline':>12} {'Aware-Net':>12} {'Miglioramento':>15} {'p-value':>10}")
print("-" * 78)

for label, b, a, p in [
    ("Packet Loss Rate (%)", plr_b, plr_a, p_plr),
    ("Latenza media (ms)",   lat_b, lat_a, p_lat),
    ("Throughput (Mbps)",    thr_b, thr_a, p_thr),
]:
    migl = ((b.mean() - a.mean()) / b.mean() * 100) if label != "Throughput (Mbps)" \
           else ((a.mean() - b.mean()) / b.mean() * 100)
    sig  = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {label:<23} {b.mean():>8.3f}±{b.std():.3f} "
          f"{a.mean():>8.3f}±{a.std():.3f} "
          f"{migl:>+12.1f}% {p:>8.4f} {sig}")

# Grafici
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Confronto Baseline vs Aware-Net — Scenario S2 (Picco Fiscale)",
             fontsize=13, fontweight='bold')

metriche = [
    ("Packet Loss Rate (%)", plr_b, plr_a),
    ("Latenza media (ms)",   lat_b, lat_a),
    ("Throughput (Mbps)",    thr_b, thr_a),
]

for ax, (label, b, a) in zip(axes, metriche):
    x    = np.arange(len(b))
    ax.plot(x, b, 'o-', color='tomato',    label='Baseline', lw=2)
    ax.plot(x, a, 's-', color='steelblue', label='Aware-Net', lw=2)
    ax.axhline(b.mean(), color='tomato',    ls='--', alpha=0.5, lw=1)
    ax.axhline(a.mean(), color='steelblue', ls='--', alpha=0.5, lw=1)
    ax.set_title(label)
    ax.set_xlabel("Run")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
out_path = f"{OUTPUT_DIR}confronto_baseline_awarenet.png"
plt.savefig(out_path, dpi=150)
print(f"\nGrafico salvato: {out_path}")
print("\nDone.")
