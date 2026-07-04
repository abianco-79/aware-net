"""
Aware-Net — Valutazione comparativa Baseline vs Aware-Net
==========================================================
Confronto: latenza e PLR baseline vs awarenet (app_730 prioritario)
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

def load_baseline(directory):
    files = sorted(glob.glob(f"{directory}run_*.json"))
    lat, plr = [], []
    for f in files:
        with open(f) as fp:
            d = json.load(fp)
        lat.append(d['latenza_ms'])
        plr.append(d['plr_ping_pct'])
    return np.array(lat), np.array(plr)

def load_awarenet(directory):
    files = sorted(glob.glob(f"{directory}run_*.json"))
    lat_730, plr_730, lat_api, plr_api = [], [], [], []
    for f in files:
        with open(f) as fp:
            d = json.load(fp)
        lat_730.append(d['app_730_latenza'])
        plr_730.append(d['app_730_plr'])
        lat_api.append(d['api_gw_latenza'])
        plr_api.append(d['api_gw_plr'])
    return (np.array(lat_730), np.array(plr_730),
            np.array(lat_api),  np.array(plr_api))

print("=" * 65)
print("Aware-Net — Confronto Baseline vs Aware-Net")
print("=" * 65)

lat_b, plr_b                         = load_baseline(BASE_DIR)
lat_730, plr_730, lat_api, plr_api   = load_awarenet(AWARE_DIR)

_, p_lat = stats.ttest_ind(lat_b, lat_730)
_, p_plr = stats.ttest_ind(plr_b, plr_730)

print(f"\n{'Metrica':<30} {'Baseline':>12} {'AwareNet 730':>14} {'Migl.':>8} {'p-value':>10}")
print("-" * 78)

for label, b, a, p in [
    ("Latenza app_730 (ms)", lat_b, lat_730, p_lat),
    ("PLR app_730 (%)",      plr_b, plr_730, p_plr),
]:
    migl = (b.mean() - a.mean()) / max(b.mean(), 0.001) * 100
    sig  = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {label:<28} "
          f"{b.mean():>8.1f}±{b.std():.1f} "
          f"{a.mean():>8.1f}±{a.std():.1f} "
          f"{migl:>+6.1f}% "
          f"{p:>8.4f} {sig}")

print(f"\n  api_gw degradato intenzionalmente:")
print(f"  Latenza api_gw: {lat_api.mean():.1f}ms (±{lat_api.std():.1f})")
print(f"  PLR api_gw:     {plr_api.mean():.1f}% (±{plr_api.std():.1f})")

# Grafici
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Confronto Baseline vs Aware-Net — Scenario S2",
             fontsize=13, fontweight='bold')

x = np.arange(len(lat_b))

axes[0].plot(x, lat_b,   'o-', color='tomato',    label='Baseline',      lw=2, ms=6)
axes[0].plot(x, lat_730, 's-', color='steelblue', label='AwareNet 730',  lw=2, ms=6)
axes[0].plot(x, lat_api, '^-', color='orange',    label='AwareNet api_gw', lw=2, ms=6)
axes[0].axhline(lat_b.mean(),   color='tomato',    ls='--', alpha=0.4)
axes[0].axhline(lat_730.mean(), color='steelblue', ls='--', alpha=0.4)
axes[0].set_title("Latenza E2E (ms)", fontweight='bold')
axes[0].set_xlabel("Run #"); axes[0].set_ylabel("ms")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(x, plr_b,   'o-', color='tomato',    label='Baseline',      lw=2, ms=6)
axes[1].plot(x, plr_730, 's-', color='steelblue', label='AwareNet 730',  lw=2, ms=6)
axes[1].plot(x, plr_api, '^-', color='orange',    label='AwareNet api_gw', lw=2, ms=6)
axes[1].axhline(plr_b.mean(),   color='tomato',    ls='--', alpha=0.4)
axes[1].axhline(plr_730.mean(), color='steelblue', ls='--', alpha=0.4)
axes[1].set_title("PLR ping (%)", fontweight='bold')
axes[1].set_xlabel("Run #"); axes[1].set_ylabel("%")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
out = f"{OUTPUT_DIR}confronto_baseline_awarenet.png"
plt.savefig(out, dpi=150)
print(f"\nGrafico salvato: {out}")
print("\nDone.")
