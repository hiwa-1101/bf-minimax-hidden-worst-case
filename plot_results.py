import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
R = json.load(open(path))
raw = R["raw"]
deltas = sorted(raw, key=float)
methods = [m for m in raw[deltas[0]] if not m.startswith("_") and m != "HF-only"]
colors = ["#9aa0a6", "#c58af9", "#f28b82", "#fbbc04", "#78d9ec", "#1a73e8"]

fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(deltas))
w = 0.8 / len(methods)
for k, m in enumerate(methods):
    meds = [np.median(raw[d][m]) for d in deltas]
    q1 = [np.percentile(raw[d][m], 25) for d in deltas]
    q3 = [np.percentile(raw[d][m], 75) for d in deltas]
    pos = x - 0.4 + w / 2 + k * w
    ax.bar(pos, meds, w, color=colors[k % len(colors)], label=m)
    ax.errorbar(pos, meds, yerr=[np.subtract(meds, q1), np.subtract(q3, meds)],
                fmt="none", ecolor="#333", lw=0.8, capsize=2)
ax.set_xticks(x)
ax.set_xticklabels([f"δ = {d}" for d in deltas])
ax.set_yscale("log")
ax.set_ylabel("Regret  F_HF(x) − F*  (median, IQR; log)")
ax.set_xlabel("LF worst-case displacement δ  (0 = value-only bias)")
ax.set_title("Bi-fidelity min-max feasibility (d=5, budget=3000 HF-eq., 30 runs)")
ax.legend(fontsize=8, ncol=2, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("feasibility_regret.png", dpi=160)
print("saved feasibility_regret.png")
