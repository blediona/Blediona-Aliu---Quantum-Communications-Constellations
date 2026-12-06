"""Peizazhi i objektivit f1: prerje nje-dimensionale pergjate a1 dhe i1.

Analizon a1 ne tri shkalle zmadhimi dhe i1 ne nje shkalle.
Cdo prerje permban 401 pika rreth nje zgjidhjeje te arkivit.

Minimumet lokale te vrojtuara pershkruajne keto prerje te mostruara;
nuk perbejne prove te pergjithshme per sjelljen e te gjitha metodave
te optimizimit.

Perdorimi:
    python experiments/landscape.py

Kerkohet results/final/archive.json ose nje rezultat memetic.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qcc.fast_udp import FastUDP  # noqa: E402

if __name__ == "__main__":
    fp = os.path.join(ROOT, "results", "final", "archive.json")
    if os.path.exists(fp):
        st = json.load(open(fp))
        F, X = np.array(st["F"]), st["X"]
    else:
        r = json.load(open(sorted(glob.glob(os.path.join(ROOT, "results", "runs", "memetic_s*.json")))[0]))
        F, X = np.array(r["front_F"]), r["front_X"]
    x0 = list(X[int(np.argmin(np.abs(F[:, 1] - 0.3)))])  # zgjidhja me f2 me te afert me 0.3
    u = FastUDP()
    f0 = u.fitness(x0)[0]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    stats = {}
    for ax, (k, half, name) in zip(axes, [(0, 5e-2, "a1 ± 5·10⁻²"), (0, 5e-5, "a1 ± 5·10⁻⁵"),
                                          (0, 5e-8, "a1 ± 5·10⁻⁸"), (2, 5e-3, "i1 ± 5·10⁻³ rad")]):
        d = np.linspace(-half, half, 401)
        ys = []
        for dv in d:
            x = list(x0)
            x[k] = min(max(x0[k] + dv, [1.06, 0, 0][k]), [1.8, 0, np.pi][k])
            ys.append(u.fitness(x)[0])
        ys = np.array(ys)
        n_min = int(np.sum((ys[1:-1] < ys[:-2]) & (ys[1:-1] < ys[2:])))
        stats[name] = {"local_minima": n_min, "min": float(ys.min()), "max": float(min(ys.max(), 1e3))}
        ax.plot(d, np.clip(ys, None, f0 + 0.25), color="#2a78d6", linewidth=1.2)
        ax.axvline(0, color="#52514e", linewidth=0.8, linestyle=":")
        ax.set_title(f"{name}: {n_min} minimume lokale", fontsize=10, loc="left")
        ax.set_xlabel("zhvendosja")
        ax.grid(color="#e4e3df")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("f1")
    fig.suptitle("Prerje 1D të f1 rreth një zgjidhjeje të frontit (401 pika secila)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "results", "figures", "landscape.png"), dpi=160)
    json.dump({"x0": x0, "f1_0": f0, "cuts": stats},
              open(os.path.join(ROOT, "results", "tables", "landscape.json"), "w"), indent=1)
    print(json.dumps(stats))
