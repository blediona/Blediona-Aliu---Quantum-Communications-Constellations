"""Krahason qcc/fast_udp.py me vleresuesin zyrtar.

Perdorimi nga folderi kryesor:
    python experiments/verify_fast_udp.py --n 100 --procs 2

Shkruan results/tables/verify_fast_udp.json me diferencat dhe kohet.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def random_x(rng, lb, ub):
    x = [rng.uniform(lb[i], ub[i]) for i in range(10)]
    x += [int(rng.integers(lb[i], ub[i] + 1)) for i in range(10, 20)]
    return x


def edge_cases(lb, ub):
    """Raste kufitare: kufijte e poshtem/eperm, shembulli zyrtar, rovere te dyfishuar, eta ekstreme."""
    ex = [1.8, 0.0, 1.2, 0.0, 55.0] + [2.3, 0.0, 1.2, 0.0, 15.0] + [10, 2, 1] + [10, 2, 1] + [13, 21, 34, 55]
    cases = [ex, list(lb[:16]) + [0, 1, 2, 3], list(ub[:16]) + [96, 97, 98, 99]]
    c = list(ex); c[16:20] = [5, 5, 7, 9]; cases.append(c)          # rover i dyfishuar
    c = list(ex); c[4], c[9] = 1000.0, 1000.0; cases.append(c)      # eta maksimale
    c = list(ex); c[4], c[9] = 1.0, 1.0; cases.append(c)            # eta minimale
    c = list(ex); c[0], c[5] = 1.06, 2.0; c[2], c[7] = 0.0, np.pi; cases.append(c)  # orbita ekuatoriale
    c = list(ex); c[10:16] = [10, 10, 9, 10, 10, 9]; cases.append(c)  # V maksimale = 211
    return cases


def worker(args):
    seed, n = args
    from qcc.fast_udp import FastUDP
    from qcc.official import official_udp
    off, fast = official_udp(), FastUDP()
    lb, ub = off.get_bounds()
    rng = np.random.default_rng(seed)
    xs = edge_cases(lb, ub) if seed == 0 else []
    xs += [random_x(rng, lb, ub) for _ in range(n)]
    fast.fitness(xs[0])  # ngrohja e numba-s (kompajlimi JIT)
    out = []
    for x in xs:
        t = time.perf_counter(); fo = off.fitness(x); to = time.perf_counter() - t
        t = time.perf_counter(); ff = fast.fitness(x); tf = time.perf_counter() - t
        V = int(x[10]) * int(x[11]) + int(x[13]) * int(x[14]) + 11
        out.append((V, to, tf, [float(v) for v in fo], [float(v) for v in ff]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    per = int(np.ceil(a.n / a.procs))
    with mp.Pool(a.procs) as pool:
        res = [r for chunk in pool.map(worker, [(s, per) for s in range(a.procs)]) for r in chunk]
    V = np.array([r[0] for r in res])
    to = np.array([r[1] for r in res]); tf = np.array([r[2] for r in res])
    fo = np.array([r[3] for r in res]); ff = np.array([r[4] for r in res])
    absd = np.abs(fo - ff)
    reld = absd / np.maximum(1.0, np.abs(fo))
    summary = {
        "n": len(res),
        "max_abs_diff_per_output": absd.max(axis=0).tolist(),
        "max_rel_diff_per_output": reld.max(axis=0).tolist(),
        "official_mean_s": float(to.mean()), "official_max_s": float(to.max()),
        "fast_mean_s": float(tf.mean()), "fast_max_s": float(tf.max()),
        "speedup_mean": float(to.mean() / tf.mean()),
        "V": V.tolist(), "t_official": to.tolist(), "t_fast": tf.tolist(),
    }
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "tables", "verify_fast_udp.json"), "w") as f:
        json.dump(summary, f)
    print({k: v for k, v in summary.items() if k not in ("V", "t_official", "t_fast")})
    worst = int(np.argmax(reld.max(axis=1)))
    print("rasti me i keq:", fo[worst], ff[worst])
    print("EKUIVALENT" if reld.max() < 1e-9 else "KUJDES: DIFERENCE")
