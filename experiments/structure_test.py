"""Kerkimi strukturor me vleresim mbi disa faza orbitale.

Cdo strukture provohet ne K konfigurime fazash te rastit, me
perzgjedhje optimale te rovereve per secilin konfigurim.

Kriteri i krahasimit eshte kuantili 0.1 i vlerave te fundme te f1.
Strukturat me me pak se 80% vleresime te fundme penalizohen.
Kerkimi perdor perzgjedhje (mu + lambda).

Perdorimi:
    python experiments/structure_test.py --level 1.14 --minutes 15 --procs 8

Dalja:
    results/tables/structure_test_<level>.json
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
_W = {}
PHASE_DA = 5e-4     # mbulon disa periudha të fazës vjetore për të dy konstelacionet


def init_worker():
    from qcc.fast_udp import FastUDP
    from qcc.operators import Space
    f = FastUDP()
    f.fitness([1.8, 0.0, 1.2, 0.0, 55.0, 2.3, 0.0, 1.2, 0.0, 15.0, 10, 2, 1, 10, 2, 1, 13, 21, 34, 55])
    _W["fast"], _W["space"] = f, Space(f)


def phase_samples(args):
    """f1 (me roverë optimalë) për K faza të rastit të strukturës s; kthen edhe zgjidhjen më të mirë."""
    from qcc.rovers_exact import optimal_rovers
    s, K, seed = args
    fast, sp = _W["fast"], _W["space"]
    rng = np.random.default_rng(seed)
    vals, best = [], (np.inf, None)
    for _ in range(K):
        x = list(s)
        x[0] = min(1.8, x[0] + rng.uniform(0, PHASE_DA))
        x[5] = min(3.5, x[5] + rng.uniform(0, PHASE_DA))
        x[3], x[8] = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
        y, f1p = optimal_rovers(fast, x, sp.compat)
        if y is None:
            vals.append(np.nan)
            continue
        f = fast.fitness(y)
        v = f[0] if (f[2] <= 0 and f[3] <= 0) else np.nan
        vals.append(v)
        if v < best[0]:
            best = (v, y)
    return np.array(vals), best


def score(vals):
    vals = np.asarray(vals, dtype=float)
    v = vals[np.isfinite(vals)]
    if len(v) == 0 or len(v) < 0.8 * len(vals):
        return np.inf
    return float(np.quantile(v, 0.1))


def spf_options(n_max):
    """Të gjitha çiftet (S1,P1,S2,P2) me N1+N2 <= n_max dhe N1+N2 >= n_max - 6."""
    out = []
    for S1 in range(4, 11):
        for P1 in range(2, 11):
            for S2 in range(4, 11):
                for P2 in range(2, 11):
                    n = S1 * P1 + S2 * P2
                    if n_max - 6 <= n <= n_max:
                        out.append((S1, P1, S2, P2))
    return out


def random_struct(rng, opts):
    S1, P1, S2, P2 = opts[rng.integers(len(opts))]
    return [rng.uniform(1.06, 1.8 - PHASE_DA), rng.uniform(0, 0.02), rng.uniform(0, np.pi), 0.0, 1000.0,
            rng.uniform(2.0, 3.5 - PHASE_DA), rng.uniform(0, 0.1), rng.uniform(0, np.pi), 0.0, 1000.0,
            S1, P1, int(rng.integers(0, P1)), S2, P2, int(rng.integers(0, P2)), 0, 1, 2, 3]


def mutate(s, rng, opts):
    s = list(s)
    r = rng.random()
    if r < 0.25:
        S1, P1, S2, P2 = opts[rng.integers(len(opts))]
        s[10], s[11], s[13], s[14] = S1, P1, S2, P2
        s[12], s[15] = int(rng.integers(0, P1)), int(rng.integers(0, P2))
    elif r < 0.35:
        k = rng.choice([12, 15])
        s[k] = int(rng.integers(0, s[k - 1]))
    else:
        for k, sd, lo, hi in ((0, .04, 1.06, 1.8 - PHASE_DA), (1, .004, 0, .02), (2, .12, 0, np.pi),
                              (5, .08, 2.0, 3.5 - PHASE_DA), (6, .02, 0, .1), (7, .12, 0, np.pi)):
            if rng.random() < 0.5:
                s[k] = float(np.clip(s[k] + sd * rng.standard_normal(), lo, hi))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--K", type=int, default=24)
    a = ap.parse_args()
    rng = np.random.default_rng(int(a.level * 1000))
    n_max = int(round(a.level * 100))
    opts = spf_options(n_max)
    sub = json.load(open(os.path.join(ROOT, "results", "submission.json")))[0]["decisionVector"]
    chk = json.load(open(os.path.join(ROOT, "results", "tables", "submission_check.json")))["F"]
    # struktura referuese: pika e frontit me f2 <= level më afër saj
    cand = [i for i in range(len(chk)) if chk[i][1] <= a.level + 1e-9]
    ri = max(cand, key=lambda i: chk[i][1])
    ref = list(sub[ri])
    ref_f1 = chk[ri][0]
    ref_struct = list(ref)
    ref_struct[0] = ref[0] - PHASE_DA / 2
    ref_struct[5] = ref[5] - PHASE_DA / 2
    with mp.Pool(a.procs, initializer=init_worker) as pool:
        t0 = time.time()
        ref_vals = np.concatenate([r[0] for r in pool.map(phase_samples, [(ref_struct, 12, 900 + p) for p in range(a.procs)])])
        ref_score = score(ref_vals)
        print(f"Niveli f2 <= {a.level}: struktura referuese (pika e frontit f1 = {ref_f1:.5f}, f2 = {chk[ri][1]:.3f}, "
              f"S×P = {ref[10]}×{ref[11]} + {ref[13]}×{ref[14]}): q10 = {ref_score:.5f}, mediana = {np.nanmedian(ref_vals):.5f}, "
              f"min = {np.nanmin(ref_vals):.5f} ({len(ref_vals)} faza)", flush=True)
        pop = [ref_struct] + [mutate(ref_struct, rng, opts) for _ in range(5)] + [random_struct(rng, opts) for _ in range(10)]
        res = pool.map(phase_samples, [(s, a.K, int(rng.integers(1 << 30))) for s in pop])
        P = sorted([(score(r[0]), s, r[1]) for s, r in zip(pop, res)], key=lambda t: t[0])[:8]
        gen, n_struct = 0, len(pop)
        while time.time() - t0 < a.minutes * 60:
            gen += 1
            kids = [mutate(P[min(int(rng.exponential(2.5)), len(P) - 1)][1], rng, opts) if rng.random() < 0.85
                    else random_struct(rng, opts) for _ in range(a.procs)]
            res = pool.map(phase_samples, [(s, a.K, int(rng.integers(1 << 30))) for s in kids])
            n_struct += len(kids)
            P = sorted(P + [(score(r[0]), s, r[1]) for s, r in zip(kids, res)], key=lambda t: t[0])[:8]
            if gen % 25 == 0:
                print(f"  gjenerata {gen}: {n_struct} struktura, q10 më e mirë {P[0][0]:.5f} "
                      f"(S×P = {P[0][1][10]}×{P[0][1][11]} + {P[0][1][13]}×{P[0][1][14]}, a1 = {P[0][1][0]:.3f}, "
                      f"i1 = {np.degrees(P[0][1][2]):.0f}°, a2 = {P[0][1][5]:.3f}, i2 = {np.degrees(P[0][1][7]):.0f}°)", flush=True)
        # Rivleresimi i 4 strukturave me te mira me 12 * procs faza te reja.
        top = []
        for sc, s, b in P[:4]:
            r = pool.map(phase_samples, [(s, 12, int(rng.integers(1 << 30))) for _ in range(a.procs)])
            v = np.concatenate([q[0] for q in r])
            bb = min([q[1] for q in r] + [b], key=lambda t: t[0])
            top.append({"struct": s, "q10": score(v), "median": float(np.nanmedian(v)), "min": float(np.nanmin(v)),
                        "best_f1": float(bb[0]), "best_x": bb[1]})
        top.sort(key=lambda t: t["q10"])
    out = {"level": a.level, "ref": {"f1_front": ref_f1, "q10": ref_score, "median": float(np.nanmedian(ref_vals)),
                                     "min": float(np.nanmin(ref_vals)), "x": ref}, "top": top, "structures": n_struct,
           "minutes": (time.time() - t0) / 60}
    with open(os.path.join(ROOT, "results", "tables", f"structure_test_{a.level}.json"), "w") as fh:
        json.dump(out, fh)
    print(f"Pas {n_struct} strukturave ({out['minutes']:.1f} min). Referenca: q10 {ref_score:.5f}, mediana {np.nanmedian(ref_vals):.5f}")
    for t in top:
        s = t["struct"]
        print(f"  S×P = {s[10]}×{s[11]} + {s[13]}×{s[14]}  a1 = {s[0]:.3f} i1 = {np.degrees(s[2]):.0f}°  a2 = {s[5]:.3f} "
              f"i2 = {np.degrees(s[7]):.0f}°: q10 {t['q10']:.5f}, mediana {t['median']:.5f}, min {t['min']:.5f}")


if __name__ == "__main__":
    main()
