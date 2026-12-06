"""Kerkimi perfundimtar i MA-SW me ishuj paralele dhe migrim sinkron.

Cdo ishull ekzekuton MA-SW duke perdorur pika nga arkivi i bashkuar
i raundit paraprak. Pas perfundimit te nje raundi, arkivi ruhet ne
results/final/archive.json.

Nje ekzekutim i ri ngarkon arkivin ekzistues dhe vazhdon me raundin
pasues. Puna e nje raundi te paperfunduar nuk ruhet.

Perdorimi:
    python experiments/run_final.py --minutes 75 --procs 12 --round-evals 150000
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
OUT = os.path.join(ROOT, "results", "final")
EXAMPLE = [1.8, 0.0, 1.2, 0.0, 55.0, 2.3, 0.0, 1.2, 0.0, 15.0, 10, 2, 1, 10, 2, 1, 13, 21, 34, 55]


def island(args):
    seed, budget, seeds = args
    from qcc.evaluator import Evaluator
    from qcc.memetic import run_memetic
    ev = Evaluator(budget + len(seeds), log_every=10 ** 9)
    ev.fast.fitness(EXAMPLE)
    rng = np.random.default_rng(seed)
    run_memetic(ev, rng, seeds=seeds)
    A = ev.archive
    box = A.in_box()
    return [A.f1[i] for i in box], [A.f2[i] for i in box], [A.X[i] for i in box], ev.n


def merge(F, X):
    """Bashkon pikat ne nje front jo-te-dominuar."""
    from qcc.pareto import nondominated_sorted
    F = np.asarray(F).reshape(-1, 2)
    idx = nondominated_sorted(F)
    return F[idx], [X[i] for i in idx]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--round-evals", type=int, default=150000)
    ap.add_argument("--n-migrants", type=int, default=300)
    a = ap.parse_args()
    from qcc.pareto import hv2d, select_subset
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "archive.json")
    state = {"round": 0, "F": [], "X": [], "log": [], "total_evals": 0}
    if os.path.exists(path):
        state = json.load(open(path))
    F, X = np.array(state["F"]).reshape(-1, 2), state["X"]
    t0 = time.time()
    with mp.Pool(a.procs) as pool:
        while time.time() - t0 < a.minutes * 60:
            rnd = state["round"]
            # migrimi: secili ishull merr nengrupin me HV maksimale (DP) te arkivit te bashkuar
            migrants = []
            if len(X):
                _, sel = select_subset(F, a.n_migrants)
                migrants = [X[i] for i in sel]
            jobs = [(10 ** 6 + 1000 * rnd + p, a.round_evals, migrants) for p in range(a.procs)]
            allF, allX = [f for f in F.tolist()], list(X)
            for f1, f2, xs, n in pool.imap_unordered(island, jobs):
                allF += [[u, v] for u, v in zip(f1, f2)]
                allX += xs
                state["total_evals"] += n
            F, X = merge(allF, allX)
            hv_all = hv2d(F)
            hv100, _ = select_subset(F, 100)
            state.update({"round": rnd + 1, "F": F.tolist(), "X": X})
            state["log"].append({"round": rnd + 1, "evals": state["total_evals"], "hv_archive": hv_all,
                                 "hv100": hv100, "n": len(X), "minutes": (time.time() - t0) / 60})
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(state, f)
            os.replace(tmp, path)
            print(f"raundi {rnd + 1}: evals={state['total_evals']:,} |A|={len(X)} "
                  f"HV(arkiv)*1e4={hv_all * 1e4:.1f} HV(100)*1e4={hv100 * 1e4:.1f} "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    print("PERFUNDOI")
