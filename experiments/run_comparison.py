"""Krahasimi i algoritmeve me buxhet te njejte dhe disa seed-e.

Perdorimi nga folderi kryesor:
    python experiments/run_comparison.py --budget 100000 --seeds 10 --procs 2

Cdo ekzekutim ruhet ne results/runs/<alg>_s<seed>.json.
Fajllat ekzistues kapercehen per te mundesuar rifillimin.

Per prova me buxhet tjeter perdoret nje folder tjeter permes --out.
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

ALGOS = ["random", "ws_greedy", "nsga2", "moead", "mhaco", "sms_emoa", "memetic"]


def get_runner(name):
    from qcc import baselines, memetic
    return {
        "random": baselines.run_random,
        "ws_greedy": baselines.run_ws_greedy,
        "nsga2": baselines.run_nsga2,
        "moead": baselines.run_moead,
        "mhaco": baselines.run_mhaco,
        "sms_emoa": baselines.run_sms_emoa,
        "memetic": memetic.run_memetic,
        # variante per akordim (perdoren vetem me seed-e te ndara nga ato te krahasimit)
        "memetic_rs": lambda ev, rng: memetic.run_memetic(ev, rng, resample_p=0.2),
        "memetic_p100": lambda ev, rng: memetic.run_memetic(ev, rng, pop_size=100),
        "memetic_rs4": lambda ev, rng: memetic.run_memetic(ev, rng, resample_p=0.4),
        "memetic_rs_p100": lambda ev, rng: memetic.run_memetic(ev, rng, resample_p=0.2, pop_size=100),
    }[name]


def run_one(args):
    name, seed, budget, out_dir = args
    path = os.path.join(out_dir, f"{name}_s{seed}.json")
    if os.path.exists(path):
        return name, seed, None
    from qcc.evaluator import Evaluator
    ev = Evaluator(budget)
    ev.fast.fitness([1.8, 0.0, 1.2, 0.0, 55.0, 2.3, 0.0, 1.2, 0.0, 15.0, 10, 2, 1, 10, 2, 1, 13, 21, 34, 55])
    ev.t0 = time.perf_counter()  # pas ngrohjes se JIT
    rng = np.random.default_rng(1000 + seed)
    extra = get_runner(name)(ev, rng)
    res = ev.result()
    res.update({"algo": name, "seed": seed, "budget": budget, "extra": extra})
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, path)
    return name, seed, res["hv_k"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=50000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--algos", nargs="+", default=ALGOS)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs"))
    ap.add_argument("--seed-start", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # seed-et jashte, algoritmet brenda: cdo "raund" i 12 proceseve perzien algoritmet
    jobs = [(n, s, a.budget, a.out) for s in range(a.seed_start, a.seed_start + a.seeds) for n in a.algos]
    t0 = time.time()
    with mp.Pool(a.procs) as pool:
        for name, seed, hv in pool.imap_unordered(run_one, jobs):
            if hv is not None:
                print(f"[{time.time() - t0:7.0f}s] {name:9s} seed={seed:2d} HV*1e4={hv * 1e4:8.1f}", flush=True)
    print("PERFUNDOI")
