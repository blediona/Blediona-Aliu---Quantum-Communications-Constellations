"""Permiresimi shtese i frontit Pareto me raunde.

Modalitetet:
    masw: ishuj MA-SW me migrim nga arkivi.
    mix: CMA-ES, levizje strukturore, perzgjedhje optimale
         e rovereve dhe kerkim mbi eta.

Ekzekutimi vazhdon nga results/refinement/archive.json kur ekziston;
perndryshe fillon nga results/final/archive.json.

Arkivi ruhet pas cdo raundi. Nderprerja mund te humbe punen
e raundit ne vazhdim. Afatet kohore jane orientuese, sepse disa
operacione perfundojne para kontrollit pasues te kohes.

Perdorimi:
    python experiments/run_refinement.py --hours 2 --procs 8 --round-min 30

Daljet:
    results/refinement/archive.json
    results/refinement/best100.json
    results/refinement/log.txt

Rezultatet shtese nuk e perditesojne automatikisht fajllin
results/submission.json.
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
OUT = os.path.join(ROOT, "results", "refinement")
ORB = [0, 1, 2, 3, 5, 6, 7, 8]
METHODS = ("cma", "struct", "eta", "rover", "sstruct", "masw")

_W = {}   # gjendja e procesit punëtor


def init_worker():
    from qcc.fast_udp import FastUDP
    from qcc.operators import Space
    f = FastUDP()
    f.fitness([1.8, 0.0, 1.2, 0.0, 55.0, 2.3, 0.0, 1.2, 0.0, 15.0, 10, 2, 1, 10, 2, 1, 13, 21, 34, 55])  # JIT
    _W["fast"], _W["space"] = f, Space(f)


def worker_round(args):
    """Punon me detyra deri në afatin e raundit; kthen pikat jo-të-dominuara sipas metodës."""
    import cma
    from qcc.pareto import ParetoArchive
    from qcc.operators import LB, UB
    from qcc.rovers_exact import optimal_rovers
    seed, deadline, cands, weights, mode = args
    rng = np.random.default_rng(seed)
    fast, sp = _W["fast"], _W["space"]
    arch = {m: ParetoArchive() for m in METHODS}
    n_eval = [0]
    lo, hi = LB[ORB], UB[ORB]

    def ev(x, method):
        n_eval[0] += 1
        f = fast.fitness(x)
        if f[2] <= 0 and f[3] <= 0:
            arch[method].add(float(f[0]), float(f[1]), [float(v) for v in x])
            return f[0]
        return 10.0 + max(f[2], 0) / 3000 + max(f[3], 0) / 50

    def cma_opt(x0, budget, method):
        """CMA-ES mbi 8 variablat orbitale (të normalizuara), me rinisje dhe hap fillestar log-uniform."""
        best_x, best_f = list(x0), ev(list(x0), method)
        used = 0
        while used < budget and time.time() < deadline:
            z0 = (np.array([best_x[k] for k in ORB]) - lo) / (hi - lo)
            sigma = 10 ** rng.uniform(-7, -2.5)
            es = cma.CMAEvolutionStrategy(z0, sigma, {"bounds": [0, 1], "verbose": -9, "seed": int(rng.integers(1, 2**31)),
                                                      "maxfevals": min(budget - used, 1500), "tolx": 1e-13, "tolfun": 1e-12})
            while not es.stop() and time.time() < deadline:
                Z = es.ask()
                vals = []
                for z in Z:
                    x = list(best_x)
                    for j, k in enumerate(ORB):
                        x[k] = float(lo[j] + z[j] * (hi[j] - lo[j]))
                    v = ev(x, method)
                    vals.append(v)
                    if v < best_f:
                        best_f, best_x = v, x
                es.tell(Z, vals)
            used += es.result.evaluations
        return best_x, best_f

    def eta_sweep(x):
        """Fshirje e dendur e (η1, η2) mbi gjeometrinë e cache-uar (vetëm Dijkstra për çdo provë)."""
        g = fast.geometry(x)
        if g is None:
            return
        grid = np.exp(np.linspace(0, np.log(1000), 18))
        for e1 in grid:
            for e2 in grid:
                n_eval[0] += 1
                f = fast.fitness_from_geometry(g, e1, e2, count=False)
                if f[2] <= 0 and f[3] <= 0:
                    y = list(x)
                    y[4], y[9] = float(e1), float(e2)
                    arch["eta"].add(float(f[0]), float(f[1]), y)

    def phase_eval(s, K):
        """K faza të rastit të strukturës s, me roverë optimalë; çdo vlerësim fizibël hyn në arkiv."""
        from experiments.structure_test import PHASE_DA
        vals, best = [], (np.inf, None)
        for _ in range(K):
            x = list(s)
            x[0] = min(1.8, x[0] + rng.uniform(0, PHASE_DA))
            x[5] = min(3.5, x[5] + rng.uniform(0, PHASE_DA))
            x[3], x[8] = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            y, _ = optimal_rovers(fast, x, sp.compat)
            if y is None:
                vals.append(np.nan)
                continue
            v = ev(y, "sstruct")
            vals.append(v if v < 10 else np.nan)
            if v < best[0]:
                best = (v, y)
        return np.array(vals), best

    def struct_search(x0, minutes):
        """Kërkim (mu + lambda) i strukturës me objektivin q10 mbi fazat (experiments/structure_test.py),
        pastaj CMA-ES mbi fazat e strukturës më të mirë."""
        from experiments.structure_test import mutate, random_struct, score, spf_options
        n_max = int(round(fast.fitness(x0)[1] * 100))
        opts = spf_options(n_max)
        if not opts:
            return None
        start = list(x0)
        start[4] = start[9] = 1000.0
        t_stop = min(deadline - 20, time.time() + minutes * 60)
        pop = [start] + [mutate(start, rng, opts) for _ in range(3)] + [random_struct(rng, opts) for _ in range(4)]
        P = []
        for st in pop:
            v, b = phase_eval(st, 16)
            P.append((score(v), st, b))
        P.sort(key=lambda t: t[0])
        while time.time() < t_stop:
            par = P[min(int(rng.exponential(2.0)), len(P) - 1)][1]
            kid = mutate(par, rng, opts) if rng.random() < 0.85 else random_struct(rng, opts)
            v, b = phase_eval(kid, 16)
            P = sorted(P + [(score(v), kid, b)], key=lambda t: t[0])[:6]
        return P[0][2][1]

    if mode == "masw":
        # Ishull i MA-SW: kerkim i plote memetik deri ne afatin e raundit, i mbjelle me kandidatet e arkivit
        # (migrimi). E njejta skeme si experiments/run_final.py, por me afat kohor ne vend te buxhetit.
        from qcc.evaluator import Evaluator
        from qcc.memetic import run_memetic

        class TimedEvaluator(Evaluator):
            @property
            def exhausted(self):
                return time.time() >= deadline - 5

        tev = TimedEvaluator(10 ** 12, log_every=10 ** 9, fast=fast)
        run_memetic(tev, rng, seeds=cands)
        r = tev.archive.in_box()
        out = {m: [] for m in METHODS}
        out["masw"] = [[tev.archive.f1[i], tev.archive.f2[i], tev.archive.X[i]] for i in r]
        return out, tev.n

    p = np.asarray(weights) / np.sum(weights)
    while time.time() < deadline - 5:
        x0 = list(cands[rng.choice(len(cands), p=p)])
        if rng.random() < 0.5 and x0[4] >= 999 and x0[9] >= 999:   # kërkim strukture (vetëm në pjesën e sheshtë, η = 1000)
            xb = struct_search(x0, 6)
            if xb is None:
                continue
            xb, _ = cma_opt(xb, 2500, "sstruct")
        elif rng.random() < 0.3:                         # lëvizje strukturore: S±1, P±1, F e re
            x0 = sp.repair(sp.mutate_struct(np.array(x0, dtype=float), rng)).tolist()
            x0[10:20] = [int(v) for v in x0[10:20]]
            y, _ = optimal_rovers(fast, x0, sp.compat)
            if y is None:
                continue
            ev(y, "struct")
            xb, _ = cma_opt(y, 600, "struct")
        else:
            xb, _ = cma_opt(x0, 2500, "cma")
        y, _ = optimal_rovers(fast, xb, sp.compat)    # roverët ekzaktë mbi gjeometrinë më të mirë
        if y is not None and list(y[16:20]) != list(xb[16:20]):
            ev(y, "rover")
            xb = y
        if time.time() < deadline - 3:
            eta_sweep(xb)
    out = {}
    for m, a in arch.items():
        r = a.in_box()
        out[m] = [[a.f1[i], a.f2[i], a.X[i]] for i in r]
    return out, n_eval[0]


def merge(F, X, newF, newX):
    from qcc.pareto import nondominated_sorted
    F2 = np.vstack((F, np.asarray(newF).reshape(-1, 2))) if len(newF) else F
    X2 = list(X) + list(newX)
    idx = nondominated_sorted(F2)
    return F2[idx], [X2[i] for i in idx]


def main():
    from qcc.pareto import hv2d, select_subset
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--round-min", type=float, default=60.0)
    ap.add_argument("--n-cands", type=int, default=300)
    ap.add_argument("--max-archive", type=int, default=60000)
    ap.add_argument("--mode", choices=["masw", "mix"], default="masw",
                    help="masw: ishuj te MA-SW (metoda me fitimin me te madh ne teste); "
                         "mix: CMA-ES ne nivele, eta e dendur, levizje strukturore, kerkim strukture")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path, logp = os.path.join(OUT, "archive.json"), os.path.join(OUT, "log.txt")
    if os.path.exists(path):
        st = json.load(open(path))
        print(f"Vazhdon nga arkivi i ruajtur: raundi {st['round']}, {len(st['X'])} pika.", flush=True)
    else:
        src = json.load(open(os.path.join(ROOT, "results", "final", "archive.json")))
        st = {"round": 0, "F": src["F"], "X": src["X"], "evals": 0, "log": []}
        print(f"Fillon nga arkivi final: {len(st['X'])} pika.", flush=True)
    F, X = np.array(st["F"]).reshape(-1, 2), st["X"]

    def log(line):
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    if st["round"] == 0 and not st["log"]:
        log(f"[{time.strftime('%Y-%m-%d %H:%M')}] FILLIMI  HV(arkivi)={hv2d(F) * 1e4:.2f}  HV(100)={select_subset(F, 100)[0] * 1e4:.2f}  "
            f"synimi=6466.65")
    t_end = time.time() + a.hours * 3600
    with mp.Pool(a.procs, initializer=init_worker) as pool:
        while time.time() < t_end - 60:
            rnd = st["round"] + 1
            t0 = time.time()
            deadline = min(t_end, t0 + a.round_min * 60)
            hv_old, hv100_old = hv2d(F), select_subset(F, 100)[0]
            # kandidatët: nëngrupi me HV maksimale; pesha = gjerësia e shkallës në f2 (sa HV fiton ulja e f1 aty)
            _, sel = select_subset(F, a.n_cands)
            cF = F[sel]
            o = np.argsort(cF[:, 1])
            w = (np.append(cF[o][1:, 1], 1.4) - cF[o][:, 1])
            cands = [X[sel[i]] for i in o]
            jobs = [(10 ** 7 + 1000 * rnd + p, deadline, cands, (w + 1e-4).tolist(), a.mode) for p in range(a.procs)]
            res = pool.map(worker_round, jobs)
            n_ev = sum(r[1] for r in res)
            gains, allF, allX = {}, [], []
            for m in METHODS:
                mF = [[q[0], q[1]] for r in res for q in r[0][m]]
                mX = [q[2] for r in res for q in r[0][m]]
                gains[m] = (hv2d(np.vstack((F, np.array(mF)))) - hv_old) * 1e4 if mF else 0.0
                allF += mF
                allX += mX
            F, X = merge(F, X, allF, allX)
            if len(X) > a.max_archive:   # kufiri i memories: ruhen 3000 pikat me HV maksimale (DP ekzakt)
                _, keep = select_subset(F, 3000)
                keep = np.sort(keep)
                F, X = F[keep], [X[i] for i in keep]
            hv, hv100 = hv2d(F), select_subset(F, 100)[0]
            st.update({"round": rnd, "F": F.tolist(), "X": X, "evals": st["evals"] + n_ev})
            st["log"].append({"round": rnd, "time": time.strftime("%Y-%m-%d %H:%M"), "minutes": (time.time() - t0) / 60,
                              "evals": n_ev, "hv": hv * 1e4, "hv100": hv100 * 1e4, "gains": gains, "n": len(X)})
            tmp = path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(st, fh)
            os.replace(tmp, path)
            _, s100 = select_subset(F, 100)
            with open(os.path.join(OUT, "best100.json"), "w") as fh:
                json.dump({"hv100": hv100 * 1e4, "X": [X[i] for i in s100], "F": F[s100].tolist()}, fh)
            g = ", ".join(f"{m} +{v:.2f}" for m, v in gains.items() if v > 0 or m in (("masw",) if a.mode == "masw" else METHODS[:5]))
            log(f"[{time.strftime('%Y-%m-%d %H:%M')}] raundi {rnd} ({a.mode})  {(time.time() - t0) / 60:.1f} min  vlerësime={n_ev:,}  "
                f"HV(arkivi)={hv * 1e4:.2f} ({(hv - hv_old) * 1e4:+.2f})  HV(100)={hv100 * 1e4:.2f} ({(hv100 - hv100_old) * 1e4:+.2f})  "
                f"pika={len(X)}  fitimi sipas metodës: {g}")
    log(f"[{time.strftime('%Y-%m-%d %H:%M')}] PERFUNDOI pas {st['round']} raundesh.")


if __name__ == "__main__":
    main()
