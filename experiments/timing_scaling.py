"""Verifikimi empirik i analizes se kompleksitetit: koha kundrejt madhesise se hyrjes.

Mat (dhe ruan ne results/tables/timing.json):
  A. koha e nje fitness-i kundrejt V (nyjet e grafit): UDP zyrtare dhe vleresuesi i shpejte,
     me zberthim ne komponente (SGP4, gjeometria, Dijkstra)          -> pritet ~V^2;
  B. koha e fitness-it kundrejt T (numri i epokave)                   -> pritet lineare;
  C. renditja jo-e-dominuar kundrejt N (popullata)                   -> pritet <= N^2;
  D. hypervolume 2D kundrejt n                                        -> pritet n log n;
  E. zgjedhja e nengrupit kundrejt n (k = 100): DP naive -> n^2; perca-dhe-sundo -> n log n;
  F. shtimi ne arkivin Pareto kundrejt madhesise se arkivit.

Ekzekutoje kur makina eshte e lire (matjet e kohes prishen nga ngarkesa paralele):
    python experiments/timing_scaling.py
"""
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygmo as pg  # noqa: E402

from qcc.fast_udp import FastUDP, _f1_kernel, _geometry_kernel  # noqa: E402
from qcc.pareto import ParetoArchive, _subset_dp, _subset_dp_fast, hv2d  # noqa: E402
from qcc.official import official_udp  # noqa: E402


def best_time(fn, reps):
    """Minimumi i `reps` matjeve (vleresuesi me i qendrueshem ndaj zhurmes se sistemit)."""
    b = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        b = min(b, time.perf_counter() - t)
    return b


def chrom(S1, P1, S2, P2):
    return [1.5, 0.001, 1.0, 0.3, 100.0, 2.8, 0.01, 1.1, 0.5, 100.0, S1, P1, 1, S2, P2, 1, 13, 21, 34, 55]


def slope(xs, ys):
    """Pjerresia e drejtezes ne shkalle log-log (eksponenti empirik)."""
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


if __name__ == "__main__":
    out = {}
    fast, off = FastUDP(), official_udp()
    fast.fitness(chrom(4, 2, 4, 2))  # ngrohja JIT

    # ---- A: koha vs V -------------------------------------------------------
    sizes = [(4, 2, 4, 2), (5, 3, 5, 3), (6, 4, 6, 4), (7, 5, 7, 5), (8, 6, 8, 6), (9, 7, 9, 7),
             (10, 8, 10, 8), (10, 9, 10, 9), (10, 10, 10, 10)]
    A = {"V": [], "official": [], "fast": [], "sgp4": [], "geometry": [], "dijkstra": []}
    for s in sizes:
        x = chrom(*s)
        V = s[0] * s[1] + s[2] * s[3] + 11
        pos = fast.positions(x)
        g = fast.geometry(x)
        A["V"].append(V)
        A["official"].append(best_time(lambda: off.fitness(x), 2))
        A["fast"].append(best_time(lambda: fast.fitness(x), 20))
        A["sgp4"].append(best_time(lambda: fast.positions(x), 20))
        A["geometry"].append(best_time(lambda: _geometry_kernel(pos, s[0] * s[1], 4, fast.LOS, fast.eps_z), 20))
        A["dijkstra"].append(best_time(lambda: _f1_kernel(g.w0, g.ex, g.kind, 100.0, 100.0, 7, 4), 20))
        print("A", V, {k: round(v[-1], 5) for k, v in A.items() if k != "V"}, flush=True)
    A["slopes"] = {k: slope(A["V"][3:], A[k][3:]) for k in ("official", "fast", "sgp4", "geometry", "dijkstra")}
    out["A"] = A

    # ---- B: koha vs T -------------------------------------------------------
    B = {"T": [], "fast": [], "official": []}
    x = chrom(6, 4, 6, 4)
    for T in (3, 6, 11, 21, 41, 81):
        fu = FastUDP(n_epochs=T)
        ou = copy.copy(off)  # e njejta UDP zyrtare, vetem rrjeta kohore e zgjatur
        ou.n_epochs, ou.jds, ou.frs = T, fu.jds, fu.frs
        ou.pos_m = fu.pos_m
        B["T"].append(T - 1)
        B["fast"].append(best_time(lambda: fu.fitness(x), 10))
        B["official"].append(best_time(lambda: ou.fitness(x), 1))
        print("B", T, B["fast"][-1], B["official"][-1], flush=True)
    B["slopes"] = {k: slope(B["T"], B[k]) for k in ("fast", "official")}
    out["B"] = B

    # ---- C: renditja jo-e-dominuar vs N ------------------------------------
    rng = np.random.default_rng(0)
    C = {"N": [], "random": [], "front": []}
    for N in (100, 200, 400, 800, 1600, 3200):
        P = rng.random((N, 2))
        # rasti me i keq per algoritmin O(M N^2): nje front i vetem (te gjitha jo-te-dominuara)
        t = np.sort(rng.random(N))
        Q = np.column_stack((t, 1 - t))
        C["N"].append(N)
        C["random"].append(best_time(lambda: pg.fast_non_dominated_sorting(P), 5))
        C["front"].append(best_time(lambda: pg.fast_non_dominated_sorting(Q), 5))
        print("C", N, C["random"][-1], C["front"][-1], flush=True)
    C["slopes"] = {k: slope(C["N"][1:], C[k][1:]) for k in ("random", "front")}
    out["C"] = C

    # ---- D: hypervolume 2D vs n --------------------------------------------
    D = {"n": [], "hv2d": [], "pygmo": []}
    for n in (1000, 4000, 16000, 64000, 256000):
        t = np.sort(rng.random(n))
        Q = np.column_stack((t * 1.2, (1 - t) * 1.4))
        Q = Q[rng.permutation(n)]
        D["n"].append(n)
        D["hv2d"].append(best_time(lambda: hv2d(Q), 3))
        D["pygmo"].append(best_time(lambda: pg.hypervolume(Q).compute([1.2, 1.4]), 3))
        print("D", n, D["hv2d"][-1], D["pygmo"][-1], flush=True)
    D["slopes"] = {k: slope(D["n"], D[k]) for k in ("hv2d", "pygmo")}
    out["D"] = D

    # ---- E: DP e nengrupit vs n (k = 100) ----------------------------------
    E = {"n": [], "dp": [], "dp_fast": []}
    _subset_dp(np.linspace(0, 1, 20), np.linspace(1, 0, 20), 5, 1.2, 1.4)
    _subset_dp_fast(np.linspace(0, 1, 20), np.linspace(1, 0, 20), 5, 1.2, 1.4)
    for n in (200, 400, 800, 1600, 3200):
        t = np.sort(rng.random(n))
        xs, ys = np.ascontiguousarray(t * 1.2), np.ascontiguousarray((1 - t) * 1.4)
        E["n"].append(n)
        E["dp"].append(best_time(lambda: _subset_dp(xs, ys, 100, 1.2, 1.4), 2))
        E["dp_fast"].append(best_time(lambda: _subset_dp_fast(xs, ys, 100, 1.2, 1.4), 5))
        print("E", n, E["dp"][-1], E["dp_fast"][-1], flush=True)
    E["slopes"] = {"dp": slope(E["n"], E["dp"]), "dp_fast": slope(E["n"], E["dp_fast"])}
    out["E"] = E

    # ---- F: shtimi ne arkiv vs madhesise se arkivit -------------------------
    Fm = {"n": [], "add": []}
    for n in (1000, 4000, 16000, 64000):
        t = np.sort(rng.random(n))
        arch = ParetoArchive()
        arch.f1, arch.f2, arch.X = list(t), list(1 - t), [None] * n
        q = rng.random((2000, 2))

        def probe():
            for a, b in q:  # shumica refuzohen (te dominuara) -> kerkim binar O(log n)
                arch.add(a, b + 0.01, [])
        Fm["n"].append(n)
        Fm["add"].append(best_time(probe, 3) / 2000)
        print("F", n, Fm["add"][-1], flush=True)
    out["F"] = Fm

    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "tables", "timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("pjerresite:", {k: v.get("slopes") for k, v in out.items()})
