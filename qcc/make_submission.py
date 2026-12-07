"""Krijon fajllin e dorezimit ne formatin zyrtar dhe e verifikon me UDP-ne zyrtare te pandryshuar.

Perdorimi: python -m qcc.make_submission [--archive results/final/archive.json]
Hapat:
  1. lexon arkivin, zgjedh <= 100 pika me HV maksimale (programim dinamik ekzakt ne 2D);
  2. rivlereson SECILEN pike me `constellation_udp.fitness` zyrtare (jo me vleresuesin e shpejte);
  3. kontrollon kufijte, tipin e plote te 10 variablave te fundit dhe kufizimet (<= 0);
  4. llogarit rezultatin me `combine_scores` zyrtare;
  5. shkruan results/submission.json me `submission_helper.create_submission` zyrtare.
"""
import argparse
import importlib.util
import json
import os

import numpy as np

from .pareto import hv2d, select_subset
from .official import OFFICIAL_DIR, ROOT, official_score, official_udp


def main():
    ap = argparse.ArgumentParser()
    default_archive = os.path.join(ROOT, "results", "final", "current_archive.json")
    if not os.path.exists(default_archive):
        default_archive = os.path.join(ROOT, "results", "final", "archive.json")
    ap.add_argument("--archive", default=default_archive)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission.json"))
    a = ap.parse_args()
    st = json.load(open(a.archive))
    F, X = np.array(st["F"]).reshape(-1, 2), st["X"]
    udp = official_udp()
    lb, ub = udp.get_bounds()

    # Rivleresim zyrtar i 100 pikave te zgjedhura nga DP
    _, cand = select_subset(F, 100)
    Fo, Xo = [], []
    for i in cand:
        x = [float(v) for v in X[i][:10]] + [int(round(v)) for v in X[i][10:]]
        assert all(lb[k] <= x[k] <= ub[k] for k in range(20)), "jashte kufijve"
        f = udp.fitness(x)
        if f[2] <= 0 and f[3] <= 0:
            Fo.append([float(f[0]), float(f[1])])
            Xo.append(x)
        else:
            print("  hidhet (jofizibile sipas UDP zyrtare):", f)
    Fo = np.array(Fo)
    dmax = float(np.max(np.abs(Fo - F[cand][:len(Fo)]))) if len(Fo) == len(cand) else float("nan")
    hv, sel = select_subset(Fo, 100)
    xs = [Xo[i] for i in sel]
    pts = [Fo[i].tolist() for i in sel]
    score = official_score(pts)

    spec = importlib.util.spec_from_file_location("submission_helper",
                                                  os.path.join(OFFICIAL_DIR, "submission_helper.py"))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.create_submission("spoc-2-quantum-communications-constellations",
                             "quantum-communications-constellations", xs, a.out,
                             "MA-SW", "Kerkim memetik me arkiv Pareto (FIEK, DAA)")
    report = {"n_points": len(xs), "hv_fast": hv2d(F[cand]), "hv_official_points": hv,
              "official_score": score, "max_abs_diff_fast_vs_official": dmax,
              "f1_range": [float(Fo[sel, 0].min()), float(Fo[sel, 0].max())],
              "f2_range": [float(Fo[sel, 1].min()), float(Fo[sel, 1].max())]}
    with open(os.path.join(ROOT, "results", "tables", "submission_check.json"), "w") as f:
        json.dump({"report": report, "F": pts}, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
