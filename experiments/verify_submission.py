"""Verifikim i pavarur i results/submission.json me UDP-ne zyrtare te pandryshuar.

Lexon fajllin e dorezimit ashtu sic eshte (pa perdorur asnje kod tonin per vleresim), rivlereson
secilin vektor me `constellation_udp.fitness`, kontrollon formatin, kufijte dhe kufizimet, dhe
llogarit rezultatin me `combine_scores` zyrtare. Shkruan results/tables/submission_verification.json.

Perdorimi: python experiments/verify_submission.py [--procs 4]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def evaluate(x):
    from qcc.official import official_udp
    f = official_udp().fitness(x)
    return [float(v) for v in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    from qcc.official import official_score, official_udp
    sub = json.load(open(os.path.join(ROOT, "results", "submission.json")))
    entry = sub[0]
    xs = entry["decisionVector"]
    lb, ub = official_udp().get_bounds()
    fmt_ok = (isinstance(sub, list) and len(sub) == 1
              and entry["problem"] == "quantum-communications-constellations"
              and entry["challenge"] == "spoc-2-quantum-communications-constellations"
              and 1 <= len(xs) <= 100 and all(len(x) == 20 for x in xs))
    bounds_ok = all(lb[k] <= x[k] <= ub[k] for x in xs for k in range(20))
    ints_ok = all(float(x[k]).is_integer() for x in xs for k in range(10, 20))
    with mp.Pool(a.procs) as pool:
        F = pool.map(evaluate, xs)
    feasible = [f[2] <= 0 and f[3] <= 0 for f in F]
    score = official_score([f[:2] for f, ok in zip(F, feasible) if ok])
    out = {"n_vectors": len(xs), "format_ok": fmt_ok, "within_bounds": bounds_ok, "integers_ok": ints_ok,
           "n_feasible": int(sum(feasible)), "official_score": score, "hv_x10000": -score,
           "max_rover_constraint": max(f[2] for f in F), "max_sat_constraint": max(f[3] for f in F),
           "n_dominating_ref": int(sum(f[0] < 1.2 and f[1] < 1.4 for f in F))}
    with open(os.path.join(ROOT, "results", "tables", "submission_verification.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
