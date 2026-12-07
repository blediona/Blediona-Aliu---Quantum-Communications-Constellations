"""Nderton report/dashboard.html: nje fajll i vetem HTML qe punon pa internet.

Te gjitha llogaritjet e renda behen ketu (pozitat e sateliteve per 100 zgjidhjet x 10 epoka,
elementet e orbitave, rruget me te shkurtra, statistikat, prerjet e peizazhit); browser-i vetem
vizaton. Biblioteka Plotly (tools/vendor/plotly.min.js) dhe te dhenat (JSON) futen brenda fajllit.

Perdorimi: python experiments/build_dashboard.py
Kerkon:     results/submission.json, results/tables/*.json, results/runs/*.json, results/final/archive.json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sgp4.api import WGS72, Satrec, SatrecArray

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pykep as pk  # noqa: E402

from qcc.fast_udp import FastUDP  # noqa: E402
from qcc.pareto import hv2d, nondominated_sorted, select_subset  # noqa: E402
from qcc.official import load_official_module  # noqa: E402

TAB = os.path.join(ROOT, "results", "tables")
MU = 398600.8  # km^3/s^2 (WGS72), per elementet oskuluese te orbitave
ORDER = ["memetic", "nsga2", "sms_emoa", "ws_greedy", "moead", "mhaco", "random"]
LABEL = {"memetic": "MA-SW (yni)", "nsga2": "NSGA-II", "sms_emoa": "SMS-EMOA", "moead": "MOEA/D",
         "mhaco": "MHACO", "ws_greedy": "Shuma e peshuar + greedy", "random": "Random search"}


def load(name):
    return json.load(open(os.path.join(TAB, name), encoding="utf-8"))


def walker_state(fast, S, P, F, a, e, incl, w):
    """Pozitat dhe shpejtesite (S*P, T, 3) -- te njejtat thirrje SGP4 si ne UDP."""
    mean_motion = np.sqrt(pk.MU_EARTH / a ** 3 / pk.EARTH_RADIUS ** 3)
    sats = []
    for i in range(P):
        for j in range(S):
            s = Satrec()
            s.sgp4init(WGS72, 'i', j + i * S, fast._sgp4_epoch, 0.0, 0.0, 0.0, e, w, incl,
                       2 * np.pi / P / S * F * i + 2. * np.pi / S * j, mean_motion * 60, 2. * np.pi / P * i)
            sats.append(s)
    err, r, v = SatrecArray(sats).sgp4(fast.jds, fast.frs)
    assert np.all(err == 0)
    return r, v


def orbit_elements(r, v):
    """Elementet oskuluese te nje orbite nga (r, v): [a, e, Px, Py, Pz, Qx, Qy, Qz].
    Browser-i vizaton elipsen  r(nu) = a(1-e^2)/(1+e cos nu) * (cos nu * P + sin nu * Q)."""
    rn, v2 = np.linalg.norm(r), v @ v
    h = np.cross(r, v)
    evec = np.cross(v, h) / MU - r / rn
    e = np.linalg.norm(evec)
    a = 1.0 / (2.0 / rn - v2 / MU)
    Pv = evec / e if e > 1e-8 else r / rn
    Qv = np.cross(h / np.linalg.norm(h), Pv)
    return [round(float(a), 1), round(float(e), 5)] + [round(float(c), 5) for c in Pv] + [round(float(c), 5) for c in Qv]


def build_point(fast, x, f_official):
    """Te gjitha te dhenat e vizualizimit per nje zgjidhje: pozitat, orbitat dhe rruget per 10 epokat."""
    S1, P1, F1, S2, P2, F2 = (int(v) for v in x[10:16])
    r1, v1 = walker_state(fast, S1, P1, F1, x[0], x[1], x[2], x[3])
    r2, v2 = walker_state(fast, S2, P2, F2, x[5], x[6], x[7], x[8])
    rov = [int(v) for v in x[16:20]]
    pos = np.concatenate((r1, r2, fast.pos_m, fast.rover_pos[rov]))
    n1, n2 = S1 * P1, S2 * P2
    V = n1 + n2 + 11
    g = fast.geometry(x)
    le = {1: np.log(x[4]), 2: np.log(x[9])}
    epochs, f1_sum = [], 0.0
    for t in range(fast.n_epochs - 1):
        ep = t + 1
        kind = g.kind[t]
        W = g.w0[t] - np.where(kind == 1, le[1], le[2])
        W = np.where(W < 0, 1e3, W) + g.ex[t]
        W = np.where(kind > 0, W, 0.0)
        rovers = list(range(V - 4, V))
        dist, pred = dijkstra(csr_matrix(W), directed=False, indices=rovers, return_predecessors=True)
        paths, costs = [], []
        for m in range(V - 11, V - 4):
            for ri, rnode in enumerate(rovers):
                d = dist[ri, m]
                if np.isfinite(d):
                    p, node = [m], m
                    while node != rnode:
                        node = int(pred[ri, node])
                        p.append(node)
                    paths.append(p)
                    costs.append(round(float(d), 2))
                else:
                    paths.append([])
                    costs.append(None)
        ep_cost = sum(c if c is not None else 1e4 for c in
                      [float(dist[ri, m]) if np.isfinite(dist[ri, m]) else None
                       for m in range(V - 11, V - 4) for ri in range(4)]) / 28.0
        f1_sum += ep_cost
        orb = [orbit_elements(r1[i * S1, ep], v1[i * S1, ep]) for i in range(P1)] + \
              [orbit_elements(r2[i * S2, ep], v2[i * S2, ep]) for i in range(P2)]
        epochs.append({"pos": np.rint(pos[:, ep, :]).astype(int).tolist(), "orb": orb, "paths": paths,
                       "costs": costs, "f1": round(ep_cost / 34.0, 4)})
    f1 = f1_sum / (fast.n_epochs - 1) / 34.0
    assert abs(f1 - f_official[0]) < 1e-9, (f1, f_official)   # rruget e rindertuara japin saktesisht f1 zyrtare
    return {"x": [round(float(v), 6) for v in x[:10]] + [int(v) for v in x[10:]],
            "f1": round(float(f_official[0]), 5), "f2": round(float(f_official[1]), 6),
            "n1": n1, "n2": n2, "ep": epochs}


def main():
    fast = FastUDP()
    data = {}

    # ---- zgjidhja finale: 100 pikat, te renditura sipas f2 ----------------
    sub = json.load(open(os.path.join(ROOT, "results", "submission.json")))[0]["decisionVector"]
    chk = load("submission_check.json")
    order = np.argsort([f[1] for f in chk["F"]])
    data["points"] = [build_point(fast, sub[i], chk["F"][i]) for i in order]
    data["check"] = chk["report"]
    data["roverSites"] = [np.rint(fast.rover_pos[:, ep, :]).astype(int).tolist() for ep in range(1, fast.n_epochs)]
    data["consts"] = {"R": round(fast.R_p, 1), "LOS": round(fast.LOS, 1), "epsz": 0.5}
    # orbitat e 7 anijeve-ame ne cdo epoke (elementet oskuluese nga SGP4 me TLE-te zyrtare)
    moth = load_official_module().get_mothership_satellites()
    err, rm, vm = SatrecArray(moth).sgp4(fast.jds, fast.frs)
    assert np.all(err == 0) and np.allclose(rm, fast.pos_m)
    data["shipOrb"] = [[orbit_elements(rm[m, ep], vm[m, ep]) for m in range(len(moth))]
                       for ep in range(1, fast.n_epochs)]
    print("pikat:", len(data["points"]))

    # ---- arkivi final dhe ekzekutimi me ishuj ------------------------------
    archive_path = os.path.join(ROOT, "results", "final", "current_archive.json")
    if not os.path.exists(archive_path):
        archive_path = os.path.join(ROOT, "results", "final", "archive.json")
    with open(archive_path, encoding="utf-8") as fh:
        st = json.load(fh)
    F = np.array(st["F"])
    P = F[nondominated_sorted(F)]
    keep = np.unique(np.round(np.linspace(0, len(P) - 1, 700)).astype(int))
    data["archive"] = {"f1": np.round(P[keep, 0], 5).tolist(), "f2": np.round(P[keep, 1], 6).tolist(),
                       "n": int(len(P)), "hv": round(hv2d(F) * 1e4, 2)}
    data["finalLog"] = [{"round": l["round"], "evals": l["evals"], "n": l["n"],
                         "hv": round(l["hv_archive"] * 1e4, 1)} for l in st["log"]]
    data["subsetK"] = [{"k": k, "hv": round(select_subset(F, k)[0] * 1e4, 1)} for k in (5, 10, 25, 50, 100, 200, 400)]
    fi = load("final_info.json")
    data["supported"] = {"n": fi["n_supported"], "hv": round(fi["hv_supported"] * 1e4, 1)}

    # ---- krahasimi i algoritmeve -------------------------------------------
    runs = {}
    for p in glob.glob(os.path.join(ROOT, "results", "runs", "*.json")):
        r = json.load(open(p))
        runs.setdefault(r["algo"], []).append(r)
    algos = []
    for a in ORDER:
        rs = sorted(runs[a], key=lambda r: r["seed"])
        H = np.array([[h[1] for h in r["history"]] for r in rs]) * 1e4
        xs = np.array([h[0] for h in rs[0]["history"]])
        med = sorted(rs, key=lambda r: r["hv_k"])[len(rs) // 2]
        Fm = np.array(med["front_F"])
        algos.append({"id": a, "label": LABEL[a], "n": len(rs),
                      "hv": [round(r["hv_k"] * 1e4, 1) for r in rs],
                      "evals": xs.tolist(),
                      "mean": np.round(H.mean(0), 1).tolist(), "std": np.round(H.std(0, ddof=1), 1).tolist(),
                      "median": np.round(np.median(H, 0), 1).tolist(),
                      "front": {"f1": np.round(Fm[:, 0], 5).tolist(), "f2": np.round(Fm[:, 1], 6).tolist()}})
    data["algos"] = algos
    data["stats"] = load("summary.json")
    m = sorted(runs["memetic"], key=lambda r: r["seed"])
    data["arms"] = {k: {"gain": round(float(np.mean([r["extra"]["hv_gain"][k] for r in m])) * 1e4, 0),
                        "evals": round(float(np.mean([r["extra"]["evals_used"][k] for r in m])), 0)}
                    for k in ("global", "eta", "orbit", "struct")}
    data["restarts"] = round(float(np.mean([r["extra"]["restarts"] for r in m])), 1)

    # ---- kompleksiteti, verifikimi -----------------------------------------
    data["timing"] = load("timing.json")
    v = load("verify_fast_udp.json")
    data["verify"] = {k: v[k] for k in ("n", "max_abs_diff_per_output", "official_mean_s", "official_max_s",
                                        "fast_mean_s", "speedup_mean")}

    # ---- peizazhi: prerje 1D te f1 (ribehen ketu qe te ruhen lakoret) -------
    x0 = load("landscape.json")["x0"]
    f0 = fast.fitness(x0)[0]
    cuts = []
    for k, half, name in [(0, 5e-2, "a1 ± 5·10⁻²"), (0, 5e-5, "a1 ± 5·10⁻⁵"), (0, 5e-8, "a1 ± 5·10⁻⁸"),
                          (2, 5e-3, "i1 ± 5·10⁻³ rad")]:
        d = np.linspace(-half, half, 401)
        ys = []
        for dv in d:
            x = list(x0)
            x[k] = min(max(x0[k] + dv, [1.06, 0, 0][k]), [1.8, 0, np.pi][k])
            ys.append(fast.fitness(x)[0])
        ys = np.array(ys)
        nmin = int(np.sum((ys[1:-1] < ys[:-2]) & (ys[1:-1] < ys[2:])))
        cuts.append({"name": name, "d": d.tolist(), "y": np.round(np.clip(ys, None, f0 + 0.3), 5).tolist(), "nmin": nmin})
    data["landscape"] = {"f0": round(f0, 5), "cuts": cuts}

    # ---- evolucioni i frontit (experiments/evolution_snapshots.py) --------------
    data["evolution"] = load("evolution.json")

    # ---- Dijkstra hap pas hapi: grafi i nje epoke per nje zgjidhje te vogel ------
    kp, t = 62, 0
    xk = sub[order[kp]]
    gk = fast.geometry(xk)
    Wk = gk.w0[t] - np.where(gk.kind[t] == 1, np.log(xk[4]), np.log(xk[9]))
    Wk = np.where(Wk < 0, 1e3, Wk) + gk.ex[t]
    Wk = np.where(gk.kind[t] > 0, Wk, np.inf)
    posk = np.array(data["points"][kp]["ep"][t]["pos"], dtype=float)
    Vk, n1k, n2k = len(posk), data["points"][kp]["n1"], data["points"][kp]["n2"]
    lon = np.degrees(np.arctan2(posk[:, 1], posk[:, 0]))
    lat = np.degrees(np.arcsin(posk[:, 2] / np.linalg.norm(posk, axis=1)))
    nodes = []
    for i in range(Vk):
        if i < n1k:
            tp, lab, sh, band = "W1", f"W1#{i + 1}", str(i + 1), 1.0
        elif i < n1k + n2k:
            tp, lab, sh, band = "W2", f"W2#{i - n1k + 1}", str(i - n1k + 1), 2.0
        elif i < Vk - 4:
            tp, lab, sh, band = "M", f"Anija M{i - n1k - n2k + 1}", f"M{i - n1k - n2k + 1}", 3.0
        else:
            tp, lab, sh, band = "R", f"Roveri R{i - Vk + 5}", f"R{i - Vk + 5}", 0.0
        nodes.append({"t": tp, "l": lab, "s": sh, "x": round(float(lon[i]), 1), "y": round(band + float(lat[i]) / 90 * 0.36, 3)})
    edges = [[i, j, round(float(Wk[i, j]), 2)] for i in range(Vk) for j in range(i + 1, Vk) if np.isfinite(Wk[i, j])]
    runs = []
    for src in range(Vk - 4, Vk):   # Dijkstra me varg, e plote (pa ndalje te hershme), me hapat e regjistruar
        dist = np.full(Vk, np.inf)
        dist[src] = 0.0
        done = np.zeros(Vk, dtype=bool)
        steps = []
        while True:
            cand = np.where(~done & np.isfinite(dist))[0]
            if len(cand) == 0:
                break
            u = int(cand[np.argmin(dist[cand])])
            done[u] = True
            upd = []
            for v in range(Vk):
                if not done[v] and dist[u] + Wk[u, v] < dist[v]:
                    dist[v] = dist[u] + Wk[u, v]
                    upd.append([v, round(float(dist[v]), 3)])
            steps.append({"u": u, "upd": upd})
        runs.append({"src": src, "steps": steps})
    data["dijkstra"] = {"point": kp, "epoch": t, "nodes": nodes, "edges": edges, "runs": runs,
                        "ships": list(range(Vk - 11, Vk - 4))}

    # ---- hypervolume vizual: kontributi ekskluziv i secilit prej 100 pikave (te renditura sipas f2) ----
    pf = np.array([[p["f1"], p["f2"]] for p in data["points"]])
    Fs = np.array([chk["F"][i] for i in order])           # vlerat e plota (pa rrumbullakim)
    nxt = np.append(Fs[1:, 1], 1.4)
    prv = np.insert(Fs[:-1, 0], 0, 1.2)
    data["hvviz"] = {"contrib": np.round((nxt - Fs[:, 1]) * (prv - Fs[:, 0]) * 1e4, 4).tolist(),
                     "total": round(hv2d(Fs) * 1e4, 4)}

    # ---- shembulli i DP-se: 12 pika -> 4 (tabela e plote, kandidatet, kontrolli me brute force) ----
    import itertools
    kd = 4
    pick = np.unique(np.round(np.linspace(0, len(Fs) - 1, 12)).astype(int))
    Pd = Fs[pick][::-1]                                    # renditje sipas f1 rrites
    xd, yd, nd = Pd[:, 0], Pd[:, 1], len(Pd)
    Dd = np.full((kd, nd), -1.0)
    Bd = np.full((kd, nd), -1, dtype=int)
    Dd[0, :] = 0.0
    cand = [[[] for _ in range(nd)] for _ in range(kd)]
    for c in range(1, kd):
        for i in range(c, nd):
            vals = [(p, Dd[c - 1, p] + (xd[i] - xd[p]) * (1.4 - yd[p])) for p in range(c - 1, i)]
            cand[c][i] = [[p, round(v * 1e4, 2)] for p, v in vals]
            Bd[c, i], Dd[c, i] = max(vals, key=lambda t: t[1])
    close = Dd[kd - 1] + (1.2 - xd) * (1.4 - yd)
    close[:kd - 1] = -1
    bi = int(np.argmax(close))
    sel, c, i = [], kd - 1, bi
    while c >= 0:
        sel.append(int(i))
        i = Bd[c, i]
        c -= 1
    sel = sel[::-1]
    brute = max(hv2d(Pd[list(cmb)]) for cmb in itertools.combinations(range(nd), kd))
    assert abs(close[bi] - brute) < 1e-12 and abs(hv2d(Pd[sel]) - brute) < 1e-12
    data["dpdemo"] = {"k": kd, "pts": np.round(Pd, 5).tolist(), "D": np.round(Dd * 1e4, 2).tolist(), "B": Bd.tolist(),
                      "cand": cand, "close": np.round(close * 1e4, 2).tolist(), "sel": sel,
                      "hv": round(float(close[bi]) * 1e4, 4), "brute": round(float(brute) * 1e4, 4),
                      "ncomb": len(list(itertools.combinations(range(nd), kd)))}

    # ---- shkrimi i fajllit --------------------------------------------------
    tpl = open(os.path.join(ROOT, "experiments", "dashboard_template.html"), encoding="utf-8").read()
    plotly = open(os.path.join(ROOT, "tools", "vendor", "plotly.min.js"), encoding="utf-8").read()
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    assert "/*__PLOTLY__*/" in tpl and "/*__DATA__*/" in tpl
    html = tpl.replace("/*__PLOTLY__*/", plotly.replace("</script", "<\\/script")).replace("/*__DATA__*/", js)
    out = os.path.join(ROOT, "report", "dashboard.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"u shkrua {out}: {os.path.getsize(out) / 1e6:.2f} MB (te dhenat {len(js) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
