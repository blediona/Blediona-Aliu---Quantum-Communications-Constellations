"""Para-llogaritje strukturore: "potenciali" i secilit rover ne relaksimin me rele ideale.

Ideja. Pozitat e anijeve-ame dhe te 100 rovereve ne 10 epokat jane te fiksuara (nuk varen nga
variablat e vendimit). Per cdo treshe (rover r, anije m, epoke t) llogarisim koston me te vogel
te mundshme te lidhjes nese do te kishim nje satelit-rele KUDO ne shtresat e lejuara
(a ne [1.06, 1.8] U [2.0, 3.5] rreze planeti) me eta = 1000:
      LB[r, m, t] = min( lidhja direkte,  min_s  kosto(r, s) + kosto(s, m) ),
dhe nese asnje rruge me <= 2 kercime nuk ekziston gjeometrikisht, nje kosto tipike 3-kercimesh.
Kjo eshte nje kufi i poshtem (relaksim) i kostos reale per rruget me <= 2 kercime.

Vetia kyce: ne kete relaksim kostoja e nje katersheje roveresh eshte SHUMA e potencialeve
P[r] = sum_{m,t} LB[r, m, t] te rovereve te saj, pra roveret ndahen (dekompozohen). Katershet
me te mira fizibile (distanca >= 3000 km) gjenden me numerim ekzakt te te gjitha C(100,4)
kombinimeve -- O(n^4) = 3.9 milione, te vektorizuara.
"""
import itertools
import os

import numpy as np

from .official import ROOT

CACHE = os.path.join(ROOT, "results", "tables", "rover_potential.npz")
THREE_HOP_COST = 34.0   # kosto tipike e nje rruge me 3 kercime ne eta = 1000 (e matur ne frontet e gjetura)
RADII = np.array([1.06, 1.15, 1.3, 1.5, 1.8, 2.0, 2.4, 2.9, 3.5])
N_DIR = 2000


def _compute(fast):
    Rp, L = fast.R_p, np.log(1000.0)
    z = np.linspace(-1, 1, N_DIR)
    ph = np.arange(N_DIR) * np.pi * (3 - 5 ** 0.5)       # spiralja Fibonacci ne sfere
    dirs = np.column_stack((np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z))
    S = (dirs[None] * RADII[:, None, None] * Rp).reshape(-1, 3)   # kandidatet per rele
    n_r, T = fast.rover_pos.shape[0], fast.rover_pos.shape[1]
    lb = np.zeros((n_r, fast.n_motherships, T - 1))
    for ep in range(1, T):
        # kostoja rele -> anije (rregullat e UDP: vije shikimi ose rele mbi horizontin e anijes)
        c_sm = []
        for m in range(fast.n_motherships):
            Mp = fast.pos_m[m, ep]
            d = S - Mp
            dn = np.linalg.norm(d, axis=1)
            h = (d @ Mp) / dn
            los = np.sqrt(np.maximum(Mp @ Mp - h * h, 0.0))
            ok = (los >= fast.LOS) | (h > 0)
            c_sm.append(np.where(ok, 2 * np.log(dn) - L, np.inf))
        for r in range(n_r):
            Rv = fast.rover_pos[r, ep]
            d = S - Rv
            dn = np.linalg.norm(d, axis=1)
            cz = (d @ Rv) / (dn * Rp)
            c_rs = np.where(cz >= 0.5, 2 * np.log(dn) - L + 1 / np.maximum(cz, 0.5), np.inf)
            for m in range(fast.n_motherships):
                dd = fast.pos_m[m, ep] - Rv
                ddn = np.linalg.norm(dd)
                czm = (dd @ Rv) / (ddn * Rp)
                direct = 2 * np.log(ddn) - L + 1 / czm if czm >= 0.5 else np.inf
                best = min(direct, float(np.min(c_rs + c_sm[m])))
                lb[r, m, ep - 1] = best if np.isfinite(best) else THREE_HOP_COST
    return lb


def rover_potential(fast):
    """P[r] (100,) dhe tabela LB (100, 7, 10); e cache-uar ne disk."""
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return d["P"], d["lb"]
    lb = _compute(fast)
    P = lb.sum(axis=(1, 2))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tmp = CACHE + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, P=P, lb=lb)
    os.replace(tmp, CACHE)
    return P, lb


def best_quads(fast, k=50):
    """k katershet fizibile me potencial total me te vogel. Kthen (quads (k,4), kufiri i f1)."""
    P, _ = rover_potential(fast)
    ok = fast.rover_dist >= 3000.0
    np.fill_diagonal(ok, False)
    combos = np.array(list(itertools.combinations(range(len(P)), 4)))
    feas = np.ones(len(combos), dtype=bool)
    for a, b in itertools.combinations(range(4), 2):
        feas &= ok[combos[:, a], combos[:, b]]
    combos = combos[feas]
    tot = P[combos].sum(axis=1)
    order = np.argsort(tot)[:k]
    n_pairs = 4 * fast.n_motherships * (fast.n_epochs - 1)
    return combos[order], tot[order] / n_pairs / 34.0
