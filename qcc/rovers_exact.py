"""Zgjedhja ekzakte e katershes optimale te rovereve per nje konstelacion te dhene.

Vetia (e verifikuar ndaj UDP-se, gabim 1e-14): per konstelacion dhe eta te fiksuara, kostoja e rruges me te
shkurter mes anijes m dhe roverit r nuk varet nga roveret e tjere (roveret jane gjethe ne graf: dy rovere ne
siperfaqe 3000+ km larg nuk e shohin njeri-tjetrin). Prandaj
      34 * 280 * f1 = sum_{r in Q} s[r],     s[r] = sum_{t, m} c(r, m, t),
dhe katershja optimale eshte ajo me shumen me te vogel te s, me kufizimin e distances 3000 km.

Algoritmi:
  1. s[r] per te 100 vendet: gjeometria me te 100 vendet si rovere (Theta(T (V+100)^2)), Dijkstra nga 7 anijet
     ne nengrafin satelite+anije (7 kerkime O(V^2) per epoke), pastaj s[r] = sum min_u (w(r,u) + d(u,m)).
  2. Enumerim me krasitje: vendet renditen sipas s; provohen katershet brenda K me te mirave. Nese shuma
     me e mire e gjetur T* <= s(1)+s(2)+s(3)+s(K+1) (kufiri i poshtem per cdo katershe qe perdor nje vend
     jashte K), zgjidhja eshte optimale; perndryshe K dyfishohet.
"""
import itertools

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .fast_udp import _geometry_kernel

NORM = 34.0 * 280.0


def site_scores(fast, x):
    """s[r] (100,) per konstelacionin dhe eta te x; None nese SGP4 deshton."""
    pos = fast.positions(list(x[:16]) + [0, 1, 2, 3])
    if pos is None:
        return None
    n1, n2 = int(x[10]) * int(x[11]), int(x[13]) * int(x[14])
    ns = n1 + n2 + fast.n_motherships
    full = np.ascontiguousarray(np.concatenate((pos[:ns], fast.rover_pos), axis=0))
    w0, ex, kind, _ = _geometry_kernel(full, n1, fast.rover_pos.shape[0], fast.LOS, fast.eps_z)
    le1, le2 = np.log(x[4]), np.log(x[9])
    s = np.zeros(fast.rover_pos.shape[0])
    for t in range(w0.shape[0]):
        W = w0[t] - np.where(kind[t] == 1, le1, le2)
        W = np.where(W < 0, 1e3, W) + ex[t]
        W = np.where(kind[t] > 0, W, np.inf)
        sub = W[:ns, :ns]
        D = dijkstra(np.where(np.isfinite(sub), sub, 0.0), directed=False, indices=range(ns - fast.n_motherships, ns))
        c = np.min(W[ns:, :ns][:, None, :] + D[None, :, :], axis=2)      # (100, 7)
        s += np.where(np.isfinite(c), c, 1e4).sum(axis=1)
    return s


def best_quad(s, compat):
    """Katershja fizibile me shumen minimale te s (ekzakte, me certifikate krasitjeje)."""
    order = np.argsort(s)
    n = len(s)
    K = 16
    while True:
        top = order[:K]
        best, bq = np.inf, None
        for q in itertools.combinations(top, 4):
            v = s[q[0]] + s[q[1]] + s[q[2]] + s[q[3]]
            if v < best and all(compat[a, b] for a, b in itertools.combinations(q, 2)):
                best, bq = v, q
        if K >= n:
            return np.sort(np.array(bq)), best
        lower = s[order[0]] + s[order[1]] + s[order[2]] + s[order[K]]
        if bq is not None and best <= lower:
            return np.sort(np.array(bq)), best
        K = min(n, 2 * K)


def optimal_rovers(fast, x, compat):
    """Kthen (x me roveret optimale, f1 e parashikuar) ose (None, None)."""
    s = site_scores(fast, x)
    if s is None:
        return None, None
    q, tot = best_quad(s, compat)
    y = list(x)
    y[16:20] = [int(v) for v in q]
    return y, tot / NORM
