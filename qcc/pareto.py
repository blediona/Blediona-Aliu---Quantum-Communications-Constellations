import numpy as np


def dominates(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return bool(np.all(a <= b) and np.any(a < b))


def nondominated_naive(F):
    F = np.asarray(F)
    keep = []
    for i in range(len(F)):
        if not any(dominates(F[j], F[i]) for j in range(len(F)) if j != i):
            keep.append(i)
    return np.array(keep, dtype=int)

REF = (1.2, 1.4)


def nondominated_sorted(F, ref=REF):
    """Kthen indekset e pikave jo-te-dominuara qe e dominojne rreptesisht `ref`,
    te renditura sipas f1 rrites (pra f2 zbrites). O(n log n)."""
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    idx = np.where((F[:, 0] < ref[0]) & (F[:, 1] < ref[1]))[0]
    if len(idx) == 0:
        return idx
    order = idx[np.lexsort((F[idx, 1], F[idx, 0]))]
    keep, best_f2 = [], np.inf
    for i in order:
        if F[i, 1] < best_f2:
            keep.append(i)
            best_f2 = F[i, 1]
    return np.array(keep, dtype=int)


def hv2d(F, ref=REF):
    """Hypervolume 2D: renditje O(n log n) + nje kalim linear."""
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    idx = nondominated_sorted(F, ref)
    if len(idx) == 0:
        return 0.0
    P = F[idx]
    nxt = np.append(P[1:, 0], ref[0])
    return float(np.sum((nxt - P[:, 0]) * (ref[1] - P[:, 1])))