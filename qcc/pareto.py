import bisect
import numpy as np
from numba import njit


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


def contributions(P, ref=REF):
    """Kontributi ekskluziv ne HV i pikave te nje fronti te renditur.

    Pikat duhet te jene jo-te-dominuara dhe te renditura sipas f1 rrites.
    Kompleksiteti: O(n).
    """
    P = np.asarray(P, dtype=float)
    nxt = np.append(P[1:, 0], ref[0])
    prv = np.insert(P[:-1, 1], 0, ref[1])
    return (nxt - P[:, 0]) * (prv - P[:, 1])


@njit(cache=True)
def _subset_dp(x, y, k, rx, ry):
    """Programim dinamik per nengrupin me k pika me HV maksimal (front i renditur, x rrites).

    D[c][i] = HV maksimale e "shkalleve" te mbyllura deri te pika i, kur i eshte pika e c-te e
    zgjedhur. Kalimi: D[c][i] = max_{p<i} D[c-1][p] + (x_i - x_p) * (ry - y_p).
    Kompleksiteti: Theta(n^2 k) kohe, Theta(n k) hapesire.
    """
    n = len(x)
    D = np.full((k, n), -1.0)
    B = np.full((k, n), -1, dtype=np.int64)
    for i in range(n):
        D[0, i] = 0.0
    for c in range(1, k):
        for i in range(c, n):
            best, arg = -1.0, -1
            for p in range(c - 1, i):
                if D[c - 1, p] >= 0.0:
                    v = D[c - 1, p] + (x[i] - x[p]) * (ry - y[p])
                    if v > best:
                        best, arg = v, p
            D[c, i], B[c, i] = best, arg
    best, bc, bi = -1.0, 0, 0
    for c in range(k):
        for i in range(n):
            if D[c, i] >= 0.0:
                v = D[c, i] + (rx - x[i]) * (ry - y[i])
                if v > best:
                    best, bc, bi = v, c, i
    sel = np.empty(bc + 1, dtype=np.int64)
    c, i = bc, bi
    while c >= 0:
        sel[c] = i
        i = B[c, i]
        c -= 1
    return best, sel


@njit(cache=True)
def _dc_row(Dprev, Dcur, Bcur, x, y, ry, lo, hi, plo, phi):
    """Mbush Dcur[lo..hi] me "perca dhe sundo": argmax-i optimal eshte monoton ne i."""
    if lo > hi:
        return
    mid = (lo + hi) // 2
    best, arg = -1.0, -1
    top = min(mid - 1, phi)
    for p in range(plo, top + 1):
        if Dprev[p] >= 0.0:
            v = Dprev[p] + (x[mid] - x[p]) * (ry - y[p])
            if v > best:
                best, arg = v, p
    Dcur[mid], Bcur[mid] = best, arg
    a = arg if arg >= 0 else plo
    _dc_row(Dprev, Dcur, Bcur, x, y, ry, lo, mid - 1, plo, a)
    _dc_row(Dprev, Dcur, Bcur, x, y, ry, mid + 1, hi, a, phi)


@njit(cache=True)
def _subset_dp_fast(x, y, k, rx, ry):
    """E njejta DP si `_subset_dp`, por O(k n log n) ne vend te Theta(k n^2).

    Vetia e monotonise: kandidati p kontribuon me drejtezen  g_p(t) = D[c-1][p] + (t - x_p)(ry - y_p)
    te vleresuar ne t = x_i. Pjerresia (ry - y_p) rritet me p (y zbret pergjate frontit) dhe x_i
    rritet me i, prandaj nese p* eshte optimal per i, asnje p < p* nuk mund te jete optimal per
    i' > i (drejteza me pjerresi me te madhe fiton gjithmone me shume kur t rritet). Pra
    opt(c, i) <= opt(c, i+1) dhe cdo rresht i tabeles mbushet me perca-dhe-sundo:
    T(n) = 2 T(n/2) + O(n) = O(n log n) per rresht.
    """
    n = len(x)
    D = np.full((k, n), -1.0)
    B = np.full((k, n), -1, dtype=np.int64)
    for i in range(n):
        D[0, i] = 0.0
    for c in range(1, k):
        _dc_row(D[c - 1], D[c], B[c], x, y, ry, c, n - 1, c - 1, n - 2)
    best, bc, bi = -1.0, 0, 0
    for c in range(k):
        for i in range(n):
            if D[c, i] >= 0.0:
                v = D[c, i] + (rx - x[i]) * (ry - y[i])
                if v > best:
                    best, bc, bi = v, c, i
    sel = np.empty(bc + 1, dtype=np.int64)
    c, i = bc, bi
    while c >= 0:
        sel[c] = i
        i = B[c, i]
        c -= 1
    return best, sel


def select_subset(F, k=100, ref=REF):
    """Zgjedh <= k pika nga F qe maksimizojne HV (ekzakt ne 2D). Kthen (hv, indekset ne F)."""
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    idx = nondominated_sorted(F, ref)
    if len(idx) == 0:
        return 0.0, idx
    if len(idx) <= k:
        return hv2d(F[idx], ref), idx
    hv, sel = _subset_dp_fast(np.ascontiguousarray(F[idx, 0]), np.ascontiguousarray(F[idx, 1]),
                              k, ref[0], ref[1])
    return float(hv), idx[sel]


class ParetoArchive:
    """Arkiv i zgjidhjeve jo-te-dominuara, i renditur sipas f1.

    Invarianti: f1 rreptesisht rrites dhe f2 rreptesisht zbrites.
    """

    def __init__(self):
        self.f1, self.f2, self.X = [], [], []

    def __len__(self):
        return len(self.f1)

    def add(self, f1, f2, x):
        """Shton piken nese nuk dominohet nga arkivi.
        Kthen True nese u shtua.
        """
        p = bisect.bisect_right(self.f1, f1)
        if p > 0 and self.f2[p - 1] <= f2:
            return False

        # Hiq pikat ekzistuese qe dominohen nga pika e re.
        lo = p - 1 if (p > 0 and self.f1[p - 1] == f1) else p
        hi = lo
        n = len(self.f1)
        while hi < n and self.f2[hi] >= f2:
            hi += 1

        self.f1[lo:hi] = [f1]
        self.f2[lo:hi] = [f2]
        self.X[lo:hi] = [list(x)]
        return True

    def F(self):
        return (
            np.column_stack((self.f1, self.f2))
            if self.f1 else np.zeros((0, 2))
        )

    def in_box(self, ref=REF):
        """Indekset e pikave qe kontribuojne ne HV."""
        start = self._first_f2_below(ref[1])
        end = bisect.bisect_left(self.f1, ref[0])
        return range(start, max(start, end))

    def _first_f2_below(self, v):
        lo, hi = 0, len(self.f2)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.f2[mid] < v:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def hv(self, ref=REF):
        r = self.in_box(ref)
        if len(r) == 0:
            return 0.0
        f1 = np.array(self.f1[r.start:r.stop])
        f2 = np.array(self.f2[r.start:r.stop])
        return float(
            np.sum((np.append(f1[1:], ref[0]) - f1) * (ref[1] - f2))
        )