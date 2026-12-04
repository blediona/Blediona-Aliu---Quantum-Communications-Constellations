import bisect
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