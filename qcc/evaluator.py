"""Vleresuesi i perbashket per te gjitha algoritmet: numeron buxhetin, mban arkivin, regjistron HV.

Rregullat e krahasimit te drejte:
  * cdo llogaritje e objektivave numerohet si 1 vleresim -- edhe vleresimet "vetem-eta" qe
    riperdorin gjeometrine e cache-uar (jane me te lira, por i numerojme njesoj, pra krahasimi
    eshte konservativ ndaj algoritmit tone);
  * cdo algoritem perfiton nga i njejti arkiv i jashtem: HV matet mbi te gjitha zgjidhjet
    fizibile qe algoritmi ka vleresuar ndonjehere.
"""
import time

import numpy as np

from .fast_udp import FastUDP
from .pareto import REF, ParetoArchive, select_subset

PENALTY = 1e3  # f1 maksimale fizibile eshte 1e4/34 ~ 294, pra 1e3 i vendos jofizibilet pas gjithe fizibileve


def penalized(f):
    """Objektivat me denim statik "fizibiliteti i pari" (per algoritmet pa mbeshtetje kufizimesh)."""
    v = max(0.0, f[2]) / 3000.0 + max(0.0, f[3]) / 50.0
    if v > 0.0:
        return [f[0] + PENALTY * (1.0 + v), f[1] + PENALTY * (1.0 + v)]
    return [f[0], f[1]]


class Evaluator:
    def __init__(self, budget, log_every=500, fast=None):
        self.fast = fast if fast is not None else FastUDP()
        self.budget = int(budget)
        self.log_every = log_every
        self.n = 0
        self.archive = ParetoArchive()
        self.history = []  # (vleresime, HV e arkivit, koha)
        self.hcache = {}   # x (tuple) -> (h1, h2) per pikat qe hyne ne arkiv
        self.t0 = time.perf_counter()

    @property
    def exhausted(self):
        return self.n >= self.budget

    @property
    def remaining(self):
        return self.budget - self.n

    def _record(self, x, f):
        """Numeron vleresimin, perditeson arkivin; kthen True nese pika hyri ne arkiv."""
        self.n += 1
        added = False
        if f[2] <= 0.0 and f[3] <= 0.0:
            added = self.archive.add(float(f[0]), float(f[1]), x)
            if added:
                self.hcache[tuple(float(v) for v in x)] = self.fast.last_h
        if self.n % self.log_every == 0:
            self.history.append((self.n, self.archive.hv(), time.perf_counter() - self.t0))
        return added

    def evaluate(self, x):
        """Vleresim i plote. Kthen (f, u_shtua_ne_arkiv)."""
        f = self.fast.fitness(x)
        return f, self._record(x, f)

    def geometry(self, x):
        """Gjeometria (pa numerim; numerohet cdo eval_eta qe e perdor)."""
        return self.fast.geometry(x)

    def eval_eta(self, x, g):
        """Vleresim me gjeometri te gatshme `g`; x[4], x[9] jane eta-t e reja."""
        f = self.fast.fitness_from_geometry(g, x[4], x[9])
        return f, self._record(x, f)

    def result(self, k=100):
        """Permbledhja finale: HV e arkivit, HV e <=k pikave me te mira (DP), fronti i zgjedhur."""
        F = self.archive.F()
        hv_k, sel = select_subset(F, k)
        return {
            "n_evals": self.n,
            "hv_archive": self.archive.hv(),
            "hv_k": hv_k,
            "n_archive": len(self.archive),
            "history": self.history,
            "front_F": F[sel].tolist() if len(sel) else [],
            "front_X": [self.archive.X[i] for i in sel],
            "time_s": time.perf_counter() - self.t0,
            "ref": list(REF),
        }
