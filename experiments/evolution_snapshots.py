"""Regjistrimi i frontit Pareto gjate nje ekzekutimi te MA-SW.

Perdor buxhet 100000 dhe gjeneratorin e rastit me seed 1000.
Ruhet historia e hypervolume-it dhe fronti ne 26 pika kontrolli.

Per paraqitje, cdo kornize permban deri ne 140 pika te rralluara
sipas indeksit. Koordinatat rrumbullakosen; hypervolume-i raportohet
nga arkivi i plote, jo nga pikat e rralluara.

Perdorimi:
    python experiments/evolution_snapshots.py

Dalja:
    results/tables/evolution.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qcc.evaluator import Evaluator  # noqa: E402
from qcc.memetic import run_memetic  # noqa: E402

CHECKPOINTS = [60, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 7500, 10000, 15000,
               20000, 25000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000]
MAX_PTS = 140


class SnapshotEvaluator(Evaluator):
    """Evaluator qe ruan frontin (pjesen brenda kutise se HV) ne castet e CHECKPOINTS."""

    def __init__(self, budget):
        super().__init__(budget)
        self.frames = []
        self._next = 0

    def _record(self, x, f):
        added = super()._record(x, f)
        if self._next < len(CHECKPOINTS) and self.n >= CHECKPOINTS[self._next]:
            box = self.archive.in_box()
            f1 = np.array(self.archive.f1[box.start:box.stop])
            f2 = np.array(self.archive.f2[box.start:box.stop])
            if len(f1) > MAX_PTS:  # hollim uniform sipas indeksit (ruhen skajet)
                keep = np.unique(np.round(np.linspace(0, len(f1) - 1, MAX_PTS)).astype(int))
                f1, f2 = f1[keep], f2[keep]
            self.frames.append({"n": self.n, "hv": round(self.archive.hv() * 1e4, 1), "size": len(box),
                                "f1": np.round(f1, 4).tolist(), "f2": np.round(f2, 5).tolist()})
            self._next += 1
        return added


if __name__ == "__main__":
    ev = SnapshotEvaluator(100000)
    ev.fast.fitness([1.8, 0.0, 1.2, 0.0, 55.0, 2.3, 0.0, 1.2, 0.0, 15.0, 10, 2, 1, 10, 2, 1, 13, 21, 34, 55])
    run_memetic(ev, np.random.default_rng(1000))
    out = {"seed": 0, "budget": 100000, "frames": ev.frames,
           "history": [[h[0], round(h[1] * 1e4, 1)] for h in ev.history]}
    with open(os.path.join(ROOT, "results", "tables", "evolution.json"), "w") as f:
        json.dump(out, f)
    print("korniza:", len(ev.frames), "HV final:", ev.frames[-1]["hv"])
