"""Algoritmet baze per krahasim: Random Search dhe shuma e peshuar me greedy.

Te dy perdorin Evaluator per numerimin e vleresimeve,
arkivin Pareto dhe regjistrimin e hypervolume-it.
"""
import numpy as np

from .evaluator import penalized
from .operators import LB, UB, Space


def run_random(ev, rng):
    """Kerkim i rastit uniform ne kufijte e problemit."""
    sp = Space(ev.fast)
    while not ev.exhausted:
        ev.evaluate(sp.random_uniform(rng).tolist())


def run_ws_greedy(ev, rng, n_weights=10, n_try=10):
    """Shuma e peshuar me kerkim greedy koordinativ.

    Per secilen peshe w minimizohet:
        g = w * f1 + (1 - w) * f2

    Objektivat denohen kur shkelen kufizimet.
    Buxheti ndahet barabarte mes peshave.
    """
    sp = Space(ev.fast)
    share = ev.budget // n_weights

    for w in np.linspace(0.05, 0.95, n_weights):
        stop_at = min(ev.budget, ev.n + share)

        def g(x):
            f = penalized(ev.evaluate(x.tolist())[0])
            return w * f[0] + (1 - w) * f[1]

        x = sp.random_uniform(rng)
        gx = g(x)

        while ev.n < stop_at:
            for k in rng.permutation(20):
                if ev.n >= stop_at:
                    break

                for _ in range(n_try):
                    if ev.n >= stop_at:
                        break

                    y = x.copy()
                    y[k] = (
                        rng.uniform(LB[k], UB[k])
                        if k < 10
                        else rng.integers(int(LB[k]), int(UB[k]) + 1)
                    )
                    gy = g(y)

                    if gy < gx:
                        x, gx = y, gy