"""Algoritmet baze per krahasim.

Random Search, shuma e peshuar me greedy, NSGA-II, MOEA/D, MHACO dhe SMS-EMOA.
Te gjitha perdorin Evaluator per buxhetin, arkivin dhe historine e HV.
"""
import numpy as np
import pygmo as pg

from .evaluator import penalized
from .operators import LB, UB, Space
from .pareto import contributions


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


POP = 100


class _PgProblem:
    """Problemi per pygmo: dy objektiva te denuar dhe 10 variabla te plota."""

    def __init__(self, ev):
        self.ev = ev

    def __deepcopy__(self, memo):
        # Kopjet e problemit ndajne te njejtin numerues dhe arkiv.
        return self

    def fitness(self, x):
        f, _ = self.ev.evaluate(list(x))
        return penalized(f)

    def get_bounds(self):
        return (LB.tolist(), UB.tolist())

    def get_nobj(self):
        return 2

    def get_nix(self):
        return 10


class _PgRelaxed(_PgProblem):
    """Relaksim i vazhdueshem per MOEA/D.

    Variablat diskrete rrumbullakohen para vleresimit.
    """

    def fitness(self, x):
        x = np.array(x)
        x[10:] = np.clip(np.rint(x[10:]), LB[10:], UB[10:])
        f, _ = self.ev.evaluate(x.tolist())
        return penalized(f)

    def get_bounds(self):
        lb, ub = LB.copy(), UB.copy()
        lb[10:] -= 0.499
        ub[10:] += 0.499
        return (lb.tolist(), ub.tolist())

    def get_nix(self):
        return 0


def _run_pg(ev, rng, make_algo, relaxed=False):
    seed = int(rng.integers(1, 2 ** 31 - 1))
    prob = pg.problem(_PgRelaxed(ev) if relaxed else _PgProblem(ev))
    gens = ev.budget // POP - 1
    algo = pg.algorithm(make_algo(gens, seed))
    pop = pg.population(prob, POP, seed=seed)
    algo.evolve(pop)


def run_nsga2(ev, rng):
    _run_pg(
        ev, rng,
        lambda g, s: pg.nsga2(
            gen=g,
            cr=0.95,
            eta_c=10.0,
            m=1.0 / 20,
            eta_m=50.0,
            seed=s,
        ),
    )


def run_moead(ev, rng):
    _run_pg(
        ev, rng,
        lambda g, s: pg.moead(
            gen=g,
            weight_generation="grid",
            decomposition="tchebycheff",
            neighbours=20,
            CR=1.0,
            F=0.5,
            eta_m=20.0,
            realb=0.9,
            limit=2,
            preserve_diversity=True,
            seed=s,
        ),
        relaxed=True,
    )


def run_mhaco(ev, rng):
    _run_pg(
        ev, rng,
        lambda g, s: pg.maco(
            gen=g,
            ker=63,
            q=1.0,
            threshold=1,
            n_gen_mark=7,
            evalstop=100000,
            focus=0.0,
            memory=False,
            seed=s,
        ),
    )


def run_sms_emoa(ev, rng):
    """SMS-EMOA me skemen (mu + 1).

    Krijon nje pasardhes ne cdo hap dhe largon individin
    me kontributin me te vogel ne HV nga fronti i fundit.
    """
    sp = Space(ev.fast)
    X = [sp.random_uniform(rng) for _ in range(POP)]
    F = [penalized(ev.evaluate(x.tolist())[0]) for x in X]

    while not ev.exhausted:
        i, j = rng.choice(len(X), 2, replace=False)
        c = sp.standard_variation(X[i], X[j], rng)

        X.append(c)
        F.append(penalized(ev.evaluate(c.tolist())[0]))

        Fa = np.array(F)
        fronts = pg.fast_non_dominated_sorting(Fa)[0]
        last = np.array(fronts[-1])

        if len(last) == 1:
            worst = last[0]
        else:
            order = last[np.lexsort((Fa[last, 1], Fa[last, 0]))]
            P = Fa[order]

            # Reference dinamike per perzgjedhjen brenda popullates.
            ref = (
                P[:, 0].max() + 1.0,
                P[:, 1].max() + 1.0,
            )
            contrib = contributions(P, ref)
            worst = order[int(np.argmin(contrib))]

        X.pop(worst)
        F.pop(worst)