"""Algoritmi yne: MA-SW (Memetic Archive-based Search for Walker constellations).

Kater "krahe" (operatore) ndajne nje arkiv Pareto te pakufizuar dhe zgjidhen ne menyre adaptive
(bandit) sipas fitimit te matur ne hypervolume per vleresim:
  global : nje gjenerate EA ne stilin NSGA-II (renditje jo-e-dominuar + crowding) me operatore
           mixed-integer qe ruajne fizibilitetin e rovereve dhe formen kanonike;
  eta    : kerkim linjor i (eta1, eta2) i bazuar ne model. Per rruge te fiksuara vlen
           34*f1 = C - h1 ln(eta1) - h2 ln(eta2), ku (h1, h2) = numri mesatar i brinjeve te secilit
           tip ne rruget me te shkurtra (del falas nga Dijkstra). Per nje buxhet B = eta1 N1 + eta2 N2
           optimumi i modelit eshte eta_k = B h_k / (N_k (h1 + h2)). Gjeometria riperdoret.
  orbit  : kerkim lokal Pareto (1+1) shume-shkallesh ne (a, e, i, w);
  struct : levizje strukturore (S, P, F, rover) e ndjekur nga kerkim linjor i eta-ve.
Rinisje e plote e popullates kur HV stagnon; arkivi ruhet.
"""
import numpy as np
import pygmo as pg

from .evaluator import penalized
from .pareto import REF, contributions
from .operators import Space

ARMS = ("global", "eta", "orbit", "struct")


def _pick_parent(ev, rng, f2_uniform=True):
    """Zgjedh nje anetar te arkivit brenda kutise se HV:
      50% - uniform sipas boshtit f2: mostrohet f2* ~ U(0, 1.4) dhe merret anetari me i afert.
            HV eshte integrali mbi f2, prandaj kjo e shperndan perpjekjen sipas peshes ne HV
            (arkivi eshte shume i dendur per f2 te vogla, ku pikat jane variante eta te se
            njejtes gjeometri, dhe i rralle ne pjesen e sheshte ku cdo pike eshte strukture tjeter);
      25% - ne proporcion me kontributin ekskluziv ne HV (zonat e rralla, "gjunjet");
      25% - uniform mbi anetaret."""
    A = ev.archive
    box = A.in_box()
    if len(box) == 0:
        return None if len(A) == 0 else np.array(A.X[rng.integers(len(A))], dtype=float)
    r = rng.random()
    if not f2_uniform:      # krahu eta: pjesa e sheshte (eta te ngopura ne 1000) s'ka c'te fitoje
        r = 0.0 if r < 0.5 else 1.0
    if len(box) < 3 or r < 0.25:
        i = box.start + rng.integers(len(box))
    elif r < 0.75:
        # f2 eshte zbrites ne arkiv -> kerkim binar mbi vargun e kthyer
        f2 = np.array(A.f2[box.start:box.stop])[::-1]
        k = int(np.searchsorted(f2, rng.uniform(0.0, REF[1])))
        k = min(max(k, 0), len(f2) - 1)
        i = box.start + (len(f2) - 1 - k)
    else:
        P = np.column_stack((A.f1[box.start:box.stop], A.f2[box.start:box.stop]))
        c = contributions(P, REF)
        i = box.start + rng.choice(len(box), p=c / c.sum())
    return np.array(A.X[i], dtype=float)


def _eta_target(n1, n2, h, budget):
    """Optimumi i modelit linear-logaritmik: max h1 ln(eta1) + h2 ln(eta2) me kusht
    eta1 n1 + eta2 n2 = budget dhe 1 <= eta <= 1000 (me prerje dhe rishperndarje te tepricës)."""
    h1, h2 = max(h[0], 1e-3), max(h[1], 1e-3)
    e1 = budget * h1 / (n1 * (h1 + h2))
    e1 = min(1000.0, max(1.0, e1))
    e2 = min(1000.0, max(1.0, (budget - e1 * n1) / n2))
    e1 = min(1000.0, max(1.0, (budget - e2 * n2) / n1))
    return e1, e2


def _eta_search(ev, x, g, rng, k, h=None):
    """Kerkim linjor i eta-ve mbi gjeometrine `g` te x. Kthen numrin e pikave te shtuara."""
    n1, n2 = g.n1, g.n2
    if h is None:
        h = ev.hcache.get(tuple(float(v) for v in x))
    if h is None:
        ev.eval_eta(x.tolist(), g)
        h = ev.fast.last_h
    b0 = x[4] * n1 + x[9] * n2
    wins = 0
    for _ in range(k):
        if ev.exhausted:
            break
        # buxheti i ri: shkalle log-uniforme rreth aktualit, brenda [n1+n2, 1.4e5)
        b = b0 * np.exp(rng.uniform(-1.0, 1.0) * rng.choice([0.1, 0.5, 1.5]))
        b = min(max(b, n1 + n2), 1.399e5)
        e1, e2 = _eta_target(n1, n2, h, b)
        if rng.random() < 0.3:  # perturbim i vogel i raportit (modeli eshte vetem lokal)
            e1 = min(1000.0, max(1.0, e1 * np.exp(0.2 * rng.standard_normal())))
        y = x.copy()
        y[4], y[9] = e1, e2
        _, added = ev.eval_eta(y.tolist(), g)
        if added:
            wins += 1
            x, b0, h = y, e1 * n1 + e2 * n2, ev.fast.last_h
    return wins


def _arm_eta(ev, sp, x, rng):
    g = ev.geometry(x.tolist())
    if g is not None:
        _eta_search(ev, x, g, rng, 6)


def _arm_orbit(ev, sp, x, rng, steps=8):
    """Kerkim lokal Pareto (1+1): levizja pranohet kur pika e re hyn ne arkiv."""
    cur = x
    for _ in range(steps):
        if ev.exhausted:
            break
        y = sp.repair(sp.mutate_orbit(cur.copy(), rng, lo=-8.0, hi=-1.0))
        _, added = ev.evaluate(y.tolist())
        if added:
            cur = y


def _arm_struct(ev, sp, x, rng):
    """Levizje strukturore + kerkim linjor i eta-ve mbi gjeometrine e re."""
    y = sp.repair(sp.mutate_struct(x.copy(), rng))
    if not sp.rovers_ok(y[16:20]):
        return
    g = ev.geometry(y.tolist())
    if g is None:
        return
    # ruaj buxhetin f2 te prindit kur ndryshon numri i sateliteve
    ev.eval_eta(y.tolist(), g)
    _eta_search(ev, y, g, rng, 4, h=ev.fast.last_h)


def run_memetic(ev, rng, pop_size=60, stagnation_gens=25, seeds=None, ls_only=False,
                p_min=0.08, decay=0.98, resample_p=0.2):
    """Ekzekuton MA-SW derisa te shterohet buxheti i `ev`.

    seeds: zgjidhje fillestare opsionale (p.sh. arkivi i bashkuar i ishujve) qe rivleresohen.
    ls_only: pa krahun global (perdoret per fazen perfundimtare te "lustrimit").
    """
    sp = Space(ev.fast, resample_p=resample_p)
    X, F = [], []

    def add_eval(x):
        f, _ = ev.evaluate(x.tolist())
        X.append(x)
        F.append(penalized(f))

    if seeds is not None:
        for s in seeds:
            if ev.exhausted:
                break
            ev.evaluate(list(s))
    if not ls_only:
        for _ in range(pop_size):
            if ev.exhausted:
                break
            add_eval(sp.random_structured(rng))

    arms = [a for a in ARMS if not (ls_only and a == "global")]
    gain = {a: 0.0 for a in arms}    # fitimi i HV (i zbehur eksponencialisht)
    used = {a: 1.0 for a in arms}    # vleresimet e shpenzuara (te zbehura)
    total_gain = {a: 0.0 for a in arms}
    total_used = {a: 0 for a in arms}
    best_hv, stale, it = 0.0, 0, 0
    gens_since_restart = [0]
    n_restarts = [0]

    def global_generation():
        nonlocal X, F
        n0 = len(X)
        for _ in range(pop_size):
            if ev.exhausted:
                break
            i, j = rng.choice(n0, 2, replace=False)
            # prind nga arkivi me probabilitet qe rritet 0 -> 0.3 gjate 20 gjeneratave pas nje rinisjeje:
            # popullata e re evoluon fillimisht e pavarur (eksplorim), pastaj bashkohet me eliten
            p_arch = 0.3 * min(1.0, gens_since_restart[0] / 20.0)
            pa = _pick_parent(ev, rng) if rng.random() < p_arch else None
            if pa is None:
                pa = X[i] if pg.pareto_dominance(F[i], F[j]) else X[j]  # turne binar
            c = sp.crossover(pa, X[rng.integers(n0)], rng)
            r = rng.random()
            if r < 0.4:
                c = sp.mutate_orbit(c, rng, lo=-5.0, hi=-0.5)
            elif r < 0.6:
                c = sp.mutate_struct(c, rng)
            elif r < 0.8:
                c = sp.mutate_eta(c, rng)
            c = sp.repair(c)
            if not sp.rovers_ok(c[16:20]):
                c[16:20] = sp.random_rovers(rng)
            add_eval(c)
        if len(X) > pop_size:  # mbijetesa NSGA-II: renditje O(M N^2) + crowding
            keep = pg.select_best_N_mo(np.array(F), pop_size)
            X = [X[k] for k in keep]
            F = [F[k] for k in keep]
        gens_since_restart[0] += 1

    while not ev.exhausted:
        it += 1
        # --- zgjedhja adaptive e krahut (probabilitet ~ fitim HV per vleresim, me dysheme) ---
        rate = np.array([gain[a] / used[a] for a in arms])
        if len(ev.archive.in_box()) == 0 and not ls_only:
            arm = "global"
        elif rate.sum() <= 0:
            arm = arms[rng.integers(len(arms))]
        else:
            p = p_min + (1 - p_min * len(arms)) * rate / rate.sum()
            arm = arms[rng.choice(len(arms), p=p / p.sum())]
        hv0, n0 = ev.archive.hv(), ev.n
        if arm == "global":
            global_generation()
        else:
            x = _pick_parent(ev, rng, f2_uniform=(arm != "eta"))
            if x is None:
                break
            (_arm_eta if arm == "eta" else _arm_orbit if arm == "orbit" else _arm_struct)(ev, sp, x, rng)
        dh, dn = max(0.0, ev.archive.hv() - hv0), max(1, ev.n - n0)
        for a in arms:
            gain[a] *= decay
            used[a] *= decay
        gain[arm] += dh
        used[arm] += dn
        total_gain[arm] += dh
        total_used[arm] += dn

        # --- rinisja e pjesshme kur HV stagnon ---
        if arm == "global":
            hv = ev.archive.hv()
            if hv > best_hv * 1.0003:
                best_hv, stale = hv, 0
            else:
                stale += 1
            if stale >= stagnation_gens:
                # rinisje e plote e popullates (arkivi ruhet): shpeton nga optimumet lokale strukturore
                stale = 0
                gens_since_restart[0] = 0
                n_restarts[0] += 1
                for k in range(len(X)):
                    if ev.exhausted:
                        break
                    x = sp.random_structured(rng)
                    f, _ = ev.evaluate(x.tolist())
                    X[k], F[k] = x, penalized(f)
    return {"hv_gain": total_gain, "evals_used": total_used, "restarts": n_restarts[0]}
