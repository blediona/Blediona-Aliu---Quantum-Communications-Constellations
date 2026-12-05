"""Hapesira e kerkimit dhe operatoret mixed-integer qe e shfrytezojne strukturen e problemit.

Struktura e shfrytezuar:
  * Roveret: kufizimi (>= 3000 km) varet vetem nga 4 indekset -> tabele 100x100 e
    perputhshmerise; operatoret prodhojne vetem katershe fizibile (2 509 005 nga 3 921 225).
    Rendi i rovereve s'ka rendesi (simetri 4! = 24) -> i mbajme te renditur.
  * Walker: F dhe F+P japin te njejtin konstelacion (anomalia mesatare zhvendoset me 2*pi*i/S,
    qe eshte vetem rinumerim i sateliteve brenda rrafshit) -> F kanonike = F mod P.
  * eta: f2 eshte lineare ne eta, f1 logaritmike -> eta trajtohet ne shkalle logaritmike.
  * Peizazhi ne (a, e, i, w) eshte shume i ashper (10 vjet propagim) -> hapa shume-shkallesh.
"""
import numpy as np

LB = np.array([1.06, 0., 0., 0., 1.0, 2.0, 0., 0., 0., 1.0, 4, 2, 0, 4, 2, 0, 0, 0, 0, 0], dtype=float)
UB = np.array([1.8, 0.02, np.pi, 2 * np.pi, 1000.0, 3.5, 0.1, np.pi, 2 * np.pi, 1000.0,
               10, 10, 9, 10, 10, 9, 99, 99, 99, 99], dtype=float)
ORB = [0, 1, 2, 3, 5, 6, 7, 8]   # variablat orbitale te vazhdueshme
ETA = [4, 9]
N_REAL = 10


class Space:
    def __init__(self, fast, n_top_quads=100, resample_p=0.0):
        self.resample_p = resample_p  # probabiliteti i rimostrimit uniform te nje variable (levizje e madhe)
        d = fast.rover_dist
        self.compat = d >= 3000.0
        np.fill_diagonal(self.compat, False)
        self._fast = fast
        self._n_top = n_top_quads
        self._top_quads = None

    @property
    def top_quads(self):
        """Katershet e rovereve me potencialin me te mire ne relaksimin me rele ideale
        (numerim ekzakt i C(100,4); shih rover_potential.py). Llogaritet vetem kur kerkohet."""
        if self._top_quads is None:
            from .rover_potential import best_quads
            self._top_quads = best_quads(self._fast, self._n_top)[0]
        return self._top_quads

    def prior_rovers(self, rng):
        """Nje katershe nga lista e me te mirave, me anim kah fillimi i listes."""
        k = int(len(self.top_quads) * rng.random() ** 2)
        return self.top_quads[k].copy()

    # ---- riparimi / forma kanonike ---------------------------------------
    def repair(self, x):
        x = np.array(x, dtype=float)
        x[:N_REAL] = np.clip(x[:N_REAL], LB[:N_REAL], UB[:N_REAL])
        x[N_REAL:] = np.clip(np.rint(x[N_REAL:]), LB[N_REAL:], UB[N_REAL:])
        x[12] = x[12] % x[11]      # F1 mod P1
        x[15] = x[15] % x[14]      # F2 mod P2
        x[16:20] = np.sort(x[16:20])
        return x

    def rovers_ok(self, r):
        r = [int(v) for v in r]
        return all(self.compat[r[a], r[b]] for a in range(4) for b in range(a))

    def random_rovers(self, rng):
        while True:
            r = rng.choice(100, 4, replace=False)
            if self.rovers_ok(r):
                return np.sort(r)

    def swap_rover(self, x, rng):
        """Zevendeson nje rover me nje tjeter te perputhshem me 3 te tjeret."""
        r = [int(v) for v in x[16:20]]
        k = rng.integers(4)
        others = [r[i] for i in range(4) if i != k]
        cand = np.where(self.compat[others].all(axis=0))[0]
        cand = cand[cand != r[k]]
        if len(cand):
            r[k] = int(rng.choice(cand))
        x[16:20] = np.sort(r)
        return x

    # ---- mostrimi ---------------------------------------------------------
    def random_uniform(self, rng):
        x = rng.uniform(LB, UB)
        x[N_REAL:] = rng.integers(LB[N_REAL:].astype(int), UB[N_REAL:].astype(int) + 1)
        return x

    def random_structured(self, rng):
        """Inicializim i zgjuar: eta log-uniforme, pak satelite me probabilitet me te larte,
        katershe roveresh fizibile, F kanonike."""
        x = self.random_uniform(rng)
        for k in ETA:
            x[k] = np.exp(rng.uniform(0.0, np.log(1000.0)))
        for s, p in ((10, 11), (13, 14)):
            if rng.random() < 0.6:  # anim kah konstelacionet e vogla (f2 = eta * S * P)
                x[s] = rng.integers(4, 8)
                x[p] = rng.integers(2, 6)
        x[16:20] = self.prior_rovers(rng) if rng.random() < 0.8 else self.random_rovers(rng)
        return self.repair(x)

    # ---- operatoret e variacionit ----------------------------------------
    def crossover(self, p1, p2, rng, eta_c=15.0):
        """SBX per reale (eta ne log), kryqezim uniform per blloqet e plota."""
        c = p1.copy()
        for k in range(N_REAL):
            if rng.random() < 0.5:
                a, b = p1[k], p2[k]
                if k in ETA:
                    a, b = np.log(a), np.log(b)
                u = rng.random()
                beta = (2 * u) ** (1 / (eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                v = 0.5 * ((1 + beta) * a + (1 - beta) * b)
                c[k] = np.exp(v) if k in ETA else v
        if rng.random() < 0.5:
            c[10:13] = p2[10:13]; c[0:4] = p2[0:4] if rng.random() < 0.5 else c[0:4]
        if rng.random() < 0.5:
            c[13:16] = p2[13:16]; c[5:9] = p2[5:9] if rng.random() < 0.5 else c[5:9]
        if rng.random() < 0.5:
            c[16:20] = p2[16:20]
        return c

    def mutate_orbit(self, x, rng, n_vars=None, lo=-7.0, hi=-1.0):
        """Perturbim shume-shkallesh: hapi = diapazoni * 10^U(lo, hi) * N(0, 1)."""
        m = n_vars if n_vars is not None else (1 if rng.random() < 0.6 else 2)
        if rng.random() < self.resample_p:  # rimostrim uniform i nje variable orbitale
            k = rng.choice(ORB)
            x[k] = rng.uniform(LB[k], UB[k])
            return x
        for k in rng.choice(ORB, m, replace=False):
            step = (UB[k] - LB[k]) * 10.0 ** rng.uniform(lo, hi) * rng.standard_normal()
            v = x[k] + step
            if k in (3, 8):  # argumenti i perigjeut eshte periodik
                v = v % (2 * np.pi)
            elif v < LB[k]:
                v = 2 * LB[k] - v
            elif v > UB[k]:
                v = 2 * UB[k] - v
            x[k] = v
        return x

    def mutate_eta(self, x, rng, sigma=None):
        s = sigma if sigma is not None else rng.choice([0.05, 0.3, 1.0])
        for k in ETA:
            if rng.random() < 0.75:
                x[k] = float(np.clip(x[k] * np.exp(s * rng.standard_normal()), 1.0, 1000.0))
        return x

    def mutate_struct(self, x, rng):
        """Nje ndryshim strukturor: S+-1, P+-1, F e re, kembim roveri ose katershe nga priori."""
        r = rng.random()
        if rng.random() < self.resample_p:  # rimostrim uniform i S ose P
            k = rng.choice([10, 11, 13, 14])
            x[k] = rng.integers(int(LB[k]), int(UB[k]) + 1)
            return x
        if r < 0.35:
            k = rng.choice([10, 13]); x[k] += rng.choice([-1, 1])
        elif r < 0.7:
            k = rng.choice([11, 14]); x[k] += rng.choice([-1, 1])
        elif r < 0.85:
            k = rng.choice([12, 15]); x[k] = rng.integers(0, 10)
        elif r < 0.95:
            x = self.swap_rover(x, rng)
        else:
            x[16:20] = self.prior_rovers(rng)
        return x

    def standard_variation(self, p1, p2, rng, pm=0.05, eta_c=15.0, eta_m=20.0):
        """Variacion "standard" (SBX + mutacion polinomial + rivendosje e plote) pa njohuri
        per problemin -- perdoret nga SMS-EMOA baseline."""
        c = p1.copy()
        for k in range(20):
            if rng.random() < 0.5:
                if k < N_REAL:
                    u = rng.random()
                    beta = (2 * u) ** (1 / (eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                    c[k] = 0.5 * ((1 + beta) * p1[k] + (1 - beta) * p2[k])
                else:
                    c[k] = p2[k]
            if rng.random() < pm:
                if k < N_REAL:
                    u = rng.random()
                    dq = (2 * u) ** (1 / (eta_m + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                    c[k] += dq * (UB[k] - LB[k])
                else:
                    c[k] = rng.integers(int(LB[k]), int(UB[k]) + 1)
        c[:N_REAL] = np.clip(c[:N_REAL], LB[:N_REAL], UB[:N_REAL])
        return c
