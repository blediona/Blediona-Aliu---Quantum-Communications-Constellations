"""Vleresues i shpejte, ekuivalent me UDP-ne zyrtare te SpOC 2 "Quantum Communications Constellations".

Pse ekziston: UDP-ja zyrtare e nderton grafin me cikle Python mbi te gjitha ciftet e nyjeve
(Theta(V^2) thirrje numpy per epoke) dhe therret Dijkstra te networkx 28 here per epoke; nje
vleresim zgjat 1-7 sekonda. Ketu:
  * propagimi SGP4 mbetet identik (e njejta biblioteke, te njejtat argumente),
  * gjeometria e grafit (distancat, dukshmeria, kendi zenital) llogaritet ne nje berthame numba,
  * rruga me e shkurter llogaritet me Dijkstra "te dendur" O(V^2) vetem nga 4 roveret
    (grafi eshte i padrejtuar, pra d(anije, rover) = d(rover, anije)) -> 4 ne vend te 28 kerkimeve,
  * gjeometria ndahet nga cilesia eta: pesha = 2 ln(d) - ln(eta_j), keshtu qe e njejta gjeometri
    riperdoret per shume cifte (eta1, eta2) pa ripropaguar orbitat.

Ekuivalenca me UDP-ne zyrtare verifikohet ne experiments/verify_fast_udp.py.
"""
import math

import numpy as np
import scipy.spatial.distance
from numba import njit
from sgp4.api import WGS72, Satrec, SatrecArray

from .official import ROVERS_PATH, load_official_module
pk = load_official_module().pk

# Indekset e kromozomit
IDX_A1, IDX_E1, IDX_I1, IDX_W1, IDX_ETA1 = 0, 1, 2, 3, 4
IDX_A2, IDX_E2, IDX_I2, IDX_W2, IDX_ETA2 = 5, 6, 7, 8, 9
IDX_S1, IDX_P1, IDX_F1, IDX_S2, IDX_P2, IDX_F2 = 10, 11, 12, 13, 14, 15
IDX_ROVERS = slice(16, 20)

NF1 = 34.0          # normalizimi i f1 (nga UDP)
NF2 = 100000.0      # normalizimi i f2 (nga UDP)
NO_PATH = 1e4       # denimi per cift te palidhur (nga UDP)
REF_POINT = (1.2, 1.4)  # pika referuese e hypervolume-it ne rendin (f1, f2) (nga combine_scores)
SGP4_FAIL = [1e6, 1e6, 1e6, 1e6]  # kthehet nese SGP4 deshton (UDP zyrtare do te hidhte perjashtim)


@njit(cache=True)
def _geometry_kernel(pos, n1, n_rovers, los_min, eps_z):
    """Gjeometria e grafit per epokat 1..T-1.

    pos: (V, T, 3) pozitat [W1 | W2 | anijet-ame | roveret].
    Kthen:
      w0   (T-1, V, V): 2*ln(d) per ciftet e lidhura (simetrike),
      ex   (T-1, V, V): termi shtese i roverit 1/sin(pi/2 - theta_z) (0 per brinjet tjera),
      kind (T-1, V, V): 0 = s'ka brinje, 1 = brinje me eta1, 2 = brinje me eta2,
      dmin: gjatesia minimale e nje lidhjeje (per kufizimin e perplasjes).
    Kompleksiteti: Theta(T * V^2) kohe dhe hapesire.
    """
    V, T = pos.shape[0], pos.shape[1]
    w0 = np.zeros((T - 1, V, V))
    ex = np.zeros((T - 1, V, V))
    kind = np.zeros((T - 1, V, V), dtype=np.int8)
    dmin = np.inf
    for ep in range(1, T):
        t = ep - 1
        for i in range(V):
            xi, yi, zi = pos[i, ep, 0], pos[i, ep, 1], pos[i, ep, 2]
            ni2 = xi * xi + yi * yi + zi * zi
            ni = math.sqrt(ni2)
            for j in range(i):
                dx, dy, dz = pos[j, ep, 0] - xi, pos[j, ep, 1] - yi, pos[j, ep, 2] - zi
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                # line_of_sight(r1=pos[i], r2=pos[j]) dhe zenith_angle(src=pos[i], dst=pos[j])
                if d < 1e-6:
                    los = ni
                    cz = 0.0
                else:
                    h1 = (xi * dx + yi * dy + zi * dz) / d
                    arg = ni2 - h1 * h1
                    los = math.sqrt(arg) if arg > 1e-6 else 0.0
                    cz = (dx * xi + dy * yi + dz * zi) / (d * ni)
                if los >= los_min or cz > 0.0:
                    if d < dmin:
                        dmin = d
                    k = 1 if j < n1 else 2
                    if V - i <= n_rovers:  # i eshte rover
                        if cz >= eps_z:
                            ex[t, i, j] = 1.0 / math.sin(math.pi / 2 - math.acos(cz))
                            ex[t, j, i] = ex[t, i, j]
                        else:
                            k = 0  # shkelet kendi zenital -> s'ka brinje
                    if k != 0:
                        w = 2.0 * math.log(d) if d > 0.0 else -np.inf
                        w0[t, i, j] = w
                        w0[t, j, i] = w
                        kind[t, i, j] = k
                        kind[t, j, i] = k
    return w0, ex, kind, dmin


@njit(cache=True)
def _f1_kernel(w0, ex, kind, eta1, eta2, n_m, n_r):
    """Mesatarja e rrugeve me te shkurtra anije-ame -> rover mbi te gjitha epokat (pa normalizim /34).

    Dijkstra e dendur (me varg, pa heap) nga secili rover: O(V^2) per burim, pra
    O(T * n_r * V^2) gjithsej. Ndalet heret kur te gjitha anijet-ame jane mbyllur.

    Kthen edhe (h1, h2): numrin mesatar te brinjeve te tipit eta1 / eta2 ne rruget me te
    shkurtra. Per rruge te fiksuara vlen f1*34 = C - h1*ln(eta1) - h2*ln(eta2), pra (h1, h2)
    jane (minus) gradienti i f1 ndaj (ln eta1, ln eta2) -- perdoret nga kerkimi linjor i eta-ve.
    """
    Tm, V = w0.shape[0], w0.shape[1]
    le1, le2 = math.log(eta1), math.log(eta2)
    W = np.empty((V, V))
    dist = np.empty(V)
    done = np.zeros(V, dtype=np.bool_)
    c1 = np.zeros(V, dtype=np.int64)  # numri i brinjeve eta1 ne rrugen me te shkurter deri te nyja
    c2 = np.zeros(V, dtype=np.int64)  # numri i brinjeve eta2
    m0 = V - n_r - n_m  # indeksi i anijes se pare
    total = 0.0
    h1 = 0.0
    h2 = 0.0
    for t in range(Tm):
        # matrica e peshave per kete epoke
        for i in range(V):
            for j in range(V):
                k = kind[t, i, j]
                if k == 0:
                    W[i, j] = np.inf
                else:
                    w = w0[t, i, j] - (le1 if k == 1 else le2)
                    if w < 0.0:
                        w = 1e3  # mbrojtja e UDP-se per pesha negative
                    W[i, j] = w + ex[t, i, j]
        ep_sum = 0.0
        for r in range(V - n_r, V):
            for i in range(V):
                dist[i] = np.inf
                done[i] = False
                c1[i] = 0
                c2[i] = 0
            dist[r] = 0.0
            left = n_m
            while left > 0:
                u = -1
                best = np.inf
                for i in range(V):
                    if not done[i] and dist[i] < best:
                        best = dist[i]
                        u = i
                if u < 0:
                    break
                done[u] = True
                if m0 <= u < m0 + n_m:
                    left -= 1
                for v in range(V):
                    nd = best + W[u, v]
                    if nd < dist[v]:
                        dist[v] = nd
                        if kind[t, u, v] == 1:
                            c1[v] = c1[u] + 1
                            c2[v] = c2[u]
                        else:
                            c1[v] = c1[u]
                            c2[v] = c2[u] + 1
            for m in range(m0, m0 + n_m):
                if dist[m] < np.inf:
                    ep_sum += dist[m]
                    h1 += c1[m]
                    h2 += c2[m]
                else:
                    ep_sum += 1e4
        total += ep_sum / n_m / n_r
    norm = Tm * n_m * n_r
    return total / Tm, h1 / norm, h2 / norm


class Geometry:
    """Gjeometria e nje konfigurimi (gjithcka pervec eta1, eta2)."""
    __slots__ = ("w0", "ex", "kind", "dmin", "n1", "n2", "c_rover", "c_sat")

    def __init__(self, w0, ex, kind, dmin, n1, n2, c_rover):
        self.w0, self.ex, self.kind, self.dmin = w0, ex, kind, dmin
        self.n1, self.n2 = n1, n2
        self.c_rover = c_rover
        self.c_sat = 50.0 - dmin


class FastUDP:
    """UDP e shpejte me te njejtin nderfaqe pygmo si `constellation_udp` zyrtare."""

    def __init__(self, n_epochs=11):
        self._t0 = 10000
        self.n_epochs = n_epochs
        self._duration = 10
        jd0 = pk.epoch(self._t0, 'mjd2000').jd
        # per n_epochs=11 kjo eshte saktesisht rrjeta zyrtare (hap 1 vit); per vlera tjera
        # (eksperimenti i shkallezimit) e mbajme hapin 1-vjecar
        self.jds = jd0 + np.arange(n_epochs) * 365.25 if n_epochs != 11 else \
            np.linspace(jd0, jd0 + self._duration * 365.25, n_epochs)
        self.frs = self.jds * 0.0
        self._ep_ref_mjd2000 = pk.epoch_from_iso_string("19491231T000000").mjd2000
        self._sgp4_epoch = self._t0 - self._ep_ref_mjd2000

        moth = load_official_module().get_mothership_satellites()  # TLE-te zyrtare
        err, pos, _ = SatrecArray(moth).sgp4(self.jds, self.frs)
        assert np.all(err == 0)
        self.pos_m = pos
        self.n_motherships = len(moth)
        self.n_rovers = 4

        db = np.loadtxt(ROVERS_PATH)
        self.lambdas, self.phis = db[:, 0], db[:, 1]
        self.R_p = pk.EARTH_RADIUS / 1000.0
        self.LOS = 1.05 * pk.EARTH_RADIUS / 1000.0
        self.w_p = 7.29e-5
        self.eps_z = np.cos(np.pi / 3)
        self._mu_r3 = pk.MU_EARTH / pk.EARTH_RADIUS ** 3

        # Matrica 100x100 e distancave rover-rover, me formulen e sakte te UDP-se
        # (get_rover_constraint). Kufizimi behet nje kerkim ne tabele O(1).
        p = np.zeros((len(db), 3))
        p[:, 0] = np.sin(self.lambdas) * np.cos(self.phis)
        p[:, 1] = np.cos(self.lambdas) * np.cos(self.phis)
        p[:, 2] = np.sin(self.phis)

        def safe_arccos(u, v):
            ip = np.dot(u, v)
            if ip > 1:
                return 0
            if ip < -1:
                return np.pi
            return np.arccos(ip)
        self.rover_dist = scipy.spatial.distance.cdist(
            p, p, lambda u, v: pk.EARTH_RADIUS / 1000 * safe_arccos(u, v))

        # Pozitat e te 100 rovereve ne te gjitha epokat (construct_rover_pos), te cache-uara
        t = (self.jds - self.jds[0]) * 24 * 3600
        self.rover_pos = np.zeros((len(db), n_epochs, 3))
        for i, ti in enumerate(t):
            self.rover_pos[:, i, 0] = self.R_p * np.cos(self.lambdas) * np.cos(self.phis + self.w_p * ti)
            self.rover_pos[:, i, 1] = self.R_p * np.cos(self.lambdas) * np.sin(self.phis + self.w_p * ti)
            self.rover_pos[:, i, 2] = self.R_p * np.sin(self.lambdas)

        self.last_h = (0.0, 0.0)  # (h1, h2) e vleresimit te fundit
        self.n_evals = 0       # vleresime te plota (me propagim)
        self.n_eta_evals = 0   # vleresime vetem-eta (gjeometri e cache-uar)

    # ---- nderfaqja pygmo -------------------------------------------------
    def get_bounds(self):
        lb = [1.06, 0., 0., 0., 1.0] + [2.0, 0., 0., 0., 1.0] + [4, 2, 0] + [4, 2, 0] + [0, 0, 0, 0]
        ub = [1.8, 0.02, np.pi, 2 * np.pi, 1000.0] + [3.5, 0.1, np.pi, 2 * np.pi, 1000.0] \
            + [10, 10, 9] + [10, 10, 9] + [99, 99, 99, 99]
        return (lb, ub)

    def get_nix(self):
        return 10

    def get_nobj(self):
        return 2

    def get_nic(self):
        return 2

    # ---- ndertimi --------------------------------------------------------
    def _walker_pos(self, S, P, F, a, e, incl, w):
        """Pozitat (S*P, T, 3) te nje konstelacioni Walker; None nese SGP4 deshton."""
        mean_motion = np.sqrt(pk.MU_EARTH / a ** 3 / pk.EARTH_RADIUS ** 3)  # saktesisht si UDP (rendi i veprimeve ka rendesi)
        sats = []
        for i in range(P):
            for j in range(S):
                s = Satrec()
                s.sgp4init(WGS72, 'i', j + i * S, self._sgp4_epoch, 0.0, 0.0, 0.0, e, w, incl,
                           2 * np.pi / P / S * F * i + 2. * np.pi / S * j,
                           mean_motion * 60, 2. * np.pi / P * i)
                sats.append(s)
        err, pos, _ = SatrecArray(sats).sgp4(self.jds, self.frs)
        if not np.all(err == 0):
            return None
        return pos

    def rover_constraint(self, rovers):
        """3000 - distanca minimale mes 4 rovereve te zgjedhur (<= 0 eshte fizibile)."""
        r = [int(v) for v in rovers]
        m = np.inf
        for a in range(4):
            for b in range(a):
                d = self.rover_dist[r[a], r[b]]
                if d < m:
                    m = d
        return 3000.0 - m

    def positions(self, x):
        S1, P1, F1, S2, P2, F2 = (int(v) for v in x[10:16])
        p1 = self._walker_pos(S1, P1, F1, x[0], x[1], x[2], x[3])
        p2 = self._walker_pos(S2, P2, F2, x[5], x[6], x[7], x[8])
        if p1 is None or p2 is None:
            return None
        rov = self.rover_pos[np.asarray(x[16:20]).astype(int)]
        return np.concatenate((p1, p2, self.pos_m, rov))

    def geometry(self, x):
        """Gjeometria e kromozomit x (e pavarur nga eta1, eta2); None nese SGP4 deshton."""
        pos = self.positions(x)
        if pos is None:
            return None
        n1 = int(x[10]) * int(x[11])
        n2 = int(x[13]) * int(x[14])
        w0, ex, kind, dmin = _geometry_kernel(np.ascontiguousarray(pos), n1, self.n_rovers,
                                              self.LOS, self.eps_z)
        return Geometry(w0, ex, kind, dmin, n1, n2, self.rover_constraint(x[16:20]))

    def fitness_from_geometry(self, g, eta1, eta2, count=True):
        """[f1, f2, c_rover, c_sat] per nje gjeometri te gatshme dhe (eta1, eta2) te dhena."""
        if count:
            self.n_eta_evals += 1
        f1, h1, h2 = _f1_kernel(g.w0, g.ex, g.kind, eta1, eta2, self.n_motherships, self.n_rovers)
        self.last_h = (h1, h2)
        f2 = eta1 * g.n1 + eta2 * g.n2
        return [f1 / NF1, f2 / NF2, g.c_rover, g.c_sat]

    def fitness(self, x):
        """E njejta dalje si `constellation_udp.fitness`: [f1, f2, c_rover, c_sat]."""
        self.n_evals += 1
        g = self.geometry(x)
        if g is None:
            return list(SGP4_FAIL)
        return self.fitness_from_geometry(g, x[4], x[9], count=False)
