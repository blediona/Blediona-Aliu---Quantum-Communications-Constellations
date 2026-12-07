"""Analiza statistikore dhe grafiket e raportit.

Perdorimi: python experiments/analyze.py
Lexon results/runs/*.json (+ results/final/archive.json dhe results/tables/timing.json nese ekzistojne)
dhe prodhon:
  results/tables/summary.md / summary.json  - mesatarja, dev. standard, mediana, testet statistikore
  results/figures/*.png                     - boxplot, konvergjenca, frontet Pareto, koha vs madhesi
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qcc.pareto import REF, hv2d, nondominated_sorted, select_subset  # noqa: E402

RUNS = os.path.join(ROOT, "results", "runs")
FIG = os.path.join(ROOT, "results", "figures")
TAB = os.path.join(ROOT, "results", "tables")
OURS = "memetic"
# Rendi dhe ngjyrat jane te fiksuara per algoritem (ngjyra ndjek entitetin, jo rangun)
ORDER = ["memetic", "nsga2", "sms_emoa", "moead", "mhaco", "ws_greedy", "random"]
LABEL = {"memetic": "MA-SW (yni)", "nsga2": "NSGA-II", "sms_emoa": "SMS-EMOA", "moead": "MOEA/D",
         "mhaco": "MHACO", "ws_greedy": "Shuma e peshuar + greedy", "random": "Random search"}
COLOR = {"memetic": "#2a78d6", "nsga2": "#eb6834", "sms_emoa": "#1baf7a", "moead": "#eda100",
         "mhaco": "#e87ba4", "ws_greedy": "#008300", "random": "#6250d6"}
MARK = {"memetic": "o", "nsga2": "s", "sms_emoa": "^", "moead": "D", "mhaco": "v", "ws_greedy": "P", "random": "X"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
})


def load_runs():
    runs = {}
    for p in glob.glob(os.path.join(RUNS, "*.json")):
        r = json.load(open(p))
        runs.setdefault(r["algo"], []).append(r)
    for a in runs:
        runs[a].sort(key=lambda r: r["seed"])
    return {a: runs[a] for a in ORDER if a in runs}


def holm(pvals):
    """Korrigjimi Holm-Bonferroni per krahasime te shumefishta."""
    order = np.argsort(pvals)
    adj, m, run_max = np.empty(len(pvals)), len(pvals), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * pvals[i])
        adj[i] = min(1.0, run_max)
    return adj


def a12(x, y):
    """Madhesia e efektit Vargha-Delaney: P(X > Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x), np.asarray(y)
    return float((np.sum(x[:, None] > y[None, :]) + 0.5 * np.sum(x[:, None] == y[None, :])) / (len(x) * len(y)))


def stats_table(runs):
    hv = {a: np.array([r["hv_k"] for r in rs]) * 1e4 for a, rs in runs.items()}
    rows = []
    for a, v in hv.items():
        rows.append({"algo": a, "n": len(v), "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else 0.0,
                     "median": np.median(v), "min": v.min(), "max": v.max(),
                     "time_s": float(np.mean([r["time_s"] for r in runs[a]]))})
    tests = []
    if OURS in hv:
        others = [a for a in hv if a != OURS]
        p_mw, p_w = [], []
        for a in others:
            p_mw.append(stats.mannwhitneyu(hv[OURS], hv[a], alternative="two-sided").pvalue)
            n = min(len(hv[OURS]), len(hv[a]))
            d = hv[OURS][:n] - hv[a][:n]
            p_w.append(stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
        ah = holm(np.array(p_mw))
        for a, pm, pw, ph in zip(others, p_mw, p_w, ah):
            tests.append({"vs": a, "p_mannwhitney": pm, "p_mw_holm": ph, "p_wilcoxon": pw,
                          "A12": a12(hv[OURS], hv[a]), "diff_mean": hv[OURS].mean() - hv[a].mean()})
        groups = [hv[a] for a in hv]
        kw = stats.kruskal(*groups).pvalue if len(groups) > 2 else float("nan")
    else:
        kw = float("nan")
    return hv, rows, tests, kw


def write_summary(rows, tests, kw, budget):
    lines = [f"Buxheti: {budget:,} vleresime per ekzekutim; HV x 10000 mbi frontet e ruajtura me deri ne 100 pika.", "",
             "| Algoritmi | n | Mesatarja | Dev. std. | Mediana | Min | Max | Koha mes. (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["mean"]):
        lines.append(f"| {LABEL[r['algo']]} | {r['n']} | {r['mean']:.1f} | {r['std']:.1f} | {r['median']:.1f} | "
                     f"{r['min']:.1f} | {r['max']:.1f} | {r['time_s']:.0f} |")
    lines += ["", f"Kruskal-Wallis (te gjitha algoritmet): p = {kw:.3g}", "",
              "| MA-SW kundrejt | Diferenca e mesatares | Mann-Whitney U p | p (Holm) | Wilcoxon p | A12 |",
              "|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {LABEL[t['vs']]} | {t['diff_mean']:+.1f} | {t['p_mannwhitney']:.2e} | {t['p_mw_holm']:.2e} | "
                     f"{t['p_wilcoxon']:.2e} | {t['A12']:.2f} |")
    open(os.path.join(TAB, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({"rows": rows, "tests": tests, "kruskal_p": kw, "budget": budget},
              open(os.path.join(TAB, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


def fig_boxplot(hv):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [a for a in ORDER if a in hv][::-1]
    for i, a in enumerate(names):
        ax.boxplot(hv[a], positions=[i], orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=COLOR[a], alpha=0.35, edgecolor=COLOR[a]),
                   medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=COLOR[a]),
                   capprops=dict(color=COLOR[a]))
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(hv[a]))
        ax.scatter(hv[a], i + jit, s=18, color=COLOR[a], edgecolor=SURF, linewidth=0.6, zorder=3)
        ax.text(hv[a].max(), i + 0.33, f" mediana {np.median(hv[a]):.0f}", fontsize=8, color=INK2, va="center")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([LABEL[a] for a in names])
    ax.set_xlabel("Hypervolume × 10000 (më i lartë = më mirë)")
    ax.set_title("Hypervolume final sipas algoritmit (çdo pikë = një seed)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "boxplot_hv.png"), dpi=160)
    plt.close(fig)


def fig_convergence(runs):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    lo = np.inf
    for a, rs in runs.items():
        H = np.array([[h[1] for h in r["history"]] for r in rs]) * 1e4
        x = np.array([h[0] for h in rs[0]["history"]])
        med = np.median(H, axis=0)
        ax.fill_between(x, np.percentile(H, 25, axis=0), np.percentile(H, 75, axis=0), color=COLOR[a],
                        alpha=0.15, linewidth=0)
        ax.plot(x, med, color=COLOR[a], label=LABEL[a], marker=MARK[a], markevery=max(1, len(x) // 8), markersize=5)
        lo = min(lo, med[len(med) // 10])
    ax.set_ylim(bottom=lo * 0.98)
    ax.set_xlabel("Vlerësime të fitness-it")
    ax.set_ylabel("Hypervolume × 10000 (arkivi)")
    ax.set_title("Konvergjenca e hypervolume-it (mediana dhe brezi ndërkuartilor)")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence_hv.png"), dpi=160)
    plt.close(fig)


def fig_fronts(runs, final):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, logx in zip(axes, (False, True)):
        for a in [x for x in ORDER[::-1] if x in runs]:
            r = sorted(runs[a], key=lambda r: r["hv_k"])[len(runs[a]) // 2]  # seed-i median
            F = np.array(r["front_F"])
            if len(F):
                ax.step(F[:, 1], F[:, 0], where="pre", color=COLOR[a], label=LABEL[a], linewidth=1.6)
        if final is not None:
            ax.step(final[:, 1], final[:, 0], where="pre", color=INK, linewidth=2, label="MA-SW final (ishuj)")
        ax.plot([REF[1]], [REF[0]], marker="*", color=INK2, markersize=10, linestyle="none", label="pika referuese")
        ax.set_xlabel("f2: kostoja e infrastrukturës" + (" (shkallë log)" if logx else ""))
        ax.set_ylabel("f1: kostoja mesatare e komunikimit")
        if logx:
            ax.set_xscale("log")
        ax.set_title("Frontet Pareto (seed-i median)" if not logx else "E njëjta, me f2 logaritmike")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pareto_fronts.png"), dpi=160)
    plt.close(fig)


def fig_timing():
    p = os.path.join(TAB, "timing.json")
    if not os.path.exists(p):
        return
    T = json.load(open(p))
    c1, c2, c3, c4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

    def guide(ax, xs, ys, power, label):
        xs = np.array(xs, dtype=float)
        ax.plot(xs, ys[-1] * (xs / xs[-1]) ** power, color=INK2, linestyle=":", linewidth=1.2, label=label)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    A, B, C, D, E, Fm = (T[k] for k in "ABCDEF")
    ax = axes[0, 0]
    ax.loglog(A["V"], A["official"], marker="s", color=c2, label=f"UDP zyrtare (pjerrësia {A['slopes']['official']:.2f})")
    ax.loglog(A["V"], A["fast"], marker="o", color=c1, label=f"vlerësuesi ynë ({A['slopes']['fast']:.2f})")
    guide(ax, A["V"], A["official"], 2, "referenca V²")
    ax.set_xlabel("V (nyjet e grafit)"); ax.set_ylabel("sekonda"); ax.set_title("A. Një fitness kundrejt V"); ax.legend(fontsize=8)
    ax = axes[0, 1]
    for k, c, m, lab in (("sgp4", c3, "^", "SGP4"), ("geometry", c1, "o", "gjeometria"), ("dijkstra", c2, "s", "Dijkstra")):
        ax.loglog(A["V"], A[k], marker=m, color=c, label=f"{lab} ({A['slopes'][k]:.2f})")
    guide(ax, A["V"], A["dijkstra"], 2, "referenca V²")
    guide(ax, A["V"], A["sgp4"], 1, "referenca V")
    ax.set_xlabel("V"); ax.set_ylabel("sekonda"); ax.set_title("B. Komponentët e vlerësuesit tonë"); ax.legend(fontsize=8)
    ax = axes[0, 2]
    ax.loglog(B["T"], B["official"], marker="s", color=c2, label=f"UDP zyrtare ({B['slopes']['official']:.2f})")
    ax.loglog(B["T"], B["fast"], marker="o", color=c1, label=f"vlerësuesi ynë ({B['slopes']['fast']:.2f})")
    guide(ax, B["T"], B["official"], 1, "referenca T")
    ax.set_xlabel("T (epokat e vlerësuara)"); ax.set_ylabel("sekonda"); ax.set_title("C. Një fitness kundrejt T"); ax.legend(fontsize=8)
    ax = axes[1, 0]
    ax.loglog(C["N"], C["front"], marker="s", color=c2, label=f"një front i vetëm ({C['slopes']['front']:.2f})")
    ax.loglog(C["N"], C["random"], marker="o", color=c1, label=f"pika të rastit ({C['slopes']['random']:.2f})")
    guide(ax, C["N"], C["front"], 2, "referenca N²")
    ax.set_xlabel("N (popullata)"); ax.set_ylabel("sekonda"); ax.set_title("D. Renditja jo-e-dominuar"); ax.legend(fontsize=8)
    ax = axes[1, 1]
    ax.loglog(D["n"], D["hv2d"], marker="o", color=c1, label=f"hv2d ynë ({D['slopes']['hv2d']:.2f})")
    ax.loglog(D["n"], D["pygmo"], marker="s", color=c2, label=f"pygmo ({D['slopes']['pygmo']:.2f})")
    xs = np.array(D["n"], dtype=float)
    ax.plot(xs, D["hv2d"][-1] * (xs * np.log(xs)) / (xs[-1] * np.log(xs[-1])), color=INK2, linestyle=":",
            linewidth=1.2, label="referenca n log n")
    ax.set_xlabel("n (pikat)"); ax.set_ylabel("sekonda"); ax.set_title("E. Hypervolume 2D"); ax.legend(fontsize=8)
    ax = axes[1, 2]
    ax.loglog(E["n"], E["dp"], marker="s", color=c2, label=f"DP naive ({E['slopes']['dp']:.2f})")
    ax.loglog(E["n"], E["dp_fast"], marker="o", color=c1, label=f"DP përça-dhe-sundo ({E['slopes']['dp_fast']:.2f})")
    guide(ax, E["n"], E["dp"], 2, "referenca n²")
    guide(ax, E["n"], E["dp_fast"], 1, "referenca n")
    ax.set_xlabel("n (madhësia e arkivit)"); ax.set_ylabel("sekonda"); ax.set_title("F. Zgjedhja e 100 pikave (DP)"); ax.legend(fontsize=8)
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    for ax, ticks in ((axes[0, 0], [27, 50, 100, 211]), (axes[0, 1], [27, 50, 100, 211]),
                      (axes[0, 2], [2, 5, 10, 20, 40, 80]), (axes[1, 2], [200, 400, 800, 1600, 3200])):
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.suptitle("Koha e matur kundrejt madhësisë së hyrjes (shkallë log-log; në kllapa pjerrësia = eksponenti empirik)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(FIG, "timing_scaling.png"), dpi=160)
    plt.close(fig)


def fig_final(final_state):
    """Fronti final + lakorja e HV sipas raundeve + analiza e shumes se peshuar (pikat e mbeshtetura)."""
    F = np.array(final_state["F"])
    hv_all = hv2d(F)
    hv100, sel = select_subset(F, 100)
    # Kulmet e mbeshtjelleses konvekse te poshtme te frontit.
    # Pikat kolineare ndermjet kulmeve nuk perfshihen ne numerim.
    P = F[nondominated_sorted(F)]
    hull = []
    for p in P:
        while len(hull) >= 2:
            a = hull[-1] - hull[-2]
            b = p - hull[-2]
            cross = a[0] * b[1] - a[1] * b[0]
            if cross > 0:
                break
            hull.pop()
        hull.append(p)
    hull = np.array(hull)
    info = {"hv_archive": hv_all, "hv100": hv100, "n_archive": len(F), "n_supported": len(hull),
            "hv_supported": hv2d(hull)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.step(F[:, 1], F[:, 0], where="pre", color="#9ec5f4", linewidth=1.2, label=f"arkivi ({len(F)} pika)")
    ax.scatter(F[sel, 1], F[sel, 0], s=16, color="#2a78d6", zorder=4, label="100 pika të zgjedhura nga arkivi (DP)")
    ax.scatter(hull[:, 1], hull[:, 0], s=30, facecolor="none", edgecolor="#eb6834", linewidth=0.8, zorder=3,
               label=f"kulmet e mbështjellëses së poshtme ({len(hull)})")
    ax.set_xscale("log"); ax.set_xlabel("f2 (shkallë log)"); ax.set_ylabel("f1")
    ax.set_title("Fronti final Pareto"); ax.legend(fontsize=8)
    ax = axes[1]
    log = final_state["log"]
    ax.plot([l["evals"] / 1e6 for l in log], [l["hv_archive"] * 1e4 for l in log], marker="o", color="#2a78d6")
    for l in log:
        ax.annotate(f"{l['hv_archive'] * 1e4:.1f}", (l["evals"] / 1e6, l["hv_archive"] * 1e4),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("Vlerësime gjithsej (milionë)"); ax.set_ylabel("Hypervolume × 10000 (arkivi)")
    ax.set_title("Ekzekutimi final: HV sipas raundeve të migrimit")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "final_front.png"), dpi=160)
    plt.close(fig)
    json.dump(info, open(os.path.join(TAB, "final_info.json"), "w"), indent=1)
    print("final:", info)
    return F[sel]


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    final_sel = None
    fp = os.path.join(ROOT, "results", "final", "current_archive.json")
    if not os.path.exists(fp):
        fp = os.path.join(ROOT, "results", "final", "archive.json")
    if os.path.exists(fp):
        final_sel = fig_final(json.load(open(fp)))
    runs = load_runs()
    if runs:
        hv, rows, tests, kw = stats_table(runs)
        write_summary(rows, tests, kw, next(iter(runs.values()))[0]["budget"])
        fig_boxplot(hv)
        fig_convergence(runs)
        fig_fronts(runs, final_sel)
    fig_timing()
