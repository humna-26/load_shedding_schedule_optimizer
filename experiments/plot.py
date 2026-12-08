"""Figures from results/*.csv -> figures/*.png.

    python -m experiments.plot [results_dir] [figures_dir]
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .aggregate import (drop_unsolved, e4_cumulative, e5_burden, load,  # noqa: E402
                        order_key, per_instance, unsolved_instances)

STYLE = {  # consistent colour + marker per solver across all figures
    "static": ("#7f7f7f", "s"), "round_robin": ("#bcbd22", "D"), "random": ("#c49c94", "v"),
    "greedy": ("#1f77b4", "o"), "ls_hill": ("#2ca02c", "^"), "ls_sa": ("#d62728", "*"),
    "ilp_gini": ("#9467bd", "P"), "ilp_range": ("#ff7f0e", "X"),
    # 8-core variants: darker shade of the 1-core colour, hollow-looking markers
    "ls_hill_x8": ("#145214", "<"), "ls_sa_x8": ("#7f1010", "p"),
    "ilp_gini_8w": ("#4b2a6b", "h"), "ilp_range_8w": ("#a64f00", "d"),
}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 9, "figure.dpi": 150})


def st(s):
    return STYLE.get(s, ("#333333", "o"))


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def f1(q, out, exp="E1", fname="F1_objective_vs_n.png",
       title="F1: Objective vs instance size (E1, D=1, mean ± std over seeds)"):
    e1 = q[(q.experiment == exp) & q.feasible]
    if e1.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for s in sorted(e1.solver.unique(), key=order_key):
        g = e1[e1.solver == s].groupby("n")["objective"].agg(["mean", "std"]).reset_index()
        lo = np.minimum(g["std"].fillna(0), g["mean"] * 0.95)
        c, m = st(s)
        ax.errorbar(g["n"], g["mean"], yerr=[lo, g["std"].fillna(0)], label=s, color=c,
                    marker=m, capsize=3, lw=1.5, ms=7)
    ax.set(xscale="log", yscale="log", xlabel="number of feeders n (log)",
           ylabel="objective = Gini + λ·overshoot/ΣS (log)",
           title=title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(ncol=2)
    return _save(fig, out, fname)


def f2(q, out):
    d = q[(q.experiment == "E6a") & q.feasible]
    if d.empty:
        return None
    ns = sorted(d.n.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(6.5 * len(ns), 5), squeeze=False)
    for ax, n in zip(axes[0], ns):
        g = d[d.n == n]
        for s in sorted(g.solver.unique(), key=order_key):
            gs = g[g.solver == s].groupby("lam")[["gini", "overshoot_mw"]].mean().reset_index()
            c, m = st(s)
            if s in ("static", "round_robin", "random"):
                ax.scatter(gs.overshoot_mw, gs.gini, color=c, marker=m, s=90, label=f"{s} (baseline)",
                           edgecolor="k", zorder=3)
                continue
            ax.plot(gs.overshoot_mw, gs.gini, color=c, lw=1, alpha=0.6)
            ax.scatter(gs.overshoot_mw, gs.gini, color=c, marker=m,
                       s=30 + 25 * np.log10(gs.lam / gs.lam.min() * 10), label=s, zorder=3)
            for _, r in gs.iterrows():
                ax.annotate(f"λ={r.lam:g}", (r.overshoot_mw, r.gini), fontsize=7,
                            xytext=(3, 3), textcoords="offset points", color=c)
        ax.set(xlabel="total overshoot (MW, summed over slots)", ylabel="Gini of shed hours",
               title=f"F2: Gini vs overshoot trade-off, n={n} (E6a, mean over seeds)")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    return _save(fig, out, "F2_pareto_gini_overshoot.png")


def f3(df, out):
    e3 = df[(df.experiment == "E3") & (df.D == 1) & (df.solver != "ls_sa")]
    e2b = df[df.experiment == "E2b"]
    if e3.empty and e2b.empty:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for s in sorted(e3.solver.unique(), key=order_key):
        g = e3[e3.solver == s].groupby("n")["runtime_s"].agg(["mean", "std"]).reset_index()
        c, m = st(s)
        a1.errorbar(g.n, g["mean"], yerr=g["std"].fillna(0), label=s, color=c, marker=m, capsize=3)
    a1.set(xscale="log", yscale="log", xlabel="number of feeders n (log)", ylabel="runtime (s, log)",
           title="F3a: Constructive heuristics runtime vs n (E3, D=1, jobs=1)")
    a1.grid(True, which="both", alpha=0.3)
    a1.legend()
    for s in ("ilp_gini", "ilp_range"):
        g = e2b[e2b.solver == s].sort_values("n")
        if g.empty:
            continue
        c, m = st(s)
        a2.plot(g.n, g.n_vars, color=c, marker=m, label=f"{s}: variables")
        a2.plot(g.n, g.extra.map(lambda e: e.get("n_constraints", np.nan)), color=c, marker=m,
                ls="--", label=f"{s}: constraints")
    a2.set(xscale="log", yscale="log", xlabel="number of feeders n (log)",
           ylabel="model size (count, log)", title="F3b: CP-SAT model size vs n (E2b, H=24)")
    a2.grid(True, which="both", alpha=0.3)
    a2.legend()
    return _save(fig, out, "F3_runtime_and_model_size.png")


def f4(df, out):
    d = df[df.experiment == "E2a"]
    if d.empty:
        return None
    lim = d.budget_s.max()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    opt = d[d.status == "OPTIMAL"]
    to = d[~d.status.isin(["OPTIMAL", "INFEASIBLE"])]
    inf = d[d.status == "INFEASIBLE"]
    rng = np.random.default_rng(0)
    jit = lambda k: rng.uniform(-0.25, 0.25, k)  # noqa: E731
    ax.scatter(opt.n + jit(len(opt)), opt.runtime_s, color=st("ilp_gini")[0], label="proved optimal",
               zorder=3)
    if len(to):
        ax.scatter(to.n + jit(len(to)), np.full(len(to), lim), marker="x", color="k", s=60,
                   label=f"no proof within {lim:g} s", zorder=3)
    if len(inf):
        ax.scatter(inf.n + jit(len(inf)), inf.runtime_s, marker="s", facecolor="none",
                   edgecolor="r", label="proved infeasible", zorder=3)
    med = d.groupby("n").apply(lambda g: g[g.status == "OPTIMAL"].runtime_s.median()
                               if (g.status == "OPTIMAL").mean() >= 0.5 else np.nan,
                               include_groups=False)
    ax.plot(med.index, med.values, color=st("ilp_gini")[0], lw=1.5, label="median proof time")
    share = d.groupby("n").apply(lambda g: (~g.status.isin(["OPTIMAL", "INFEASIBLE"])).mean(),
                                 include_groups=False)
    for n, s in share.items():
        ax.annotate(f"{s:.0%}\nno proof", (n, lim * 1.6), ha="center", fontsize=8)
    ax.axhline(lim, color="k", ls=":", lw=1)
    ax.set(yscale="log", ylim=(None, lim * 4), xlabel="number of feeders n (H=8 slots)",
           ylabel="CP-SAT solve time (s, log)",
           title="F4: ILP (gini model) time to prove optimality (E2a, 1 worker)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    return _save(fig, out, "F4_ilp_proof_time.png")


def f5(q, rd, out):
    e4 = e4_cumulative(q, rd)
    if e4.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for s in sorted(e4.solver.unique(), key=order_key):
        g = e4[e4.solver == s].groupby("day")["gini"].agg(["mean", "std"]).reset_index()
        c, m = st(s)
        ax.errorbar(g.day, g["mean"], yerr=g["std"].fillna(0), label=s, color=c, marker=m, capsize=3)
    n, D = q[q.experiment == "E4"].n.iloc[0], q[q.experiment == "E4"].D.iloc[0]
    ax.set(xlabel="day d", ylabel="Gini of cumulative shed hours through day d",
           title=f"F5: Cumulative fairness over the week (E4, n={n}, D={D}, mean ± std)")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return _save(fig, out, "F5_cumulative_gini_by_day.png")


def f6(q, rd, out):
    e5 = e5_burden(q, rd)
    if e5.empty:
        return None
    ns = sorted(e5.n.unique())
    classes = ["industrial", "residential", "critical"]
    ccol = {"industrial": "#8c564b", "residential": "#17becf", "critical": "#e377c2"}
    fig, axes = plt.subplots(1, len(ns), figsize=(7 * len(ns), 5), squeeze=False)
    for ax, n in zip(axes[0], ns):
        g = e5[e5.n == n]
        solvers = sorted(g.solver.unique(), key=order_key)
        x = np.arange(len(solvers))
        w = 0.27
        for k, c in enumerate(classes):
            gc = g[g["class"] == c]
            per_seed = gc.groupby(["solver", "seed"])["mean_shed_h"].mean().reset_index()
            st_ = per_seed.groupby("solver")["mean_shed_h"].agg(["mean", "std"]).reindex(solvers)
            ax.bar(x + (k - 1) * w, st_["mean"], w, yerr=st_["std"].fillna(0), label=c,
                   color=ccol[c], capsize=2)
        ax.set_xticks(x, solvers, rotation=30, ha="right")
        ax.set(ylabel="mean shed hours per feeder (h)",
               title=f"F6: Burden by feeder class, n={n} (E5, D=1, mean ± std)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
    return _save(fig, out, "F6_burden_by_class.png")


def f7(q, out):
    e1 = q[q.experiment == "E1"]
    if e1.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 5))
    ns = sorted(e1.n.unique())
    rng = np.random.default_rng(1)
    for k, (a, b, lab, col) in enumerate([("ls_sa", "ilp_best", "ls_sa − best ILP", "#d62728"),
                                         ("greedy", "ls_sa", "greedy − ls_sa", "#1f77b4")]):
        first = True
        for i, n in enumerate(ns):
            g = e1[e1.n == n]
            sa, sb = per_instance(g, a), per_instance(g, b)
            common = sa.index.intersection(sb.index)
            dlt = (sa[common] - sb[common])
            dlt = dlt[np.isfinite(dlt)]
            if dlt.empty:
                continue
            xs = i + (k - 0.5) * 0.35 + rng.uniform(-0.08, 0.08, len(dlt))
            ax.scatter(xs, dlt, color=col, s=22, alpha=0.8, label=lab if first else None)
            ax.hlines(dlt.median(), i + (k - 0.5) * 0.35 - 0.12, i + (k - 0.5) * 0.35 + 0.12,
                      color=col, lw=2)
            first = False
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(ns)), [str(n) for n in ns])
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set(xlabel="number of feeders n", ylabel="paired objective difference (symlog)",
           title="F7: Paired differences per instance (E1; below 0 = first is better; bar = median)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    return _save(fig, out, "F7_paired_differences.png")


def plot_all(results_dir="results", figures_dir="figures") -> list[str]:
    df = load(results_dir)
    q = drop_unsolved(df, unsolved_instances(df))
    paths = [f1(q, figures_dir), f2(q, figures_dir), f3(df, figures_dir), f4(df, figures_dir),
             f5(q, results_dir, figures_dir), f6(q, results_dir, figures_dir), f7(q, figures_dir)]
    return [p for p in paths if p]


# ====================================================================== v2 (session 6)
def f5_v2(q, rd, out):
    e4 = e4_cumulative(q, rd)
    if e4.empty:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for s in sorted(e4.solver.unique(), key=order_key):
        c, m = st(s)
        for ax, col in ((a1, "gini"), (a2, "day_gini")):
            g = e4[e4.solver == s].groupby("day")[col].agg(["mean", "std"]).reset_index()
            sd = g["std"].fillna(0)
            lo = np.minimum(sd, g["mean"] * 0.9)            # keep bars above 0 on a log axis
            ax.errorbar(g.day, g["mean"], yerr=[lo, sd], label=s, color=c, marker=m,
                        capsize=3)
    n, D = q[q.experiment == "E4"].n.iloc[0], q[q.experiment == "E4"].D.iloc[0]
    a1.set(xlabel="day d", ylabel="Gini of cumulative shed hours through day d",
           title=f"F5a: Cumulative fairness (E4, n={n}, D={D}, mean ± std)")
    a2.set(xlabel="day d", ylabel="Gini of shed hours within day d only",
           title="F5b: Interim (per-day) fairness (E4)")
    for ax in (a1, a2):
        ax.set_yscale("log")
        ax.set_xticks(sorted(e4.day.unique()))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    a1.set_ylabel("Gini of cumulative shed hours through day d (log)")
    a2.set_ylabel("Gini of shed hours within day d only (log)")
    return _save(fig, out, "F5_cumulative_gini_by_day.png")


def f7_v2(q, out, ls1):
    panels = [("E1", "1 core (E1)", [(ls1, "ilp_best", f"{ls1} − best ILP (1 core)", st(ls1)[0]),
                                     ("greedy", ls1, f"greedy − {ls1}", st("greedy")[0])]),
              ("E1mc", "8 cores (E1mc)",
               [("ls_sa_x8", "ilp_best_8w", "ls_sa_x8 − best ILP 8w", st("ls_sa_x8")[0]),
                ("ls_hill_x8", "ilp_best_8w", "ls_hill_x8 − best ILP 8w", st("ls_hill_x8")[0])])]
    panels = [p for p in panels if (q.experiment == p[0]).any()]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 5), squeeze=False)
    rng = np.random.default_rng(1)
    for ax, (exp, ttl, pairs) in zip(axes[0], panels):
        d = q[q.experiment == exp]
        ns = sorted(d.n.unique())
        for k, (a, b, lab, col) in enumerate(pairs):
            first = True
            for i, n in enumerate(ns):
                g = d[d.n == n]
                sa, sb = per_instance(g, a), per_instance(g, b)
                common = sa.index.intersection(sb.index)
                dlt = (sa[common] - sb[common])
                dlt = dlt[np.isfinite(dlt)]
                if dlt.empty:
                    continue
                x0 = i + (k - 0.5) * 0.35
                ax.scatter(x0 + rng.uniform(-0.08, 0.08, len(dlt)), dlt, color=col, s=22,
                           alpha=0.8, label=lab if first else None)
                ax.hlines(dlt.median(), x0 - 0.12, x0 + 0.12, color=col, lw=2)
                first = False
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set(xlabel="number of feeders n", ylabel="paired objective difference (symlog)",
               title=f"F7: Paired differences, {ttl}; < 0 = first better, bar = median")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    return _save(fig, out, "F7_paired_differences.png")


def f8(tuning_dir, out):
    from experiments.tuning import load_tuning, select
    try:
        d = load_tuning(tuning_dir)
        s = select(tuning_dir)
    except FileNotFoundError:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [4, 9]})
    for ax, solvers, win, ttl in ((axes[0], ["greedy"], s["greedy_winner"], "greedy variants"),
                                  (axes[1], ["ls_sa", "ls_hill"], s["ls_winner"],
                                   "local search (mode, accept0, cooling)")):
        g = d[d.solver.isin(solvers)]
        cfgs = list(g.groupby("config")["objective"].mean().sort_values().index)
        x = np.arange(len(cfgs))
        for k, (n, col) in enumerate(((50, "#6baed6"), (200, "#08519c"))):
            st_ = g[g.n == n].groupby("config")["objective"].agg(["mean", "std"]).reindex(cfgs)
            ax.bar(x + (k - 0.5) * 0.38, st_["mean"], 0.38, yerr=st_["std"].fillna(0),
                   color=col, capsize=2, label=f"n={n} (10 seeds)")
        labels = [c.replace("continue_bonus=", "cb=").replace("tiebreak=", "")
                  .replace("cooling=", "cool=").replace("ls_sa", "sa").replace("ls_hill", "hill")
                  + (" ★" if c == win else "") for c in cfgs]
        ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
        ax.set(ylabel="true objective (mean ± std over seeds 0-9)",
               title=f"F8: Tuning — {ttl}; ★ = frozen default")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
    return _save(fig, out, "F8_tuning.png")


def plot_v2(results_dir="results_v2", figures_dir="figures_v2", tuning_dir="results",
            old_figures="figures") -> list[str]:
    import shutil
    from experiments.run_v2 import ls_frozen
    df = load(results_dir)
    q = drop_unsolved(df, unsolved_instances(df))
    paths = [f1(q, figures_dir, "E1", "F1_objective_vs_n.png",
                "F1: Objective vs n, 1 core (E1, D=1, mean ± std over seeds)"),
             f1(q, figures_dir, "E1mc", "F1mc_objective_vs_n_8cores.png",
                "F1mc: Objective vs n, 8 cores (E1mc: ILP 8 workers vs LS x8)"),
             f2(q, figures_dir), f5_v2(q, results_dir, figures_dir),
             f6(q, results_dir, figures_dir), f7_v2(q, figures_dir, ls_frozen()),
             f8(tuning_dir, figures_dir)]
    os.makedirs(figures_dir, exist_ok=True)
    for fn in ("F3_runtime_and_model_size.png", "F4_ilp_proof_time.png"):
        src = os.path.join(old_figures, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(figures_dir, fn))
            paths.append(os.path.join(figures_dir, fn))
    with open(os.path.join(figures_dir, "NOTE.md"), "w", encoding="utf-8") as f:
        f.write("F3 and F4 are copied from figures/ (session 5, results/, seeds 100+): E2 (ILP "
                "hardness) and E3 (heuristic runtimes) were not re-run in session 6. All other "
                f"figures come from {results_dir}/ (test seeds 200+) and {tuning_dir}/tuning.csv "
                "(F8, seeds 0-9).\n")
    return [p for p in paths if p]


if __name__ == "__main__":
    rd = sys.argv[1] if len(sys.argv) > 1 else "results"
    v2 = "v2" in os.path.basename(os.path.normpath(rd))
    fd = sys.argv[2] if len(sys.argv) > 2 else (
        ("figures_v2_quick" if "quick" in rd else "figures_v2") if v2 else
        ("figures_quick" if "quick" in rd else "figures"))
    for p in (plot_v2(rd, fd) if v2 else plot_all(rd, fd)):
        print(p)
