"""Aggregate results/*.csv into results/summary.md and results/tables/*.csv.

    python -m experiments.aggregate [results_dir]
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

QUALITY_EXPERIMENTS = ("E1", "E1mc", "E4", "E5", "E6a", "E6b", "E6c", "E6d")
SOLVER_ORDER = ["static", "round_robin", "random", "greedy", "ls_hill", "ls_sa",
                "ilp_gini", "ilp_range", "ls_hill_x8", "ls_sa_x8", "ilp_gini_8w",
                "ilp_range_8w"]
BEST_GROUPS = {"ilp_best": ["ilp_gini", "ilp_range"],
               "ilp_best_8w": ["ilp_gini_8w", "ilp_range_8w"]}


# ------------------------------------------------------------------ loading
def load(results_dir: str) -> pd.DataFrame:
    frames = []
    for fn in sorted(os.listdir(results_dir)):
        if fn.endswith(".csv") and not fn.startswith("tuning"):
            f = pd.read_csv(os.path.join(results_dir, fn), dtype={"options": str, "extra": str, "error": str, "status": str},
                            keep_default_na=False, na_values=[""])
            # Stringify per file: concatenating a bool column with an all-NaN one
            # (e.g. E2b rows, which have no feasibility) turns True into 1.0 in
            # pandas >= 2.1, and the "True" test below would then fail.
            f["feasible"] = f["feasible"].astype(str)
            frames.append(f)
    if not frames:
        raise FileNotFoundError(f"no CSV files in {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["options"] = df["options"].fillna("")
    df["feasible"] = df["feasible"].astype(str) == "True"
    df["status"] = df["status"].fillna("")
    for c in ("gini", "weighted_gini", "max_shed_h", "min_shed_h", "overshoot_mw", "unmet_mw",
              "objective", "runtime_s", "gap", "n_vars", "iters", "lam", "budget_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["extra"] = df["extra"].fillna("").map(lambda s: json.loads(s) if s else {})
    df["variant"] = np.where(df["options"] != "", df["solver"] + "[" + df["options"] + "]",
                             df["solver"])
    return df


def unsolved_instances(df: pd.DataFrame) -> pd.DataFrame:
    q = df[df["experiment"].isin(QUALITY_EXPERIMENTS)]
    g = q.groupby(["experiment", "n", "D", "seed"])["feasible"].any().reset_index()
    return g[~g["feasible"]].drop(columns="feasible")


def drop_unsolved(df: pd.DataFrame, uns: pd.DataFrame) -> pd.DataFrame:
    if uns.empty:
        return df
    k = df.set_index(["experiment", "n", "D", "seed"]).index
    bad = uns.set_index(["experiment", "n", "D", "seed"]).index
    return df[~k.isin(bad)]


# ------------------------------------------------------------------ helpers
def md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df.empty:
        return "_(no data)_\n"
    cols = list(df.columns)

    def f(v):
        if isinstance(v, (float, np.floating)):
            if math.isnan(v):
                return "–"
            if math.isinf(v):
                return "inf"
            return format(v, floatfmt)
        return str(v)

    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def pm(mean, std, fmt=".4f"):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "–"
    s = "" if std is None or math.isnan(std) else f" ± {std:{fmt}}"
    return f"{mean:{fmt}}{s}"


def order_key(s: str) -> int:
    base = s.split("[")[0]
    return SOLVER_ORDER.index(base) if base in SOLVER_ORDER else 99


def save(tables_dir, name, df):
    os.makedirs(tables_dir, exist_ok=True)
    df.to_csv(os.path.join(tables_dir, f"{name}.csv"), index=False)


# ------------------------------------------------------------------ sections
def quality_table(d: pd.DataFrame, by=("n",), solver_col="solver") -> pd.DataFrame:
    rows = []
    for keys, g in d.groupby(list(by) + [solver_col]):
        f = g[g["feasible"]]
        rows.append({**dict(zip(list(by) + ["solver"], keys)),
                     "runs": len(g), "feasible_rate": f"{len(f) / len(g):.2f}",
                     "objective": pm(f["objective"].mean(), f["objective"].std()),
                     "gini": f["gini"].mean(), "overshoot_mw": f["overshoot_mw"].mean(),
                     "runtime_s": g["runtime_s"].mean()})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["_o"] = out["solver"].map(order_key)
        out = out.sort_values(list(by) + ["_o"]).drop(columns="_o")
    return out


def per_instance(d: pd.DataFrame, solver: str) -> pd.Series:
    if solver in BEST_GROUPS:
        g = d[d["solver"].isin(BEST_GROUPS[solver])]
        return g.groupby("seed")["objective"].min()
    return d[d["solver"] == solver].set_index("seed")["objective"]


def paired_stats(d: pd.DataFrame, a: str, b: str) -> dict:
    from scipy.stats import wilcoxon
    sa, sb = per_instance(d, a), per_instance(d, b)
    common = sa.index.intersection(sb.index)
    if len(common) == 0:
        return None
    va, vb = sa[common], sb[common]
    win = float((va < vb).mean())
    both = np.isfinite(va) & np.isfinite(vb)
    diff = (va - vb)[both]
    k = int(both.sum())
    if k < 5:
        p = f"n/a ({k} pairs < 5)"
    elif np.allclose(diff, 0):
        p = "1 (all ties)"
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = f"{wilcoxon(diff).pvalue:.3g}"
    return {"pair": f"{a} vs {b}", "instances": len(common), "both_feasible": k,
            "first_wins": f"{win:.2f}", "mean_diff": diff.mean() if k else math.nan, "wilcoxon_p": p}


def e4_cumulative(df: pd.DataFrame, results_dir: str) -> pd.DataFrame:
    from loadshed import generate_instance, gini, weighted_gini
    rows = []
    for _, r in df[df["experiment"] == "E4"].iterrows():
        fn = r["extra"].get("solution_file")
        if not fn:
            continue
        x = load_x(results_dir, fn)
        inst = generate_instance(int(r["n"]), D=int(r["D"]), seed=int(r["seed"]))
        nc = inst.noncritical_mask
        for d in range(1, int(r["D"]) + 1):
            h = x[:, :24 * d].sum(axis=1)[nc]
            hd = x[:, 24 * (d - 1):24 * d].sum(axis=1)[nc]
            rows.append({"solver": r["solver"], "seed": r["seed"], "day": d,
                         "feasible": r["feasible"], "gini": gini(h),
                         "weighted_gini": weighted_gini(h, inst.consumers[nc]),
                         "day_gini": gini(hd)})
    return pd.DataFrame(rows)


def load_x(results_dir, fn):
    z = np.load(os.path.join(results_dir, "solutions", fn))
    shape = tuple(z["shape"])
    return np.unpackbits(z["x"], axis=1, count=shape[1]).astype(bool)


def e5_burden(df: pd.DataFrame, results_dir: str) -> pd.DataFrame:
    from loadshed import CLASSES, generate_instance
    rows = []
    for _, r in df[df["experiment"] == "E5"].iterrows():
        fn = r["extra"].get("solution_file")
        if not fn:
            continue
        x = load_x(results_dir, fn)
        inst = generate_instance(int(r["n"]), D=int(r["D"]), seed=int(r["seed"]))
        crit = inst.critical_mask
        assert not x[crit].any(), f"critical feeder shed in {fn}"
        hours = x.sum(axis=1)
        mwh = (inst.L * x).sum(axis=1)
        cls = np.array(inst.cls)
        for c in CLASSES:
            m = cls == c
            if not m.any():
                continue
            rows.append({"n": r["n"], "solver": r["solver"], "seed": r["seed"], "class": c,
                         "feasible": r["feasible"], "mean_shed_h": hours[m].mean(),
                         "mwh_per_1000_consumers": 1000 * mwh[m].sum() / inst.consumers[m].sum()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def ilp_vs_greedy(qq: pd.DataFrame) -> pd.DataFrame:
    """Per (experiment, n, solver, options): ILP fallbacks and runs identical to greedy."""
    ilp = qq[qq["solver"].str.startswith("ilp_")]
    if ilp.empty:
        return pd.DataFrame()
    g = qq[(qq["solver"] == "greedy") & (qq["options"].fillna("") == "")]
    g1 = g[g["experiment"] == "E1"]
    key = ["experiment", "n", "D", "seed", "lam"]
    gm = {tuple(r[k] for k in key): r["objective"] for _, r in g.iterrows()}
    rows = []
    for (e, n, s, o), d in ilp.groupby(["experiment", "n", "solver", ilp["options"].fillna("")]):
        same = 0
        for _, r in d.iterrows():
            ref = gm.get(tuple(r[k] for k in key))
            if ref is None:  # e.g. E6d: compare to the E1 greedy run on the same instance
                m = g1[(g1.n == r.n) & (g1.D == r.D) & (g1.seed == r.seed) & (g1.lam == r.lam)]
                ref = m["objective"].iloc[0] if len(m) else None
            if ref is not None and (r["objective"] == ref or abs(r["objective"] - ref) < 1e-12):
                same += 1
        rows.append({"experiment": e, "n": n, "solver": s + (f"[{o}]" if o else ""),
                     "runs": len(d),
                     "fallback": int((d["fallback"].astype(str) == "True").sum()),
                     "same_as_greedy": same,
                     "statuses": ", ".join(f"{k}:{v}" for k, v in
                                           d["status"].value_counts().items())})
    t = pd.DataFrame(rows)
    return t.sort_values(["experiment", "n", "solver"]).reset_index(drop=True)


def aggregate(results_dir: str = "results") -> str:
    df = load(results_dir)
    tables = os.path.join(results_dir, "tables")
    uns = unsolved_instances(df)
    q = drop_unsolved(df, uns)
    md = [f"# Results summary ({results_dir})\n",
          "All objectives are the true objective `gini + lam * overshoot / sum(S)` from "
          "`evaluate()` (lam = 1 unless stated). Quality means and stds are over feasible runs "
          "only; `feasible_rate` is over all runs on solved instances. Every solver ran "
          "single-threaded (ILP num_workers=1), with parallel processes; timings are "
          "therefore slightly pessimistic for all solvers alike. Seeds 100+ (fresh, not used "
          "for tuning).\n"]

    md.append("## Unsolved instances\n")
    md.append("Instances where no solver in the experiment produced a feasible schedule; "
              "they are excluded from all quality aggregates.\n")
    md.append(md_table(uns) if not uns.empty else "_None._\n")
    save(tables, "unsolved_instances", uns)

    errs = df[df["status"] == "error"]
    md.append(f"\n## Errors\n\n{len(errs)} job(s) with status=error.\n")
    if len(errs):
        md.append(md_table(errs[["experiment", "n", "D", "seed", "solver", "options", "error"]]))

    # ---- E1
    e1 = q[q["experiment"] == "E1"]
    if not e1.empty:
        md.append("\n## E1 — quality vs size (D=1)\n")
        t = quality_table(e1)
        save(tables, "e1_quality", t)
        for n, g in t.groupby("n"):
            md.append(f"\n### n = {n}\n")
            md.append(md_table(g.drop(columns="n")))
        md.append("\n### Paired comparisons per n\n")
        md.append("`first_wins` = fraction of instances where the first solver has a strictly "
                  "lower objective (an infeasible run counts as +inf). `mean_diff` = mean of "
                  "(first − second) over instances where both are feasible (negative: first is "
                  "better). Wilcoxon signed-rank test (two-sided) on the same pairs. "
                  "`ilp_best` = per-instance best of ilp_gini and ilp_range.\n")
        prow = []
        for n, g in e1.groupby("n"):
            for a, b in [("ls_sa", "ilp_best"), ("ls_sa", "greedy"), ("ls_hill", "ls_sa"),
                         ("ilp_best", "greedy")]:
                st = paired_stats(g, a, b)
                if st:
                    prow.append({"n": n, **st})
        pt = pd.DataFrame(prow)
        save(tables, "e1_paired", pt)
        md.append(md_table(pt))
        md.append("\n### Best solver by n\n")
        md.append("Lowest mean objective among solvers that were feasible on every solved "
                  "instance of that size (and, for reference, regardless of feasibility rate).\n")
        brow = []
        for n, g in e1.groupby("n"):
            stats = []
            for s, gs in g.groupby("solver"):
                f = gs[gs["feasible"]]
                stats.append((s, len(f) == len(gs), f["objective"].mean() if len(f) else math.inf))
            full = [x for x in stats if x[1]]
            b1 = min(full, key=lambda x: x[2]) if full else (None, None, math.nan)
            b2 = min(stats, key=lambda x: x[2])
            brow.append({"n": n, "best (100% feasible)": b1[0], "mean objective": b1[2],
                         "best (any)": b2[0], "mean objective (feasible runs)": b2[2]})
        bt = pd.DataFrame(brow)
        save(tables, "e1_best", bt)
        md.append(md_table(bt))

    # ---- E2
    e2a = df[df["experiment"] == "E2a"]
    if not e2a.empty:
        md.append("\n## E2a — ILP time-to-optimal on H=8 slices (gini model, 1 worker)\n")
        rows = []
        lim = e2a["budget_s"].max()
        for n, g in e2a.groupby("n"):
            opt = g[g["status"] == "OPTIMAL"]
            rows.append({"n": n, "runs": len(g), "optimal_rate": f"{len(opt) / len(g):.2f}",
                         "median_proof_s": opt["runtime_s"].median() if len(opt) else math.nan,
                         "max_proof_s": opt["runtime_s"].max() if len(opt) else math.nan,
                         "timeouts": int((g["status"] != "OPTIMAL").sum()),
                         "infeasible_proved": int((g["status"] == "INFEASIBLE").sum()),
                         "median_gap_unproved": g[g["status"] == "FEASIBLE"]["gap"].median()})
        t = pd.DataFrame(rows)
        save(tables, "e2a_proof_time", t)
        md.append(f"Time limit {lim:g} s per run. `timeouts` counts runs without an "
                  f"optimality proof (status FEASIBLE/UNKNOWN), plus proved-infeasible "
                  f"slices, which are listed separately.\n")
        md.append(md_table(t, ".3f"))
    e2b = df[df["experiment"] == "E2b"]
    if not e2b.empty:
        md.append("\n## E2b — ILP model size at H=24\n")
        rows = []
        for _, r in e2b.sort_values(["n", "solver"]).iterrows():
            ex = r["extra"]
            rows.append({"n": r["n"], "mode": r["solver"],
                         "n_vars": int(r["n_vars"]) if pd.notna(r["n_vars"]) else "",
                         "n_pair_vars": ex.get("n_pair_vars"),
                         "n_constraints": ex.get("n_constraints"),
                         "build_s": ex.get("build_time_s"), "status": r["status"],
                         "error": r["error"] if isinstance(r["error"], str) else ""})
        t = pd.DataFrame(rows)
        save(tables, "e2b_model_size", t)
        md.append(md_table(t, ".2f"))

    # ---- E3
    e3 = df[df["experiment"] == "E3"]
    if not e3.empty:
        md.append("\n## E3 — runtime scaling (jobs=1, mean over seeds, seconds)\n")
        h = e3[e3["solver"] != "ls_sa"]
        t = h[h["D"] == 1].pivot_table(index="n", columns="solver", values="runtime_s",
                                       aggfunc="mean").reset_index()
        save(tables, "e3_runtime_D1", t)
        md.append("D = 1:\n\n" + md_table(t, ".4f"))
        g = h[h["solver"] == "greedy"]
        t = g.pivot_table(index="n", columns="D", values="runtime_s", aggfunc="mean")
        t.columns = [f"D={c}" for c in t.columns]
        t = t.reset_index()
        save(tables, "e3_greedy_days", t)
        md.append("\nGreedy vs horizon:\n\n" + md_table(t, ".4f"))
        ls = e3[e3["solver"] == "ls_sa"].copy()
        if not ls.empty:
            ls["iters_per_s"] = ls["extra"].map(lambda e: e.get("iters_per_s", math.nan))
            t = ls.groupby("n")["iters_per_s"].agg(["mean", "std"]).reset_index()
            save(tables, "e3_ls_speed", t)
            md.append("\nLocal search (sa) iterations per second:\n\n" + md_table(t, ".0f"))

    # ---- E4
    e4 = e4_cumulative(q, results_dir)
    if not e4.empty:
        md.append("\n## E4 — cumulative fairness over days (n=%d, D=%d)\n"
                  % (q[q.experiment == "E4"]["n"].iloc[0], q[q.experiment == "E4"]["D"].iloc[0]))
        md.append("Gini (and consumer-weighted Gini) of cumulative shed hours through the end "
                  "of each day; mean over seeds (all runs, feasible or not; see the quality "
                  "table for feasibility).\n")
        t = e4.pivot_table(index="day", columns="solver", values="gini", aggfunc="mean")
        t = t[sorted(t.columns, key=order_key)].reset_index()
        save(tables, "e4_cumulative_gini", t)
        md.append(md_table(t))
        t = e4.pivot_table(index="day", columns="solver", values="weighted_gini", aggfunc="mean")
        t = t[sorted(t.columns, key=order_key)].reset_index()
        save(tables, "e4_cumulative_weighted_gini", t)
        md.append("\nWeighted Gini:\n\n" + md_table(t))
        md.append("\nE4 run quality:\n\n" + md_table(quality_table(q[q.experiment == "E4"])))

    # ---- E5
    e5 = e5_burden(q, results_dir)
    if not e5.empty:
        md.append("\n## E5 — who bears the burden (D=1, mean over seeds)\n")
        md.append("Asserted: no critical feeder is shed in any saved schedule.\n")
        t = e5.groupby(["n", "solver", "class"])[["mean_shed_h", "mwh_per_1000_consumers"]] \
            .mean().reset_index()
        t["_o"] = t["solver"].map(order_key)
        t = t.sort_values(["n", "_o", "class"]).drop(columns="_o")
        save(tables, "e5_class_burden", t)
        md.append(md_table(t, ".3f"))

    # ---- E6
    e6a = q[q["experiment"] == "E6a"]
    if not e6a.empty:
        md.append("\n## E6a — lambda trade-off (Pareto)\n")
        md.append("The objective column uses each run's own lam. Baselines are "
                  "lam-independent (lam=1 row).\n")
        rows = []
        for (n, s, lam), g in e6a.groupby(["n", "solver", "lam"]):
            f = g[g["feasible"]]
            rows.append({"n": n, "solver": s, "lam": lam, "feasible_rate": len(f) / len(g),
                         "gini": f["gini"].mean(), "overshoot_mw": f["overshoot_mw"].mean(),
                         "objective": f["objective"].mean()})
        t = pd.DataFrame(rows)
        t["_o"] = t["solver"].map(order_key)
        t = t.sort_values(["n", "_o", "lam"]).drop(columns="_o")
        save(tables, "e6a_pareto", t)
        md.append(md_table(t))
    for exp, title in [("E6b", "greedy variants"), ("E6c", "SA accept0 and sa vs hill (n=50)")]:
        d = q[q["experiment"] == exp]
        if not d.empty:
            md.append(f"\n## {exp} — {title}\n")
            t = quality_table(d, solver_col="variant")
            save(tables, exp.lower(), t)
            md.append(md_table(t))
    e6d = q[q["experiment"] == "E6d"]
    if not e6d.empty:
        md.append("\n## E6d — ILP range with 8 workers (DIFFERENT compute budget: 8 threads) "
                  "vs 1 worker (E1)\n")
        rows = []
        for n, g in e6d.groupby("n"):
            seeds = set(g["seed"])
            base = q[(q.experiment == "E1") & (q.solver == "ilp_range") & (q.n == n)
                     & q.seed.isin(seeds)]
            for lab, d in (("1 worker (E1)", base), ("8 workers (E6d)", g)):
                f = d[d["feasible"]]
                rows.append({"n": n, "config": lab, "runs": len(d),
                             "feasible_rate": len(f) / max(1, len(d)),
                             "objective": pm(f["objective"].mean(), f["objective"].std()),
                             "statuses": ", ".join(f"{k}:{v}" for k, v in
                                                   d["status"].value_counts().items()),
                             "runtime_s": d["runtime_s"].mean()})
        t = pd.DataFrame(rows)
        save(tables, "e6d_ilp_workers", t)
        md.append(md_table(t))

    # ---- anomalies
    md.append("\n## Anomalies\n")
    an = []
    qq = df[df["experiment"].isin(QUALITY_EXPERIMENTS)]
    inf = qq[~qq["feasible"] & (qq["status"] != "error")]
    if len(inf):
        c = inf.groupby(["experiment", "solver"]).size().reset_index(name="infeasible_runs")
        an.append("Infeasible runs per experiment and solver (including unsolved instances):\n\n"
                  + md_table(c))
    t = ilp_vs_greedy(qq)
    if len(t):
        save(tables, "ilp_fallback_vs_greedy", t)
        an.append("ILP runs: `fallback` = CP-SAT found no solution in the budget, so the greedy "
                  "warm start was returned; `same_as_greedy` = the returned schedule has exactly "
                  "greedy's objective on that instance (fallback, or CP-SAT returned the hint "
                  "unimproved). Where `same_as_greedy` = `runs`, the ILP rows are greedy in "
                  "disguise.\n\n" + md_table(t))
    over = qq[qq["solver"].str.startswith(("ls_", "ilp_")) & qq["budget_s"].notna()]
    if len(over):
        ratio = (over["runtime_s"] / over["budget_s"])
        an.append(f"Budgeted runs: runtime/budget max {ratio.max():.2f}, mean {ratio.mean():.2f}; "
                  f"{int((ratio > 1.1).sum())} run(s) exceeded the budget by >10%.\n")
    md.append("\n".join(an) + "\n")

    text = "\n".join(md)
    with open(os.path.join(results_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text




# ====================================================================== v2 (session 6)
def _ex(d: pd.DataFrame, key: str) -> pd.Series:
    return d["extra"].map(lambda e: e.get(key))


def ilp_source_table(q: pd.DataFrame) -> pd.DataFrame:
    """Per (experiment, n, solver): where the returned ILP schedule came from."""
    ilp = q[q["solver"].str.startswith("ilp_")]
    rows = []
    for (e, n, s), d in ilp.groupby(["experiment", "n", "solver"]):
        src = _ex(d, "source")
        ttfs = pd.to_numeric(_ex(d, "time_to_first_solution_s"), errors="coerce")
        hint = _ex(d, "hint_int_feasible")
        rows.append({"experiment": e, "n": n, "solver": s, "runs": len(d),
                     "from_cpsat": int((src == "cpsat").sum()),
                     "from_warm_start": int((src == "warm_start").sum()),
                     "cpsat_improved": int((_ex(d, "cpsat_improved_on_warm_start") == True).sum()),  # noqa: E712
                     "no_cpsat_solution": int((d["fallback"].astype(str) == "True").sum()),
                     "median_ttfs_s": ttfs.median(),
                     "hint_int_feasible": f"{int((hint == True).sum())}/{len(d)}",  # noqa: E712
                     "statuses": ", ".join(f"{k}:{v}" for k, v in d["status"].value_counts().items())})
    return pd.DataFrame(rows)


def quality_table_v2(d: pd.DataFrame) -> pd.DataFrame:
    t = quality_table(d)
    if t.empty:
        return t
    src = {}
    for (n, s), g in d[d["solver"].str.startswith("ilp_")].groupby(["n", "solver"]):
        c = int((_ex(g, "source") == "cpsat").sum())
        im = int((_ex(g, "cpsat_improved_on_warm_start") == True).sum())  # noqa: E712
        src[(n, s)] = f"cpsat {c}/{len(g)}, improved {im}/{len(g)}"
    t["ilp_source"] = [src.get((n, s), "") for n, s in zip(t["n"], t["solver"])]
    return t


def paired_block(d: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = []
    for n, g in d.groupby("n"):
        for a, b in pairs:
            have = set(g["solver"])
            ok = lambda s: s in have or any(x in have for x in BEST_GROUPS.get(s, []))  # noqa: E731
            if ok(a) and ok(b):
                r = paired_stats(g, a, b)
                if r:
                    rows.append({"n": n, **r})
    return pd.DataFrame(rows)


def caveats(df: pd.DataFrame, q: pd.DataFrame, uns: pd.DataFrame) -> str:
    out = ["\n## Limitations and caveats\n",
           "Generated from the data in this directory.\n"]
    qq = df[df["experiment"].isin(QUALITY_EXPERIMENTS)]
    inf = qq[~qq["feasible"] & (qq["status"] != "error")]
    out.append("**Infeasible runs per experiment and solver** (all runs, including "
               "unsolved instances):\n")
    out.append(md_table(inf.groupby(["experiment", "solver"]).size()
                        .reset_index(name="infeasible_runs")) if len(inf) else "_None._\n")
    out.append("\n**Unsolved instances** (no solver feasible; excluded from quality "
               "aggregates): " + (", ".join(f"{r.experiment} n={r.n} D={r.D} seed={r.seed}"
                                            for r in uns.itertuples()) or "none") + ".\n")
    b = qq[qq["budget_s"].notna()].copy()
    if len(b):
        b["ratio"] = b["runtime_s"] / b["budget_s"]
        t = b.groupby("solver").agg(runs=("ratio", "size"), mean_ratio=("ratio", "mean"),
                                    max_ratio=("ratio", "max"),
                                    over_10pct=("ratio", lambda r: int((r > 1.1).sum())))
        t = t.reset_index()
        t["_o"] = t["solver"].map(order_key)
        out.append("\n**Budget adherence** (runtime / wall budget; ILP time includes the greedy "
                   "warm start and model build, x8 time includes process start-up):\n")
        out.append(md_table(t.sort_values("_o").drop(columns="_o"), ".2f"))
    e1 = q[q["experiment"] == "E1"]
    if len(e1):
        rows = []
        for n, g in e1.groupby("n"):
            r = {"n": n}
            for s in ("ls_sa", "ls_hill"):
                f = g[(g.solver == s) & g.feasible]["objective"]
                r[f"{s}_cv"] = f.std() / f.mean() if len(f) > 1 else math.nan
            rows.append(r)
        out.append("\n**Local-search variance** (E1, coefficient of variation std/mean of the "
                   "objective over seeds; includes instance-to-instance variation):\n")
        out.append(md_table(pd.DataFrame(rows), ".2f"))
    mc = q[q["solver"].str.endswith("_x8")]
    if len(mc):
        mc = mc.assign(spread=pd.to_numeric(_ex(mc, "objective_spread"), errors="coerce"),
                       startup=pd.to_numeric(_ex(mc, "startup_max_s"), errors="coerce"))
        t = mc.groupby(["experiment", "n", "solver"]).agg(
            mean_best=("objective", "mean"), mean_spread_of_8=("spread", "mean"),
            startup_s=("startup", "mean")).reset_index()
        out.append("\n**Run-to-run spread of the 8 copies** inside x8 runs (max − min "
                   "objective of the 8 seeds on the same instance), and the mean time until "
                   "the last copy started:\n")
        out.append(md_table(t))
    st = ilp_source_table(q)
    if len(st):
        out.append("\n**ILP source shares** (`from_cpsat`: CP-SAT's schedule had a strictly "
                   "lower true objective than the greedy warm start and was returned; "
                   "`no_cpsat_solution`: CP-SAT found nothing in the budget; `median_ttfs_s`: "
                   "time to CP-SAT's first solution from the start of solve(); "
                   "`hint_int_feasible`: greedy hint satisfied the integer coverage rows):\n")
        out.append(md_table(st, ".2f"))
    out.append("\n**Other caveats**\n")
    out.append("- Timings: 1-core jobs ran 11 at a time, 8-core jobs 2 at a time, on a laptop "
               "with a hybrid CPU (Intel Core Ultra 7 155H: 6 performance cores with SMT, 8 "
               "efficiency cores, 2 low-power efficiency cores; 22 hardware threads). A job's "
               "speed depends on which core type the OS schedules it on, which adds noise to "
               "every budgeted run (equally for all solvers on average), and parallel load "
               "makes wall-clock budgets slightly pessimistic. The `8 cores` are 8 OS-scheduled "
               "threads/processes, not 8 dedicated performance cores, the same for the ILP and "
               "the LS x8 runs.\n"
               "- E2 (ILP hardness) and E3 (heuristic runtimes) were NOT re-run; F3/F4 come "
               "from results/ (session 5: seeds 100+, pre-fix ILP; the model and the "
               "constructive heuristics' run-time behaviour are unchanged, but greedy's "
               "defaults changed since then).\n"
               "- results/ (session 5) used seeds 100+ and the pre-fix ILP (1 worker, no hint "
               "repair, no keep_best); it is superseded by this directory.\n"
               "- The ILP gini model fixes the Gini denominator (H_ref); `range` is a surrogate. "
               "All reported objectives are the true objective from `evaluate()`.\n")
    return "\n".join(out)


def aggregate_v2(results_dir: str = "results_v2", tuning_dir: str = "results") -> str:
    df = load(results_dir)
    tables = os.path.join(results_dir, "tables")
    uns = unsolved_instances(df)
    q = drop_unsolved(df, uns)
    seeds = sorted(df["seed"].unique())
    md = [f"# Results summary v2 ({results_dir})\n",
          "Session 6 re-run after the methodological fixes: ILP keep_best + hint repair, "
          "tuning on dedicated seeds 0-9 with frozen defaults, and an equal-compute "
          f"comparison. Test seeds: {seeds[0]}..{seeds[-1]} (fresh; never used for tuning or "
          "inspected before the defaults were frozen). All objectives are the true objective "
          "`gini + lam * overshoot / sum(S)` from `evaluate()` (lam = 1 unless stated); "
          "quality means and stds are over feasible runs. **1 core**: every solver "
          "single-threaded (ILP num_workers=1, one LS run). **8 cores**: ilp_*_8w "
          "(num_workers=8) vs ls_*_x8 (8 independent LS runs in 8 processes, best kept), the "
          "same wall budget. Budgets: 10 s (n <= 100), 20 s (n = 200), 30 s (n >= 500).\n"]
    md.append("## Unsolved instances\n")
    md.append(md_table(uns) if not uns.empty else "_None._\n")
    save(tables, "unsolved_instances", uns)
    errs = df[df["status"] == "error"]
    md.append(f"\n## Errors\n\n{len(errs)} job(s) with status=error.\n")
    if len(errs):
        md.append(md_table(errs[["experiment", "n", "D", "seed", "solver", "options", "error"]]))

    # ---- tuning
    try:
        from experiments.tuning import select
        s = select(tuning_dir)
        md.append("\n## Tuning (seeds 0-9, frozen before the test runs)\n")
        md.append(f"Full details: {tuning_dir}/tuning_summary.md.\n")
        md.append("Greedy:\n\n" + md_table(s["greedy_table"].drop(columns="_mean")))
        md.append(f"\nWinner: **{s['greedy_winner']}**.\n\nLocal search:\n\n"
                  + md_table(s["ls_table"].drop(columns="_mean")))
        md.append(f"\nWinner: **{s['ls_winner']}** — {s['ls_reason']}.\n")
        save(tables, "tuning_greedy", s["greedy_table"].drop(columns="_mean"))
        save(tables, "tuning_ls", s["ls_table"].drop(columns="_mean"))
    except FileNotFoundError:
        md.append("\n_(no tuning.csv found)_\n")

    # ---- E1 (1 core)
    e1 = q[q["experiment"] == "E1"]
    if len(e1):
        md.append("\n## E1 — quality vs size, 1 core (D=1)\n")
        md.append("`ilp_source`: how many ILP runs returned CP-SAT's own schedule (strictly "
                  "better than the greedy warm start) and how many times CP-SAT improved on "
                  "it.\n")
        t = quality_table_v2(e1)
        save(tables, "e1_quality", t)
        for n, g in t.groupby("n"):
            md.append(f"\n### n = {n}\n")
            md.append(md_table(g.drop(columns="n")))
        pairs = [("ls_sa", "greedy"), ("ls_hill", "greedy"), ("ilp_best", "greedy"),
                 ("ls_sa", "ilp_best"), ("ls_hill", "ilp_best"), ("ls_hill", "ls_sa")]
        t = paired_block(e1, pairs)
        save(tables, "e1_paired", t)
        md.append("\n### Paired comparisons, 1 core\n")
        md.append("`first_wins` = fraction of instances where the first has a strictly lower "
                  "objective (infeasible = +inf); `mean_diff` = mean(first − second) over "
                  "instances where both are feasible (negative: first better); two-sided "
                  "Wilcoxon signed-rank on the same pairs (skipped below 5 pairs). "
                  "`ilp_best` = per-instance best of ilp_gini and ilp_range (generous to the "
                  "ILP). All solvers here are single-threaded, so ILP vs LS is a fair pair.\n")
        md.append(md_table(t))
        rows = []
        for n, g in e1.groupby("n"):
            inst = g.groupby("seed").ngroups
            m = g[g.feasible].groupby("solver")["objective"].mean()
            full = g.groupby("solver")["feasible"].sum() == inst
            ok = m[full.reindex(m.index, fill_value=False)]
            rows.append({"n": n, "best (100% feasible)": ok.idxmin() if len(ok) else "–",
                         "mean objective": ok.min() if len(ok) else math.nan,
                         "best (any)": m.idxmin(), "mean objective (feasible runs)": m.min()})
        t = pd.DataFrame(rows)
        save(tables, "e1_best", t)
        md.append("\n### Best solver by n, 1 core\n\n" + md_table(t))

    # ---- E1mc (8 cores)
    mc = q[q["experiment"] == "E1mc"]
    if len(mc):
        md.append("\n## E1mc — quality vs size, 8 cores (equal compute)\n")
        t = quality_table_v2(mc)
        save(tables, "e1mc_quality", t)
        for n, g in t.groupby("n"):
            md.append(f"\n### n = {n}\n")
            md.append(md_table(g.drop(columns="n")))
        t = paired_block(mc, [("ls_sa_x8", "ilp_best_8w"), ("ls_hill_x8", "ilp_best_8w"),
                              ("ls_hill_x8", "ls_sa_x8")])
        save(tables, "e1mc_paired", t)
        md.append("\n### Paired comparisons, 8 cores\n")
        md.append("Same conventions; `ilp_best_8w` = per-instance best of ilp_gini_8w and "
                  "ilp_range_8w. Best 1-core LS vs best 8-core ILP is not a fair pair and is "
                  "not computed.\n")
        md.append(md_table(t))
        rows = []
        for n, g in mc.groupby("n"):
            seeds_ = set(g.seed)
            one = e1[(e1.n == n) & e1.seed.isin(seeds_) & e1.feasible]
            for s1, s8 in (("ls_sa", "ls_sa_x8"), ("ls_hill", "ls_hill_x8"),
                           ("ilp_range", "ilp_range_8w"), ("ilp_gini", "ilp_gini_8w")):
                a = one[one.solver == s1]["objective"]
                b = g[(g.solver == s8) & g.feasible]["objective"]
                if len(a) and len(b):
                    rows.append({"n": n, "solver": s1, "1 core": a.mean(), "8 cores": b.mean(),
                                 "ratio 8c/1c": b.mean() / a.mean()})
        t = pd.DataFrame(rows)
        save(tables, "e1mc_core_scaling", t)
        md.append("\n### Same solver, 1 core vs 8 cores (descriptive; seeds 200-204)\n\n"
                  + md_table(t))

    # ---- E4
    e4 = e4_cumulative(q, results_dir)
    if not e4.empty:
        d4 = q[q.experiment == "E4"]
        md.append("\n## E4 — fairness over the week (n=%d, D=%d)\n"
                  % (d4["n"].iloc[0], d4["D"].iloc[0]))
        md.append("Gini of cumulative shed hours through the end of each day (mean over "
                  "seeds). `interim max` = max over days of the Gini of that day's own shed "
                  "hours (per run, then mean over seeds): how unfair a single day can be.\n")
        t = e4.pivot_table(index="day", columns="solver", values="gini", aggfunc="mean")
        cols = sorted(t.columns, key=order_key)
        t = t[cols].reset_index()
        inter = e4.groupby(["solver", "seed"])["day_gini"].max().groupby("solver").mean()
        meanday = e4.groupby(["solver", "seed"])["day_gini"].mean().groupby("solver").mean()
        t2 = pd.DataFrame([{"day": "interim max (per-day Gini)", **inter[cols].to_dict()},
                           {"day": "interim mean (per-day Gini)", **meanday[cols].to_dict()}])
        t = pd.concat([t, t2], ignore_index=True)
        save(tables, "e4_cumulative_gini", t)
        md.append(md_table(t))
        t = e4.pivot_table(index="day", columns="solver", values="weighted_gini", aggfunc="mean")
        t = t[cols].reset_index()
        save(tables, "e4_cumulative_weighted_gini", t)
        md.append("\nWeighted Gini of cumulative hours:\n\n" + md_table(t))
        md.append("\nE4 run quality:\n\n" + md_table(quality_table_v2(d4)))

    # ---- E5
    e5 = e5_burden(q, results_dir)
    if not e5.empty:
        md.append("\n## E5 — who bears the burden (D=1, mean over seeds)\n")
        md.append("Asserted: no critical feeder is shed in any saved schedule (critical rows "
                  "are 0 for every solver and omitted below; they are in the CSV).\n")
        t = e5.groupby(["n", "solver", "class"])[["mean_shed_h", "mwh_per_1000_consumers"]] \
            .mean().reset_index()
        t["_o"] = t["solver"].map(order_key)
        t = t.sort_values(["n", "_o", "class"]).drop(columns="_o")
        save(tables, "e5_class_burden", t)
        md.append(md_table(t[t["class"] != "critical"], ".3f"))

    # ---- E6a
    e6a = q[q["experiment"] == "E6a"]
    if len(e6a):
        md.append("\n## E6a — lambda trade-off (Pareto)\n")
        md.append("Objective uses each run's own lam; baselines are lam-independent (lam=1).\n")
        rows = []
        for (n, s, lam), g in e6a.groupby(["n", "solver", "lam"]):
            f = g[g["feasible"]]
            rows.append({"n": n, "solver": s, "lam": lam, "feasible_rate": len(f) / len(g),
                         "gini": f["gini"].mean(), "overshoot_mw": f["overshoot_mw"].mean(),
                         "objective": f["objective"].mean()})
        t = pd.DataFrame(rows)
        t["_o"] = t["solver"].map(order_key)
        t = t.sort_values(["n", "_o", "lam"]).drop(columns="_o")
        save(tables, "e6a_pareto", t)
        md.append(md_table(t))

    md.append(caveats(df, q, uns))
    st = ilp_source_table(q)
    if len(st):
        save(tables, "ilp_source", st)
    text = "\n".join(md)
    with open(os.path.join(results_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rd = sys.argv[1] if len(sys.argv) > 1 else "results"
    print(aggregate_v2(rd) if "v2" in os.path.basename(os.path.normpath(rd)) else aggregate(rd))
