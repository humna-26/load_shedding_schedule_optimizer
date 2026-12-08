"""Tuning study summary (session 6): results/tuning.csv -> results/tuning_summary.md.

    python -m experiments.tuning [results_dir]

Tuning instances: seeds 0..9 at n=50 (budget 10 s) and n=200 (budget 20 s),
D=1, lam=1, single-threaded jobs. Selection rule (fixed before looking at the
numbers): lowest mean true objective over the 20 tuning instances. Ties
"within noise" are decided by a two-sided paired Wilcoxon signed-rank test over
the 20 instances (p >= 0.05 = tie) and resolved towards the simpler / more
robust option:
  * accept0 = that of the best SA configuration by mean;
  * cooling: auto vs fixed at that accept0; on a tie prefer "auto" (it is
    budget-aware, while a fixed per-iteration schedule ends at a temperature
    that depends on iterations/s, i.e. on n, machine load and core type);
  * mode: chosen SA config vs hill; on a tie prefer hill (no temperature).
(An earlier draft used "mean paired difference < 1 std of the paired
differences" as the tie test; that ignores the sample size and called a
19/20-instance, p = 8e-5 difference a tie, so it was replaced before any test
seed was run.)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments.aggregate import md_table, pm


def load_tuning(results_dir: str = "results") -> pd.DataFrame:
    p = os.path.join(results_dir, "tuning.csv")
    d = pd.read_csv(p, dtype={"options": str}, keep_default_na=False, na_values=[""])
    d["options"] = d["options"].fillna("")
    d["feasible"] = d["feasible"].astype(str) == "True"
    d["objective"] = pd.to_numeric(d["objective"], errors="coerce")
    d["config"] = np.where(d["options"] != "", d["solver"] + "[" + d["options"] + "]",
                           d["solver"])
    return d


def config_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg, g in d.groupby("config"):
        f = g[g["feasible"]]
        rows.append({"config": cfg, "runs": len(g), "feasible_rate": len(f) / len(g),
                     "objective (mean ± std, 20 inst.)": pm(f["objective"].mean(),
                                                            f["objective"].std()),
                     "mean_n50": f[f.n == 50]["objective"].mean(),
                     "mean_n200": f[f.n == 200]["objective"].mean(),
                     "_mean": f["objective"].mean() if len(f) == len(g) else np.inf})
    return pd.DataFrame(rows).sort_values("_mean").reset_index(drop=True)


def paired(d: pd.DataFrame, a: str, b: str) -> tuple[float, float]:
    """Mean and std of (a - b) over instances (n, seed)."""
    pa = d[d.config == a].set_index(["n", "seed"])["objective"]
    pb = d[d.config == b].set_index(["n", "seed"])["objective"]
    diff = (pa - pb).dropna()
    return float(diff.mean()), float(diff.std())


def wilcoxon_p(d: pd.DataFrame, a: str, b: str) -> float:
    from scipy.stats import wilcoxon
    pa = d[d.config == a].set_index(["n", "seed"])["objective"]
    pb = d[d.config == b].set_index(["n", "seed"])["objective"]
    diff = (pa - pb).dropna()
    if len(diff) < 5 or np.allclose(diff, 0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def select(results_dir: str = "results") -> dict:
    d = load_tuning(results_dir)
    out = {}
    g = d[d.solver == "greedy"]
    tg = config_table(g)
    out["greedy_table"] = tg
    out["greedy_winner"] = tg.iloc[0]["config"]
    ls = d[d.solver.isin(["ls_sa", "ls_hill"])]
    tl = config_table(ls)
    out["ls_table"] = tl
    best = tl.iloc[0]["config"]
    sa_best = tl[tl.config.str.startswith("ls_sa")].iloc[0]["config"]
    out["ls_best_by_mean"] = best
    a0 = sa_best.split("accept0=")[1].split(",")[0]
    auto = f"ls_sa[accept0={a0},cooling=auto]"
    fixed = [c for c in tl.config if c.startswith(f"ls_sa[accept0={a0},cooling=") and c != auto]
    chosen, reasons = auto, []
    if fixed:
        fx = fixed[0]
        m, sd = paired(ls, fx, auto)
        p = wilcoxon_p(ls, fx, auto)
        if p < 0.05 and m < 0:
            chosen = fx
            reasons.append(f"accept0={a0} (best SA by mean); fixed cooling beats auto "
                           f"(mean {m:+.4f}, p={p:.2g})")
        else:
            reasons.append(f"accept0={a0} (best SA by mean); fixed vs auto cooling: mean "
                           f"{m:+.4f}, Wilcoxon p={p:.2g} -> within noise, keep the "
                           "budget-aware cooling='auto'")
    out["sa_best"] = chosen
    out["frozen_accept0"] = float(a0)
    out["frozen_cooling"] = "auto" if chosen == auto else float(chosen.split("cooling=")[1][:-1])
    if "ls_hill" in set(tl.config):
        m, sd = paired(ls, "ls_hill", chosen)
        p = wilcoxon_p(ls, "ls_hill", chosen)
        out["hill_minus_sa"] = (m, sd, p)
        out["hill_within_noise"] = p >= 0.05
        if p >= 0.05 or m < 0:
            out["ls_winner"] = "ls_hill"
            reasons.append(f"hill vs {chosen}: mean {m:+.4f}, p={p:.2g} -> hill "
                           "(tie or better, simpler)")
        else:
            out["ls_winner"] = chosen
            reasons.append(f"hill is worse than {chosen} by {m:+.4f} on average "
                           f"(Wilcoxon p={p:.2g}, not a tie) -> mode='sa'")
    else:
        out["ls_winner"] = chosen
    out["ls_reason"] = "; ".join(reasons)
    # auto vs fixed cooling, per accept0 (paired)
    rows = []
    for a0 in sorted({o.split("accept0=")[1].split(",")[0] for o in ls.options if "accept0" in o}):
        auto = f"ls_sa[accept0={a0},cooling=auto]"
        fixed = [c for c in set(ls.config) if c.startswith(f"ls_sa[accept0={a0},cooling=")
                 and c != auto]
        for fx in fixed:
            m, s = paired(ls, auto, fx)
            rows.append({"accept0": a0, "fixed": fx.split("cooling=")[1].rstrip("]"),
                         "mean(auto - fixed)": m, "std": s})
    out["cooling_table"] = pd.DataFrame(rows)
    return out


def write_summary(results_dir: str = "results") -> str:
    s = select(results_dir)
    md = ["# Tuning summary (session 6)\n",
          "Tuning instances: seeds 0..9 at n=50 (10 s) and n=200 (20 s), D=1, lam=1, one "
          "thread per job, 11 jobs in parallel. These seeds are tuning-only; reported results "
          "use test seeds 200+. Objective = true objective from `evaluate()` (lower is better). "
          "Selection rule: lowest mean over the 20 instances; ties 'within noise' (two-sided "
          "paired Wilcoxon over the 20 instances, p >= 0.05) go to the simpler / more robust "
          "option (cooling='auto' over a fixed schedule; hill over SA). An earlier draft of the "
          "tie test (mean paired difference < 1 std of the paired differences) ignored the "
          "sample size and would have called hill (worse on 19/20 instances, p=8e-5) a tie; it "
          "was replaced before any test seed was run.\n",
          "Local search was tuned after the greedy defaults had been frozen, because greedy is "
          "its initial solution (and the ILP's warm start).\n",
          "## Greedy (continue_bonus x tiebreak)\n",
          md_table(s["greedy_table"].drop(columns="_mean")),
          f"\n**Winner: {s['greedy_winner']}**\n",
          "\n## Local search (mode, accept0, cooling)\n",
          "`cooling=auto`: budget-aware geometric schedule T0 -> T0·1e-4. Fixed schedule: "
          "T *= 0.9995 every 100 iterations (independent of the budget).\n",
          md_table(s["ls_table"].drop(columns="_mean"))]
    if "hill_minus_sa" in s:
        m, sd, p = s["hill_minus_sa"]
        md.append(f"\nPaired hill − chosen SA ({s['sa_best']}): mean {m:+.4f}, std {sd:.4f}, "
                  f"Wilcoxon p={p:.2g} over 20 instances.\n")
    md.append("\nCooling: auto vs fixed (paired over the 20 instances, negative = auto "
              "better):\n\n" + md_table(s["cooling_table"]))
    md.append(f"\n**Winner: {s['ls_winner']}** — {s['ls_reason']}.\n")
    text = "\n".join(md)
    with open(os.path.join(results_dir, "tuning_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(write_summary(sys.argv[1] if len(sys.argv) > 1 else "results"))
