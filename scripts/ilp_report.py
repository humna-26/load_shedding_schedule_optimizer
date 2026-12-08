"""ILP report runs (session 3): greedy vs ILP quality, ILP scaling, one D=3 run.

    python scripts/ilp_report.py [a] [b] [c]      (default: all parts)
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadshed import evaluate, generate_instance  # noqa: E402
from loadshed.run import format_table, run  # noqa: E402
from loadshed.solvers import GreedySolver, ILPSolver  # noqa: E402


def table(heads, rows):
    w = [max(len(h), *(len(str(r[j])) for r in rows)) for j, h in enumerate(heads)]
    fmt = lambda c: "  ".join(str(x).rjust(w[j]) for j, x in enumerate(c))  # noqa: E731
    return "\n".join([fmt(heads), "  ".join("-" * x for x in w)] + [fmt(r) for r in rows])


def part_a():
    print("\n=== (a) greedy vs ILP (fairness=gini), D=1, time limit 30 s ===")
    rows = []
    for n in (10, 20, 50):
        for seed in range(3):
            rows += run(n, 1, seed, ["greedy", "ilp"], time_limit=30)
    heads = ["n", "seed", "solver", "feasible", "gini", "overshoot_mw", "objective",
             "runtime_s", "status", "gap"]
    f = lambda v, d=4: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else v)  # noqa: E731
    print(table(heads, [[r["n"], r["seed"], r["solver"], r["feasible"], f(r["gini"]),
                         f(r["overshoot_mw"], 2), f(r["objective"]), f(r["runtime_s"], 2),
                         r["status"] or "-", f(r["gap"])] for r in rows]))


def part_b():
    print("\n=== (b) ILP scaling probe, D=1, seed 0, time limit 60 s ===")
    rows = []
    for n in (50, 100, 200, 400):
        inst = generate_instance(n, D=1, seed=0)
        g_obj = evaluate(inst, GreedySolver().solve(inst))["objective"]
        for mode in ("gini", "range"):
            try:
                t0 = time.perf_counter()
                sol = ILPSolver(fairness=mode).solve(inst, time_limit=60, seed=0)
                m, me = evaluate(inst, sol), sol.meta
                rows.append([n, mode, me["n_vars"], me["n_pair_vars"], me["n_constraints"],
                             f"{time.perf_counter() - t0:.1f}", me["status"],
                             "-" if me["gap"] is None else f"{me['gap']:.4f}",
                             f"{m['objective']:.4f}", f"{g_obj:.4f}",
                             "yes" if me["fallback"] else "no"])
            except MemoryError:
                rows.append([n, mode, "-", "-", "-", "-", "OUT OF MEMORY", "-", "-",
                             f"{g_obj:.4f}", "-"])
            print(f"  done n={n} {mode}", flush=True)
    print(table(["n", "fairness", "n_vars", "n_pair_vars", "n_cons", "runtime_s", "status",
                 "gap", "ilp_true_obj", "greedy_obj", "fallback"], rows))


def part_c():
    print("\n=== (c) n=50, D=3, seed 0: greedy vs ILP fairness=range, time limit 60 s ===")
    rows = run(50, 3, 0, ["greedy", "ilp"], time_limit=60,
               solver_opts={"ilp": {"fairness": "range"}})
    print(format_table(rows))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["a", "b", "c"]
    for p in parts:
        {"a": part_a, "b": part_b, "c": part_c}[p]()
