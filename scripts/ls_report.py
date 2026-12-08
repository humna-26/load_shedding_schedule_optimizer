"""Local-search report runs (session 4).

    python scripts/ls_report.py

Local-search jobs are single-threaded and run in a process pool (4 workers)
concurrently with the ILP runs, which use 16 CP-SAT workers in the main
process. This keeps the total wall time to about 3-4 minutes. iters_per_s
under this load is slightly lower than in an idle run.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadshed import evaluate, generate_instance  # noqa: E402
from loadshed.solvers import GreedySolver, ILPSolver, LocalSearchSolver  # noqa: E402

ILP_WORKERS = 16


def ls_job(n, D, seed, mode, tl):
    inst = generate_instance(n, D=D, seed=seed)
    sol = LocalSearchSolver(mode=mode).solve(inst, time_limit=tl, seed=seed)
    m = evaluate(inst, sol)
    return (n, D, seed, f"ls_{mode}"), {**m, "runtime_s": sol.runtime_s,
                                         "iters_per_s": sol.meta["iters_per_s"],
                                         "meta": sol.meta}


def greedy_row(n, D, seed):
    inst = generate_instance(n, D=D, seed=seed)
    sol = GreedySolver().solve(inst)
    return {**evaluate(inst, sol), "runtime_s": sol.runtime_s}


def ilp_row(n, D, seed, tl, fairness="gini"):
    inst = generate_instance(n, D=D, seed=seed)
    sol = ILPSolver(fairness=fairness, num_workers=ILP_WORKERS).solve(inst, time_limit=tl, seed=0)
    return {**evaluate(inst, sol), "runtime_s": sol.runtime_s, "status": sol.meta["status"]}


def table(heads, rows):
    w = [max(len(h), *(len(str(r[j])) for r in rows)) for j, h in enumerate(heads)]
    line = lambda c: "  ".join(str(x).rjust(w[j]) for j, x in enumerate(c))  # noqa: E731
    return "\n".join([line(heads), "  ".join("-" * x for x in w)] + [line(r) for r in rows])


def fmt(m, solver, extra=()):
    return [solver, f"{m['gini']:.4f}", f"{m['overshoot_mw']:.2f}",
            "inf" if not np.isfinite(m["objective"]) else f"{m['objective']:.4f}",
            f"{m['runtime_s']:.2f}", m["feasible"], *extra]


def main():
    t0 = time.perf_counter()
    small = [(n, 1, s) for n in (10, 20, 50) for s in range(3)]
    jobs = [(n, D, s, mode, 10) for (n, D, s) in small for mode in ("sa", "hill")]
    jobs += [(50, 1, s, mode, 10) for s in (3, 4) for mode in ("sa", "hill")]       # part d
    jobs += [(200, 1, 0, "sa", 30), (200, 7, 1, "sa", 30), (1000, 1, 0, "sa", 30)]  # part b/e
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(ls_job, *j) for j in jobs]
        ilp = {(n, D, s): ilp_row(n, D, s, 10) for (n, D, s) in small}
        ilp_big = {k: ilp_row(*k, 30, fairness="range") for k in [(200, 1, 0), (200, 7, 1)]}
        ls = dict(f.result() for f in futs)

    # (a)
    print("=== (a) D=1: greedy, ilp (gini, 10 s), local search sa / hill (10 s) ===")
    rows = []
    for (n, D, s) in small:
        rows.append([n, s, *fmt(greedy_row(n, D, s), "greedy")])
        rows.append([n, s, *fmt(ilp[(n, D, s)], "ilp")])
        rows.append([n, s, *fmt(ls[(n, D, s, "ls_sa")], "ls_sa")])
        rows.append([n, s, *fmt(ls[(n, D, s, "ls_hill")], "ls_hill")])
    print(table(["n", "seed", "solver", "gini", "overshoot_mw", "objective", "runtime_s",
                 "feasible"], rows))
    print("\nmean objective per n:")
    for n in (10, 20, 50):
        ks = [k for k in small if k[0] == n]
        ms = {"greedy": np.mean([greedy_row(*k)["objective"] for k in ks]),
              "ilp": np.mean([ilp[k]["objective"] for k in ks]),
              "ls_sa": np.mean([ls[(*k, "ls_sa")]["objective"] for k in ks]),
              "ls_hill": np.mean([ls[(*k, "ls_hill")]["objective"] for k in ks])}
        print(f"  n={n}: " + ", ".join(f"{k} {v:.4f}" for k, v in ms.items()))

    # (b)
    print("\n=== (b) larger: greedy, local search sa (30 s), ilp range (30 s, n=200 only) ===")
    rows = []
    for (n, D, s) in [(200, 1, 0), (200, 7, 1), (1000, 1, 0)]:
        rows.append([n, D, s, *fmt(greedy_row(n, D, s), "greedy", ["-"])])
        m = ls[(n, D, s, "ls_sa")]
        rows.append([n, D, s, *fmt(m, "ls_sa", [f"{m['iters_per_s']:.0f}"])])
        if (n, D, s) in ilp_big:
            rows.append([n, D, s, *fmt(ilp_big[(n, D, s)], "ilp_range", ["-"])])
    print(table(["n", "D", "seed", "solver", "gini", "overshoot_mw", "objective", "runtime_s",
                 "feasible", "iters_per_s"], rows))

    # (c)
    me = ls[(50, 1, 0, "ls_sa")]["meta"]
    print(f"\n=== (c) move statistics, local search sa, n=50 D=1 seed 0 (10 s, "
          f"{me['iters']} iters) ===")
    rows = [[mv, s["proposed"], s["invalid"], s["accepted"], s["improved"],
             f"{s['accepted'] / max(1, s['proposed'] - s['invalid']):.3f}"]
            for mv, s in me["moves"].items()]
    print(table(["move", "proposed", "invalid", "accepted", "improved", "acc_rate(valid)"], rows))
    print(f"T0 = {me['T0']:.3g}, final T = {me['final_T']:.3g}")

    # (d)
    print("\n=== (d) SA vs hill, n=50 D=1, seeds 0-4, 10 s each ===")
    for mode in ("sa", "hill"):
        v = [ls[(50, 1, s, f"ls_{mode}")]["objective"] for s in range(5)]
        print(f"  {mode:4s}: mean {np.mean(v):.4f} +- {np.std(v, ddof=1):.4f}   "
              f"(per seed: {', '.join(f'{x:.4f}' for x in v)})")
    g = [greedy_row(50, 1, s)["objective"] for s in range(5)]
    print(f"  greedy: mean {np.mean(g):.4f} +- {np.std(g, ddof=1):.4f}")

    # (e)
    tr = ls[(200, 1, 0, "ls_sa")]["meta"]["trace"]
    print("\n=== (e) anytime trace, local search sa, n=200 D=1 seed 0 ===")
    print(f"  init (greedy) objective: {ls[(200, 1, 0, 'ls_sa')]['meta']['init_objective']:.4f}")
    for t in (1, 2, 5, 10, 30):
        best = [v for e, v in tr if e <= t + 1e-9]
        print(f"  t={t:>2d}s  best={best[-1]:.4f}" if best else f"  t={t:>2d}s  (no point)")
    print(f"\ntotal wall time {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
