"""Experiment runner.

    python -m experiments.run_experiments e1|e2|e3|e4|e5|e6|all [--quick] [--jobs N]
                                          [--dry-run] [--big-seeds K] [--out DIR]

Each job = one (instance, solver, budget) run and produces one CSV row in
<out>/<experiment>.csv (e.g. results/e1.csv). Results are appended as jobs
finish; jobs whose key (experiment, n, D, seed, solver, options, lam,
budget_s) is already present are skipped, so a restart resumes the sweep. A
job that raises is recorded with status="error" and never stops the sweep.

Fair compute: every solver runs single-threaded (ILP num_workers=1;
OMP/MKL/OPENBLAS threads = 1, set below before numpy is imported and
inherited by the worker processes). Jobs run in parallel processes
(--jobs, default max(1, cores // 2)). Parallel load makes wall-clock timings
slightly pessimistic, equally for all solvers. E3 (runtime scaling) and E2b
(model sizes) run with a single process. E6d (ILP with 8 workers) runs with
max(1, jobs // 8) processes.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402

import numpy as np  # noqa: E402

COLUMNS = ["experiment", "n", "D", "seed", "solver", "options", "lam", "budget_s",
           "feasible", "gini", "weighted_gini", "max_shed_h", "min_shed_h",
           "overshoot_mw", "unmet_mw", "objective", "runtime_s", "status", "gap",
           "fallback", "n_vars", "iters", "error", "extra"]
KEY_FIELDS = ["experiment", "n", "D", "seed", "solver", "options", "lam", "budget_s"]
SOLVER_NAMES = ["static", "round_robin", "random", "greedy", "ls_sa", "ls_hill",
                "ilp_gini", "ilp_range"]
BUDGETED = {"ls_sa", "ls_hill", "ilp_gini", "ilp_range",
            "ilp_gini_8w", "ilp_range_8w", "ls_sa_x8", "ls_hill_x8"}
# meta keys copied into the `extra` JSON column when a solver reports them
EXTRA_META = ("iters_per_s", "n_pair_vars", "source", "cpsat_improved_on_warm_start",
              "cpsat_true_objective", "warm_true_objective", "time_to_first_solution_s",
              "n_solutions", "hint_int_feasible", "hint_int_deficit", "workers",
              "objectives", "best_index", "startup_s", "startup_max_s", "objective_spread",
              "k", "T0", "mode")


# ------------------------------------------------------------------ config
class Config:
    def __init__(self, quick: bool = False, big_seeds: int = 5):
        self.quick = quick
        self.big_seeds = big_seeds

    def seeds(self, n: int) -> list[int]:
        if self.quick:
            return [100, 101]
        return list(range(100, 110)) if n <= 200 else list(range(100, 100 + self.big_seeds))

    def seeds5(self) -> list[int]:
        return [100, 101] if self.quick else list(range(100, 105))

    def budget(self, n: int) -> float:
        if self.quick:
            return 2.0
        return 10.0 if n <= 100 else 20.0 if n <= 200 else 30.0

    def ns(self, full, quick):
        return quick if self.quick else full


def job(experiment, n, D, seed, solver, options=None, lam=1.0, budget=None, kind="solve",
        save=False, threads=1, **extra):
    return {"experiment": experiment, "n": n, "D": D, "seed": seed, "solver": solver,
            "options": dict(options or {}), "lam": lam, "budget_s": budget, "kind": kind,
            "save": save, "threads": threads, **extra}


def opts_str(options: dict) -> str:
    return ",".join(f"{k}={options[k]}" for k in sorted(options))


def fmt_num(v) -> str:
    return "" if v is None else f"{float(v):g}"


def job_key(j: dict) -> tuple:
    opts = j["options"] if isinstance(j["options"], str) else opts_str(j["options"])
    return (str(j["experiment"]), str(int(j["n"])), str(int(j["D"])), str(int(j["seed"])),
            str(j["solver"]), opts, fmt_num(j["lam"]) if j["lam"] != "" else "",
            fmt_num(j["budget_s"]) if j["budget_s"] not in (None, "") else "")


def row_key(row: dict) -> tuple:
    return (row["experiment"], row["n"], row["D"], row["seed"], row["solver"],
            row["options"], fmt_num(row["lam"]) if row["lam"] != "" else "",
            fmt_num(row["budget_s"]) if row["budget_s"] != "" else "")


# ------------------------------------------------------------------ job lists
def jobs_e1(c: Config):
    out = []
    for n in c.ns([10, 20, 50, 100, 200, 500, 1000], [10, 20, 50, 200]):
        for s in c.seeds(n):
            for sv in SOLVER_NAMES:
                if sv == "ilp_gini" and n > 200:
                    continue
                out.append(job("E1", n, 1, s, sv, budget=c.budget(n) if sv in BUDGETED else None))
    return out


def jobs_e2(c: Config):
    out = []
    for n in c.ns([4, 6, 8, 10, 12, 14, 16, 20], [4, 6, 8, 10]):
        for s in c.seeds5():
            out.append(job("E2a", n, 1, s, "ilp_gini", budget=5.0 if c.quick else 60.0,
                           kind="e2a"))
    for n in c.ns([10, 20, 50, 100, 200, 400, 1000], [10, 20, 50]):
        for sv in ("ilp_gini", "ilp_range"):
            out.append(job("E2b", n, 1, 100, sv, budget=1.0, kind="e2b"))
    return out


def jobs_e3(c: Config):
    out = []
    seeds = [100, 101] if c.quick else [100, 101, 102]
    for n in c.ns([100, 200, 500, 1000, 2000, 5000], [100, 500]):
        for s in seeds:
            for sv in ("greedy", "static", "round_robin", "random"):
                out.append(job("E3", n, 1, s, sv))
    for n in c.ns([200, 1000], [200]):
        for D in c.ns([1, 7, 14], [1, 7]):
            if D == 1:
                continue      # D=1 greedy rows already in the grid above
            for s in seeds:
                out.append(job("E3", n, D, s, "greedy"))
    for n in c.ns([50, 200, 1000], [50]):
        for s in seeds:
            out.append(job("E3", n, 1, s, "ls_sa", budget=1.0 if c.quick else 5.0,
                           kind="ls_speed"))
    return out


def jobs_e4(c: Config):
    n, D = (30, 3) if c.quick else (100, 7)
    b = 2.0 if c.quick else 20.0
    return [job("E4", n, D, s, sv, budget=b if sv in BUDGETED else None, save=True)
            for s in c.seeds5() for sv in ("static", "round_robin", "greedy", "ls_sa", "ilp_range")]


def jobs_e5(c: Config):
    out = []
    for n in c.ns([50, 200], [50]):
        svs = ["static", "round_robin", "random", "greedy", "ls_sa", "ilp_range"]
        if n <= 50:
            svs.append("ilp_gini")
        for s in c.seeds5():
            for sv in svs:
                out.append(job("E5", n, 1, s, sv, budget=c.budget(n) if sv in BUDGETED else None,
                               save=True))
    return out


def jobs_e6(c: Config):
    out = []
    ns = c.ns([50, 200], [50])
    for n in ns:                                                   # (a)
        ilp = "ilp_gini" if n <= 50 else "ilp_range"
        for s in c.seeds5():
            for lam in c.ns([0.1, 0.3, 1.0, 3.0, 10.0], [0.3, 1.0, 3.0]):
                out.append(job("E6a", n, 1, s, "greedy", lam=lam))
                out.append(job("E6a", n, 1, s, "ls_sa", lam=lam, budget=c.budget(n)))
                out.append(job("E6a", n, 1, s, ilp, lam=lam, budget=c.budget(n)))
            for sv in ("static", "round_robin", "random"):
                out.append(job("E6a", n, 1, s, sv))
    for n in ns:                                                   # (b)
        for s in c.seeds(n):
            for cb in (False, True):
                for tb in ("load_desc", "load_asc"):
                    out.append(job("E6b", n, 1, s, "greedy",
                                   options={"continue_bonus": cb, "tiebreak": tb}))
    for s in c.seeds(50):                                          # (c)
        for a0 in c.ns([0.05, 0.2, 0.5], [0.2, 0.5]):
            out.append(job("E6c", 50, 1, s, "ls_sa", options={"accept0": a0},
                           budget=c.budget(50)))
        out.append(job("E6c", 50, 1, s, "ls_hill", budget=c.budget(50)))
    return out


def jobs_e6d(c: Config):
    w = 2 if c.quick else 8
    return [job("E6d", n, 1, s, "ilp_range", options={"num_workers": w}, budget=c.budget(n),
                threads=w)
            for n in c.ns([50, 200], [50]) for s in c.seeds5()]


# ------------------------------------------------------------------ one job
def _solver(name: str, options: dict, lam: float):
    from loadshed.solvers import ILPSolver, LocalSearchSolver, get_solver
    o = dict(options)
    if name == "ls_sa":
        return LocalSearchSolver(mode="sa", lam=lam, **o)
    if name == "ls_hill":
        return LocalSearchSolver(mode="hill", lam=lam, **o)
    if name in ("ilp_gini", "ilp_range"):
        o.setdefault("num_workers", 1)
        return ILPSolver(fairness=name.split("_")[1], lam=lam, **o)
    if name in ("greedy", "ilp_gini_8w", "ilp_range_8w", "ls_sa_x8", "ls_hill_x8"):
        return get_solver(name, lam=lam, **o)
    return get_solver(name, **o)


def _base_row(j: dict) -> dict:
    row = {c: "" for c in COLUMNS}
    row.update({"experiment": j["experiment"], "n": j["n"], "D": j["D"], "seed": j["seed"],
                "solver": j["solver"], "options": opts_str(j["options"]), "lam": j["lam"],
                "budget_s": "" if j["budget_s"] is None else j["budget_s"]})
    return row


def _metrics_into(row, m):
    row.update({"feasible": m["feasible"], "gini": m["gini"],
                "weighted_gini": m["weighted_gini"], "max_shed_h": m["max_shed_hours"],
                "min_shed_h": m["min_shed_hours"], "overshoot_mw": m["overshoot_mw"],
                "unmet_mw": m["unmet_mw"], "objective": m["objective"]})


def solution_path(out_dir: str, j: dict) -> str:
    h = hashlib.sha1("|".join(job_key(j)).encode()).hexdigest()[:8]
    return os.path.join(out_dir, "solutions",
                        f"{j['experiment']}_n{j['n']}_D{j['D']}_s{j['seed']}_{j['solver']}_{h}.npz")


def run_job(j: dict, out_dir: str) -> dict:
    """Run one job; never raises (errors go into the row)."""
    warnings.simplefilter("ignore")
    row = _base_row(j)
    extra = {}
    try:
        from loadshed import evaluate, generate_instance
        inst = generate_instance(j["n"], D=j["D"], seed=j["seed"])
        if j["kind"] in ("e2a", "e2b"):
            _run_ilp_core(j, inst, row, extra)
        else:
            solver = _solver(j["solver"], j["options"], j["lam"])
            t0 = time.perf_counter()
            sol = solver.solve(inst, time_limit=j["budget_s"], seed=j["seed"])
            wall = time.perf_counter() - t0
            m = evaluate(inst, sol, lam=j["lam"])
            _metrics_into(row, m)
            me = sol.meta
            row.update({"runtime_s": wall, "status": me.get("status", "ok"),
                        "gap": me.get("gap", ""), "fallback": me.get("fallback", ""),
                        "n_vars": me.get("n_vars", ""), "iters": me.get("iters", "")})
            for k in EXTRA_META:
                if k in me:
                    v = me[k]
                    extra[k] = None if isinstance(v, float) and not math.isfinite(v) else v
            if j["save"]:
                path = solution_path(out_dir, j)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez_compressed(path, x=np.packbits(sol.x, axis=1),
                                    shape=np.array(sol.x.shape))
                extra["solution_file"] = os.path.basename(path)
    except Exception as e:  # noqa: BLE001 - never kill the sweep
        row["status"] = "error"
        row["error"] = (f"{type(e).__name__}: {e} | "
                        + traceback.format_exc().strip().splitlines()[-1])[:500]
    row["extra"] = json.dumps(extra) if extra else ""
    return row


def _run_ilp_core(j, inst, row, extra):
    """E2a: solve the H=8 slice to optimality (or time out). E2b: build + 1 s solve at H=24."""
    from loadshed import Instance, Solution, check_feasibility, gini
    from loadshed.solvers.ilp import default_h_ref, solve_cpsat
    sh = inst.noncritical_mask
    if j["kind"] == "e2a":
        H = 8
        L, S = inst.L[:, :H].copy(), inst.S[:H].copy()
    else:
        L, S = inst.L, inst.S
    fairness = j["solver"].split("_")[1]
    t0 = time.perf_counter()
    x, info = solve_cpsat(L, S, sh, inst.params, fairness=fairness, lam=j["lam"],
                          h_ref=default_h_ref(L, S, sh), time_limit=j["budget_s"],
                          seed=j["seed"], num_workers=1)
    row["runtime_s"] = time.perf_counter() - t0
    row.update({"status": info["status"], "gap": "" if info["gap"] is None else info["gap"],
                "fallback": x is None, "n_vars": info["n_vars"]})
    extra.update({"n_pair_vars": info["n_pair_vars"], "n_constraints": info["n_constraints"],
                  "H": int(L.shape[1]), "proved_optimal": info["status"] == "OPTIMAL",
                  "build_time_s": info.get("build_time_s"),
                  "model_objective": info["model_objective"]})
    if x is not None and j["kind"] == "e2a":
        # embed the H=8 slice in a 24-slot instance (zero padding cannot violate)
        Lp = np.zeros((inst.n, 24)); Sp = np.zeros(24)
        Lp[:, :L.shape[1]], Sp[:L.shape[1]] = L, S
        pad = Instance(n=inst.n, D=1, H=24, L=Lp, S=Sp, cls=inst.cls,
                       consumers=inst.consumers, params=inst.params)
        xp = np.zeros((inst.n, 24), bool)
        xp[:, :L.shape[1]] = x
        ok = check_feasibility(pad, Solution(xp))[0]
        h = x[sh].sum(axis=1)
        over = float((L * x).sum() - S.sum())
        row.update({"feasible": ok, "gini": gini(h), "overshoot_mw": over,
                    "objective": gini(h) + j["lam"] * over / S.sum() if ok else math.inf})
    elif j["kind"] == "e2a":
        row.update({"feasible": False, "objective": math.inf})


# ------------------------------------------------------------------ runner
def read_done(out_dir: str) -> set:
    done = set()
    if not os.path.isdir(out_dir):
        return done
    for fn in os.listdir(out_dir):
        if fn.endswith(".csv"):
            with open(os.path.join(out_dir, fn), newline="") as f:
                for r in csv.DictReader(f):
                    done.add(row_key(r))
    return done


def append_row(out_dir: str, row: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{row['experiment'].lower()}.csv")
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in COLUMNS})


def estimate_s(j: dict) -> float:
    """Rough wall-seconds estimate for one job (used for ordering and the ETA)."""
    b = j["budget_s"] or 0.0
    if j["kind"] == "e2a":
        return min(b, 2.0 if j["n"] <= 8 else b)
    if j["kind"] == "e2b":
        return 2.0 + (j["n"] / 200) ** 2 * 10 if j["solver"] == "ilp_gini" else 2.0
    over = (1.0 + j["n"] / 500 if j["solver"].startswith("ilp")
            else 2.0 if j["solver"].endswith("_x8") else 0.5)
    return b + over if b else 0.2 + j["n"] * j["D"] / 20000


def run_jobs(jobs: list[dict], out_dir: str, n_proc: int, label: str = "") -> dict:
    done = read_done(out_dir)
    todo = [j for j in jobs if job_key(j) not in done]
    stats = {"total": len(jobs), "skipped": len(jobs) - len(todo), "ran": 0, "errors": 0}
    if not todo:
        print(f"[{label}] nothing to do ({len(jobs)} jobs already present)", flush=True)
        return stats
    todo.sort(key=estimate_s, reverse=True)
    est = sum(estimate_s(j) for j in todo)
    print(f"[{label}] {len(todo)} jobs to run ({stats['skipped']} skipped), "
          f"{n_proc} processes, ~{est / 60:.1f} CPU-min estimated", flush=True)
    t0 = time.perf_counter()
    attempts: dict[tuple, int] = {}
    pending = list(todo)
    while pending:
        retry = []
        with ProcessPoolExecutor(max_workers=n_proc) as pool:
            futs = {pool.submit(run_job, j, out_dir): j for j in pending}
            try:
                for fut in as_completed(futs):
                    j = futs[fut]
                    try:
                        row = fut.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as e:  # noqa: BLE001
                        row = _base_row(j)
                        row.update({"status": "error", "error": repr(e)[:500]})
                    append_row(out_dir, row)
                    stats["ran"] += 1
                    stats["errors"] += row["status"] == "error"
                    el = time.perf_counter() - t0
                    print(f"[{label}] {stats['ran']}/{len(todo)} {row['experiment']} "
                          f"n={row['n']} D={row['D']} s={row['seed']} {row['solver']} "
                          f"{row['options']} lam={row['lam']} -> {row['status'] or 'ok'} "
                          f"obj={row['objective']} ({el / 60:.1f} min)", flush=True)
            except BrokenProcessPool:
                finished = read_done(out_dir)
                for j in pending:
                    if job_key(j) in finished:
                        continue
                    k = job_key(j)
                    attempts[k] = attempts.get(k, 0) + 1
                    if attempts[k] >= 2:
                        row = _base_row(j)
                        row.update({"status": "error",
                                    "error": "worker process died (BrokenProcessPool), twice"})
                        append_row(out_dir, row)
                        stats["errors"] += 1
                    else:
                        retry.append(j)
                print(f"[{label}] process pool broke; retrying {len(retry)} jobs", flush=True)
        pending = retry
    print(f"[{label}] done in {(time.perf_counter() - t0) / 60:.1f} min, "
          f"{stats['errors']} errors", flush=True)
    return stats


EXPERIMENTS = {"e1": jobs_e1, "e2": jobs_e2, "e3": jobs_e3, "e4": jobs_e4, "e5": jobs_e5,
               "e6": jobs_e6}


def plan(which: list[str], c: Config, jobs: int) -> list[tuple[str, list, int]]:
    """Phases (label, jobs, processes): sequential phases first on an idle machine."""
    phases = []
    if "e3" in which:
        phases.append(("E3 (jobs=1)", jobs_e3(c), 1))
    if "e2" in which:
        e2 = jobs_e2(c)
        phases.append(("E2b (jobs=1)", [j for j in e2 if j["kind"] == "e2b"], 1))
    par = []
    for e in ("e1", "e2", "e4", "e5", "e6"):
        if e in which:
            js = EXPERIMENTS[e](c)
            if e == "e2":
                js = [j for j in js if j["kind"] == "e2a"]
            par += js
    if par:
        phases.append(("parallel", par, jobs))
    if "e6" in which:
        phases.append(("E6d (8-worker ILP)", jobs_e6d(c), max(1, jobs // 8)))
    return phases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.run_experiments")
    ap.add_argument("which", nargs="+", choices=list(EXPERIMENTS) + ["all"])
    ap.add_argument("--quick", action="store_true", help="smoke test -> results_quick/")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default=None, help="output dir (default results/ or results_quick/)")
    ap.add_argument("--big-seeds", type=int, default=5, help="E1 seeds for n > 200 (default 5)")
    ap.add_argument("--dry-run", action="store_true", help="print job counts and estimate only")
    a = ap.parse_args(argv)
    which = list(EXPERIMENTS) if "all" in a.which else a.which
    c = Config(quick=a.quick, big_seeds=a.big_seeds)
    out = a.out or ("results_quick" if a.quick else "results")
    phases = plan(which, c, a.jobs)
    done = read_done(out)
    total_wall = 0.0
    for label, js, p in phases:
        todo = [j for j in js if job_key(j) not in done]
        wall_sum = sum(estimate_s(j) for j in todo)
        cpu = sum(estimate_s(j) * j["threads"] for j in todo)
        wall = wall_sum if p == 1 else wall_sum / p * 1.1
        total_wall += wall
        print(f"plan: {label:22s} {len(js):5d} jobs ({len(todo)} to run), "
              f"~{cpu / 60:6.1f} CPU-min, ~{wall / 60:5.1f} wall-min at {p} proc", flush=True)
    print(f"plan: total ~{total_wall / 60:.1f} wall-min (estimate)", flush=True)
    if a.dry_run:
        return 0
    t0 = time.perf_counter()
    for label, js, p in phases:
        run_jobs(js, out, p, label)
    print(f"ALL DONE in {(time.perf_counter() - t0) / 60:.1f} min (jobs={a.jobs})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
