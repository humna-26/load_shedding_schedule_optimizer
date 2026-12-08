"""Session-6 runner: tuning study (seeds 0-9) and the v2 experiments (fresh test
seeds 200+), written to results_v2/ (results/ from session 5 is left as is).

    python -m experiments.run_v2 tune-greedy|tune-ls            [--jobs N]
    python -m experiments.run_v2 e1|e1mc|e4|e5|e6a|all [--quick] [--jobs N] [--dry-run]

Same conventions as experiments.run_experiments (row schema, resumable CSVs
keyed on (experiment, n, D, seed, solver, options, lam, budget_s), error rows,
single-threaded workers). Phases:
  * "1 core": every single-threaded job, `--jobs` processes (default cores // 2);
  * "8 cores": ilp_*_8w and ls_*_x8 jobs (8 threads / processes each), with
    `--mc-jobs` processes (default 2), after the 1-core phase.
Tuning (seeds 0..9, n in {50, 200}, D=1, lam=1) writes results/tuning.csv.
Seeds 0..9 are tuning-only; test seeds are 200..209 (n <= 200), 200..204 (n > 200).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import inspect  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

from experiments.run_experiments import (BUDGETED, estimate_s, job, job_key,  # noqa: E402
                                         read_done, run_jobs)

TUNE_SEEDS = list(range(10))
TUNE_NS = {50: 10.0, 200: 20.0}
TUNE_ACCEPT0 = [0.02, 0.05, 0.1, 0.2]
TUNE_FIXED_COOLING = 0.9995          # T *= 0.9995 every cool_every=100 iterations
MC = {"ilp_gini_8w", "ilp_range_8w", "ls_sa_x8", "ls_hill_x8"}
BASELINES = ["static", "round_robin", "random"]
E1_SOLVERS = BASELINES + ["greedy", "ls_sa", "ls_hill", "ilp_gini", "ilp_range"]


def ls_frozen() -> str:
    """Harness name of the frozen local-search mode (LocalSearchSolver default)."""
    from loadshed.solvers import LocalSearchSolver
    return "ls_" + inspect.signature(LocalSearchSolver.__init__).parameters["mode"].default


# ------------------------------------------------------------------ tuning
def jobs_tune_greedy():
    return [job("TUNING", n, 1, s, "greedy", options={"continue_bonus": cb, "tiebreak": tb})
            for n in TUNE_NS for s in TUNE_SEEDS
            for cb in (False, True) for tb in ("load_desc", "load_asc")]


def jobs_tune_ls():
    out = []
    for n, b in TUNE_NS.items():
        for s in TUNE_SEEDS:
            out.append(job("TUNING", n, 1, s, "ls_hill", budget=b))
            for a0 in TUNE_ACCEPT0:
                for cool in ("auto", TUNE_FIXED_COOLING):
                    out.append(job("TUNING", n, 1, s, "ls_sa",
                                   options={"accept0": a0, "cooling": cool}, budget=b))
    return out


# ------------------------------------------------------------------ v2 experiments
class Config2:
    def __init__(self, quick=False):
        self.quick = quick

    def seeds(self, n):
        if self.quick:
            return [200, 201]
        return list(range(200, 210)) if n <= 200 else list(range(200, 205))

    def seeds5(self):
        return [200, 201] if self.quick else list(range(200, 205))

    def budget(self, n):
        if self.quick:
            return 2.0
        return 10.0 if n <= 100 else 20.0 if n <= 200 else 30.0

    def ns(self, full, quick):
        return quick if self.quick else full


def _j(exp, n, D, s, sv, c, lam=1.0, save=False, budget=None):
    b = budget if budget is not None else (c.budget(n) if sv in BUDGETED else None)
    if sv not in BUDGETED:
        b = None
    return job(exp, n, D, s, sv, lam=lam, budget=b, save=save,
               threads=8 if sv in MC else 1)


def jobs_e1(c):
    return [_j("E1", n, 1, s, sv, c)
            for n in c.ns([10, 20, 50, 100, 200, 500, 1000], [10, 20, 50, 200])
            for s in c.seeds(n) for sv in E1_SOLVERS
            if not (sv == "ilp_gini" and n > 200)]


def jobs_e1mc(c):
    return [_j("E1mc", n, 1, s, sv, c)
            for n in c.ns([20, 50, 100, 200, 500], [20, 50]) for s in c.seeds5()
            for sv in ("ilp_range_8w", "ilp_gini_8w", "ls_sa_x8", "ls_hill_x8")
            if not (sv == "ilp_gini_8w" and n > 200)]


def jobs_e4(c):
    n, D = (30, 3) if c.quick else (100, 7)
    b = 2.0 if c.quick else 20.0
    return [_j("E4", n, D, s, sv, c, save=True, budget=b) for s in c.seeds5()
            for sv in ("static", "round_robin", "greedy", ls_frozen(), "ilp_range_8w")]


def jobs_e5(c):
    return [_j("E5", n, 1, s, sv, c, save=True)
            for n in c.ns([50, 200], [50]) for s in c.seeds5()
            for sv in BASELINES + ["greedy", "ls_sa", "ls_hill", "ilp_gini_8w", "ilp_range_8w"]]


def jobs_e6a(c):
    out = []
    for n in c.ns([50, 200], [50]):
        for s in c.seeds5():
            for lam in c.ns([0.1, 0.3, 1.0, 3.0, 10.0], [0.3, 1.0, 3.0]):
                for sv in ("greedy", ls_frozen(), "ilp_range_8w"):
                    out.append(_j("E6a", n, 1, s, sv, c, lam=lam))
            for sv in BASELINES:
                out.append(_j("E6a", n, 1, s, sv, c))
    return out


EXPERIMENTS = {"e1": jobs_e1, "e1mc": jobs_e1mc, "e4": jobs_e4, "e5": jobs_e5, "e6a": jobs_e6a}


def plan(which, c, jobs, mc_jobs):
    all_jobs = [j for e in which for j in EXPERIMENTS[e](c)]
    one = [j for j in all_jobs if j["solver"] not in MC]
    many = [j for j in all_jobs if j["solver"] in MC]
    phases = []
    if one:
        phases.append(("1 core", one, jobs))
    if many:
        phases.append(("8 cores", many, mc_jobs))
    return phases


def report_plan(phases, out):
    done = read_done(out)
    total = 0.0
    for label, js, p in phases:
        todo = [j for j in js if job_key(j) not in done]
        ws = sum(estimate_s(j) for j in todo)
        cpu = sum(estimate_s(j) * j["threads"] for j in todo)
        wall = ws if p == 1 else ws / p * 1.1
        total += wall
        print(f"plan: {label:10s} {len(js):5d} jobs ({len(todo)} to run), ~{cpu / 60:6.1f} "
              f"core-min, ~{wall / 60:5.1f} wall-min at {p} proc", flush=True)
    print(f"plan: total ~{total / 60:.1f} wall-min (estimate)", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.run_v2")
    ap.add_argument("which", nargs="+",
                    choices=["tune-greedy", "tune-ls"] + list(EXPERIMENTS) + ["all"])
    ap.add_argument("--quick", action="store_true", help="smoke test -> results_v2_quick/")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--mc-jobs", type=int, default=2, help="processes for 8-core jobs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    if a.which[0].startswith("tune"):
        out = a.out or "results"
        js = jobs_tune_greedy() if a.which[0] == "tune-greedy" else jobs_tune_ls()
        phases = [(a.which[0], js, a.jobs)]
    else:
        which = list(EXPERIMENTS) if "all" in a.which else a.which
        c = Config2(quick=a.quick)
        out = a.out or ("results_v2_quick" if a.quick else "results_v2")
        phases = plan(which, c, a.jobs, a.mc_jobs)
        print(f"frozen local-search mode: {ls_frozen()}", flush=True)
    report_plan(phases, out)
    if a.dry_run:
        return 0
    for label, js, p in phases:
        run_jobs(js, out, p, label)
    print(f"ALL DONE in {(time.perf_counter() - t0) / 60:.1f} min "
          f"(jobs={a.jobs}, mc-jobs={a.mc_jobs})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
