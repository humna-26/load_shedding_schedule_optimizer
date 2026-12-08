"""Exact ILP solver (OR-Tools CP-SAT).

    !! APPROXIMATION WARNING (fairness="gini") !!
    The true Gini  sum_{i<j}|h_i - h_j| / (m * sum_i h_i)  has a variable
    denominator. The model fixes the denominator to a constant H_ref
    (total shed hours of the greedy warm start if it is feasible, otherwise
    sum(S) / mean non-critical load, at least 1). "Optimal" therefore means
    optimal for the LINEARISED objective below, not for `evaluate.objective`.
    The true objective of the returned schedule is always reported by
    `evaluate()`; tests/test_ilp.py measures the gap on brute-forceable cases.

Formulation (only non-critical feeders N, m = |N|, get variables):

    x[i,t] in {0,1}                                   i in N, t in 0..H-1
    coverage   sum_i Lint[i,t] x[i,t] >= Sint[t]                     all t
    max_consec sum_{s=t}^{t+c} x[i,s] <= c,  c = max_consec    all windows
    min_gap    x[i,t] - x[i,t+1] + x[i,t+k] <= 1,  k = 2..g, g = min_gap
    daily cap  sum_{t in day d} x[i,t] <= max_daily                 i, d
    h_i = sum_t x[i,t]
    gini:  d_ij >= h_i - h_j,  d_ij >= h_j - h_i                     i < j
           min  sum_{i<j} d_ij / (m H_ref)  + lam * (sum L x - sum S) / sum S
    range: hmax >= h_i >= hmin
           min  (hmax - hmin) * m / (2 H_ref) + lam * (sum L x - sum S) / sum S

min_gap derivation: a violation of `temporal_violations` is a run ending at t
(x[t]=1, x[t+1]=0) followed by a run starting at s with fewer than g zeros in
between, i.e. s - t - 1 < g, i.e. s = t + k with k in 2..g. The inequality
x[t] - x[t+1] + x[t+k] <= 1 is violated exactly when x[t]=1, x[t+1]=0,
x[t+k]=1. That pattern always implies a violation: the next run starts at
some s' <= t+k, so the gap is s'-t-1 <= k-1 < g. And every violation produces
the pattern for k = s - t. So the constraint set is exact. (For g <= 1 there
are no constraints, because runs are maximal.)

Range term: Gini = E|X-Y| / (2 mean) <= (hmax - hmin) / (2 mean), and mean ~
H_ref / m, so the range term is an upper-bound surrogate of the (approximate)
Gini. It uses O(m) variables instead of O(m^2).

Integer scaling: CP-SAT needs integers. Lint = floor(L * load_scale) and
Sint = ceil(S * load_scale). Since Lint/scale <= L and Sint/scale >= S, any
schedule that satisfies the integer coverage also satisfies the real one, so
the model is conservative. It may reject schedules whose real slack is below
about n / load_scale MW. Objective coefficients are rounded after multiplying
by OBJ_SCALE (meta["obj_scale"]). The overshoot term uses the real L. Because
coverage holds, sum L x - sum S is exactly the overshoot, so no auxiliary
variables are needed.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
from ortools.sat.python import cp_model

from ..evaluate import check_feasibility, evaluate
from ..model import SLOTS_PER_DAY, Instance, Params, Solution
from .base import Solver

OBJ_SCALE = 10**9
FAIRNESS_MODES = ("gini", "range")
HINT_CONFLICT_LIMIT = 1000


class _TraceCallback(cp_model.CpSolverSolutionCallback):
    """Records (elapsed_s since t_start, model objective) for every solution."""

    def __init__(self, t_start: float):
        super().__init__()
        self.t_start = t_start
        self.trace: list[tuple[float, float]] = []

    def on_solution_callback(self) -> None:
        self.trace.append((time.perf_counter() - self.t_start,
                           self.ObjectiveValue() / OBJ_SCALE))


def default_h_ref(L: np.ndarray, S: np.ndarray, sheddable: np.ndarray) -> float:
    """sum(S) / mean non-critical load (MW per feeder-slot), floored at 1."""
    mean_load = float(L[sheddable].mean()) if sheddable.any() else 0.0
    if mean_load <= 0:
        return 1.0
    return max(1.0, float(S.sum()) / mean_load)


def model_objective_value(L, S, sheddable, x, h_ref, fairness="gini", lam=1.0) -> float:
    """The linearised model objective evaluated exactly (float) on schedule x."""
    h = np.sort(x[sheddable].sum(axis=1).astype(float))
    m = h.size
    if fairness == "gini":
        # sum_{i<j} |h_i - h_j| for sorted h = sum_k h_k (2k - m + 1)
        pair = float((h * (2 * np.arange(m) - m + 1)).sum()) if m else 0.0
        fair = pair / (m * h_ref) if m else 0.0
    else:
        fair = (h.max() - h.min()) * m / (2 * h_ref) if m else 0.0
    total_s = float(S.sum())
    over = float((L * x).sum()) - total_s
    return fair + lam * (over / total_s if total_s > 0 else over)


def solve_cpsat(L: np.ndarray, S: np.ndarray, sheddable: np.ndarray, params: Params, *,
                fairness: str = "gini", lam: float = 1.0, h_ref: float | None = None,
                load_scale: int = 1000, feasibility_only: bool = False,
                time_limit: float | None = None, seed: int = 0,
                num_workers: int | None = None,
                hint: np.ndarray | None = None,
                max_deterministic_time: float | None = None,
                repair_hint: bool | None = None,
                hint_conflict_limit: int = HINT_CONFLICT_LIMIT,
                coverage_slack_int: int = 0) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Array-level core of ILPSolver (any H; slot t lies in day t // 24).

    Returns (x or None if no solution, info dict). Used by ILPSolver and by the
    brute-force tests, which need H < 24 (Instance requires H = 24 * D).
    `time_limit` covers model building and solving.

    Hint handling: the hint is always passed, even when it violates the integer
    coverage rows only through load_scale rounding (a greedy schedule trimmed
    to < 1e-3 MW of real slack can fall a few integer units short). With
    `repair_hint` CP-SAT tries to repair such a hint for up to
    `hint_conflict_limit` conflicts before switching to its normal search.
    repair_hint=None (default, "auto") enables it only for a single worker:
    with ortools 9.15 and num_workers > 1, repair_hint=True intermittently
    aborts the whole process (native "Check failed: heuristics.fixed_search
    != nullptr"; reproduced after ~10 solves in one process). Multi-worker
    CP-SAT finds a first solution quickly without it (~0.5 s at n=50).
    info["hint_int_feasible"] / info["hint_int_deficit"] report whether the
    hint satisfies the integer coverage rows (deficit in load_scale units).

    `coverage_slack_int` (default 0) subtracts this many integer units from
    every Sint[t]. TESTING AID ONLY: a value > 0 loosens the model so that it
    may accept schedules that are infeasible in real numbers. Never use it for
    reported results.

    info["time_to_first_solution_s"] and info["trace_model"] [(elapsed_s,
    model_objective)] come from a solution callback; elapsed is measured from
    the start of this call (model building included).
    """
    t_start = time.perf_counter()
    if fairness not in FAIRNESS_MODES:
        raise ValueError(f"fairness must be one of {FAIRNESS_MODES}")
    n, H = L.shape
    N = [int(i) for i in np.flatnonzero(sheddable)]
    m = len(N)
    if h_ref is None:
        h_ref = default_h_ref(L, S, sheddable)
    Lint = np.floor(L * load_scale).astype(np.int64)
    Sint = np.ceil(S * load_scale).astype(np.int64)
    if coverage_slack_int:
        Sint = np.maximum(0, Sint - int(coverage_slack_int))

    mdl = cp_model.CpModel()
    x = {(i, t): mdl.NewBoolVar(f"x_{i}_{t}") for i in N for t in range(H)}
    # coverage
    for t in range(H):
        if Sint[t] > 0:
            mdl.Add(sum(int(Lint[i, t]) * x[i, t] for i in N if Lint[i, t] > 0) >= int(Sint[t]))
    c, g, cap = params.max_consec, params.min_gap, params.max_daily
    for i in N:
        for t in range(H - c):                                   # max_consec
            mdl.Add(sum(x[i, s] for s in range(t, t + c + 1)) <= c)
        for t in range(H - 2):                                   # min_gap
            for k in range(2, g + 1):
                if t + k < H:
                    mdl.Add(x[i, t] - x[i, t + 1] + x[i, t + k] <= 1)
        for d0 in range(0, H, SLOTS_PER_DAY):                    # daily cap
            day = range(d0, min(d0 + SLOTS_PER_DAY, H))
            if cap < len(day):
                mdl.Add(sum(x[i, t] for t in day) <= cap)

    h = {i: mdl.NewIntVar(0, H, f"h_{i}") for i in N}
    for i in N:
        mdl.Add(h[i] == sum(x[i, t] for t in range(H)))

    pairs: dict[tuple[int, int], Any] = {}
    total_s = float(S.sum())
    norm = lam / total_s if total_s > 0 else lam
    if not feasibility_only and m > 0:
        terms = []
        if fairness == "gini":
            a = round(OBJ_SCALE / (m * h_ref))
            for p, i in enumerate(N):
                for j in N[p + 1:]:
                    dv = mdl.NewIntVar(0, H, f"d_{i}_{j}")
                    mdl.Add(dv >= h[i] - h[j])
                    mdl.Add(dv >= h[j] - h[i])
                    pairs[i, j] = dv
            terms.append(a * sum(pairs.values()) if pairs else 0)
        else:
            hmax, hmin = mdl.NewIntVar(0, H, "hmax"), mdl.NewIntVar(0, H, "hmin")
            for i in N:
                mdl.Add(hmax >= h[i])
                mdl.Add(hmin <= h[i])
            terms.append(round(OBJ_SCALE * m / (2 * h_ref)) * (hmax - hmin))
        terms.append(sum(round(OBJ_SCALE * norm * L[i, t]) * x[i, t]
                         for i in N for t in range(H) if L[i, t] > 0))
        const = round(OBJ_SCALE * norm * total_s)
        mdl.Minimize(sum(terms) - const)

    hint_info: dict[str, Any] = {"hint_int_feasible": None, "hint_int_deficit": None}
    if hint is not None:
        hint = np.asarray(hint, dtype=bool)
        cov = (Lint[N] * hint[N]).sum(axis=0) if m else np.zeros(H, np.int64)
        deficit = int(np.maximum(0, Sint - cov).max()) if H else 0
        hint_info = {"hint_int_feasible": deficit == 0, "hint_int_deficit": deficit}
        for (i, t), v in x.items():
            mdl.AddHint(v, int(hint[i, t]))
        hh = hint.sum(axis=1)
        for i in N:
            mdl.AddHint(h[i], int(hh[i]))
        for (i, j), dv in pairs.items():
            mdl.AddHint(dv, int(abs(hh[i] - hh[j])))

    workers = num_workers or os.cpu_count() or 8
    solver = cp_model.CpSolver()
    build_time = time.perf_counter() - t_start
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = max(0.1, float(time_limit) - build_time)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    if max_deterministic_time is not None:
        solver.parameters.max_deterministic_time = float(max_deterministic_time)
    if repair_hint is None:
        repair_hint = int(workers) == 1
    if hint is not None and repair_hint:
        solver.parameters.repair_hint = True
        solver.parameters.hint_conflict_limit = int(hint_conflict_limit)
    cb = _TraceCallback(t_start)
    t0 = time.perf_counter()
    status = solver.Solve(mdl, cb)
    solve_time = time.perf_counter() - t0
    status_name = solver.StatusName(status)
    has_sol = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)

    proto = mdl.Proto()
    info: dict[str, Any] = {
        "status": status_name, "fairness": fairness, "lam": lam,
        "feasibility_only": feasibility_only, "H_ref": float(h_ref),
        "load_scale": load_scale, "obj_scale": OBJ_SCALE, "workers": int(workers),
        "n_vars": len(proto.variables), "n_constraints": len(proto.constraints),
        "n_pair_vars": len(pairs), "solve_time_s": solve_time,
        "build_time_s": build_time,
        "model_objective": None, "best_bound": None, "gap": None,
        "repair_hint": bool(hint is not None and repair_hint),
        "coverage_slack_int": int(coverage_slack_int),
        "time_to_first_solution_s": cb.trace[0][0] if cb.trace else None,
        "trace_model": list(cb.trace), "n_solutions": len(cb.trace),
        **hint_info,
    }
    if not has_sol:
        return None, info

    xs = np.zeros((n, H), dtype=bool)
    for (i, t), v in x.items():
        xs[i, t] = bool(solver.Value(v))
    if not feasibility_only and m > 0:
        obj, bound = solver.ObjectiveValue(), solver.BestObjectiveBound()
        info["model_objective"] = obj / OBJ_SCALE
        info["best_bound"] = bound / OBJ_SCALE
        info["gap"] = 0.0 if status == cp_model.OPTIMAL else \
            max(0.0, (obj - bound) / max(abs(obj), 1.0))
        info["model_objective_exact"] = model_objective_value(L, S, sheddable, xs, h_ref,
                                                              fairness, lam)
    return xs, info


class ILPSolver(Solver):
    """CP-SAT model of the full problem. See the module docstring for the
    formulation and the H_ref approximation used by fairness="gini".

    meta: status, model_objective (linearised, as CP-SAT sees it, /OBJ_SCALE),
    model_objective_exact (same objective recomputed in float), best_bound,
    gap (0 if OPTIMAL), n_vars, n_constraints, n_pair_vars, H_ref, fairness,
    load_scale, obj_scale, workers, solve_time_s, warm_start_feasible,
    fallback, verified_feasible.
    Reproducibility: wall-clock `time_limit` cutoffs are timing-dependent.
    For repeatable runs use num_workers=1 with `max_deterministic_time`
    (CP-SAT's work-based budget, reproducible on the same machine/version).

    Never raises because of the instance. If CP-SAT finds no solution
    (INFEASIBLE / UNKNOWN), it returns the greedy warm start if one was
    computed, else all zeros, with meta["fallback"]=True.

    keep_best=True (default): when CP-SAT returns a schedule and the greedy
    warm start is feasible, both are scored with the TRUE objective
    (`evaluate`, this solver's lam) and the better one is returned; a tie goes
    to the warm start (CP-SAT added nothing). meta: `source` ("cpsat",
    "warm_start" or "zeros"), `cpsat_improved_on_warm_start` (CP-SAT's true
    objective strictly lower than the warm start's; False if CP-SAT found
    nothing), `cpsat_true_objective`, `warm_true_objective` (inf if
    infeasible / absent). `model_objective*`, `best_bound`, `gap` always
    describe CP-SAT's own solution, whichever schedule is returned.
    time_to_first_solution_s and trace_model elapsed times are measured from
    the start of solve() (greedy warm start included).
    """

    name = "ilp"

    def __init__(self, fairness: str = "gini", lam: float = 1.0,
                 num_workers: int | None = None, warm_start: bool = True,
                 feasibility_only: bool = False, load_scale: int = 1000,
                 max_deterministic_time: float | None = None,
                 keep_best: bool = True, repair_hint: bool | None = None,
                 hint_conflict_limit: int = HINT_CONFLICT_LIMIT,
                 coverage_slack_int: int = 0):
        if fairness not in FAIRNESS_MODES:
            raise ValueError(f"fairness must be one of {FAIRNESS_MODES}")
        self.fairness = fairness
        self.lam = lam
        self.num_workers = num_workers
        self.warm_start = warm_start
        self.feasibility_only = feasibility_only
        self.load_scale = int(load_scale)
        self.max_deterministic_time = max_deterministic_time
        self.keep_best = keep_best
        self.repair_hint = repair_hint
        self.hint_conflict_limit = int(hint_conflict_limit)
        self.coverage_slack_int = int(coverage_slack_int)

    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        t0 = time.perf_counter()
        sheddable = inst.noncritical_mask
        warm = None
        h_ref = None
        if self.warm_start:
            from .greedy import GreedySolver   # local: avoid import cycle
            warm = GreedySolver(lam=self.lam).solve(inst)
            if check_feasibility(inst, warm)[0] and warm.x.sum() > 0:
                h_ref = float(warm.x[sheddable].sum())
        warm_ok = h_ref is not None
        if h_ref is None:
            h_ref = default_h_ref(inst.L, inst.S, sheddable)

        remaining = None
        t_call = time.perf_counter()
        if time_limit is not None:
            remaining = max(0.1, time_limit - (time.perf_counter() - t0))
        xs, info = solve_cpsat(
            inst.L, inst.S, sheddable, inst.params, fairness=self.fairness, lam=self.lam,
            h_ref=h_ref, load_scale=self.load_scale, feasibility_only=self.feasibility_only,
            time_limit=remaining, seed=seed, num_workers=self.num_workers,
            hint=None if warm is None else warm.x,
            max_deterministic_time=self.max_deterministic_time,
            repair_hint=self.repair_hint, hint_conflict_limit=self.hint_conflict_limit,
            coverage_slack_int=self.coverage_slack_int)
        offset = t_call - t0
        info["trace_model"] = [(e + offset, o) for e, o in info["trace_model"]]
        if info["time_to_first_solution_s"] is not None:
            info["time_to_first_solution_s"] += offset
        info["warm_start_feasible"] = warm_ok
        info["fallback"] = xs is None
        info["keep_best"] = self.keep_best

        def true_obj(x):
            if x is None:
                return math.inf
            return float(evaluate(inst, Solution(x), lam=self.lam)["objective"])

        c_obj = true_obj(xs)
        w_obj = true_obj(warm.x) if warm is not None else math.inf
        info["cpsat_true_objective"] = c_obj
        info["warm_true_objective"] = w_obj
        info["cpsat_improved_on_warm_start"] = bool(xs is not None and c_obj < w_obj)
        if xs is None:
            if warm is not None:
                xs, info["source"] = warm.x.copy(), "warm_start"
            else:
                xs, info["source"] = np.zeros((inst.n, inst.H), bool), "zeros"
        elif self.keep_best and warm is not None and math.isfinite(w_obj) and w_obj <= c_obj:
            xs, info["source"] = warm.x.copy(), "warm_start"
        else:
            info["source"] = "cpsat"
        sol = Solution(xs, solver_name=self.name, runtime_s=time.perf_counter() - t0,
                       meta=info)
        sol.meta["verified_feasible"] = check_feasibility(inst, sol)[0]
        sol.runtime_s = time.perf_counter() - t0
        return sol


class ILPRange8w(ILPSolver):
    """ILPSolver(fairness="range", num_workers=8): the 8-core variant."""
    name = "ilp_range_8w"

    def __init__(self, num_workers: int = 8, **kw):
        kw.setdefault("fairness", "range")
        super().__init__(num_workers=num_workers, **kw)


class ILPGini8w(ILPSolver):
    """ILPSolver(fairness="gini", num_workers=8): the 8-core variant."""
    name = "ilp_gini_8w"

    def __init__(self, num_workers: int = 8, **kw):
        kw.setdefault("fairness", "gini")
        super().__init__(num_workers=num_workers, **kw)
