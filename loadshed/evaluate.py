"""Feasibility checking and solution metrics.

Fairness metrics (Gini, shed-hour stats) are computed over NON-CRITICAL feeders
only: critical feeders are always 0 by constraint and would otherwise make
every schedule look unfair. See CONTEXT.md.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .model import SLOTS_PER_DAY, Instance, Solution

# Absolute tolerance (MW) for the coverage constraint, to absorb float rounding.
COVER_TOL = 1e-6

# Violation messages start with one of these tags followed by ": ".
VIOLATION_KINDS = ("shape", "coverage", "protection", "max_consec", "min_gap", "max_daily")


def runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True in a 1-D bool array, as (start, length) pairs."""
    r = np.concatenate(([0], np.asarray(row, dtype=np.int8), [0]))
    d = np.diff(r)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(s), int(e - s)) for s, e in zip(starts, ends)]


def check_feasibility(inst: Instance, sol: Solution) -> tuple[bool, list[str]]:
    """Check all 5 constraints exactly.

    Returns (feasible, violations). Each violation is a string
    "<kind>: <details>", kind in VIOLATION_KINDS. One message is produced per
    violating slot (coverage), feeder-slot (protection), run (max_consec),
    gap (min_gap) or feeder-day (max_daily).
    """
    x = sol.x
    if x.shape != (inst.n, inst.H):
        return False, [f"shape: x has shape {x.shape}, expected {(inst.n, inst.H)}"]

    p = inst.params
    v: list[str] = []

    # 1. coverage
    covered = (inst.L * x).sum(axis=0)
    for t in np.flatnonzero(covered < inst.S - COVER_TOL):
        v.append(f"coverage: slot {t} sheds {covered[t]:.4f} MW < S={inst.S[t]:.4f} MW")

    # 2. protection
    for i in np.flatnonzero(inst.critical_mask):
        for t in np.flatnonzero(x[i]):
            v.append(f"protection: critical feeder {i} shed in slot {t}")

    for i in range(inst.n):
        v.extend(temporal_violations(x[i], p, i))

    return not v, v


def temporal_violations(row: np.ndarray, params, i: int = 0) -> list[str]:
    """Constraints 3-5 for one feeder's row (length a multiple of 24).

    This is the single source of truth for the temporal rules; it is used by
    `check_feasibility` and by the solvers' repair step.
    """
    v: list[str] = []
    rs = runs(row)
    # 3. max consecutive (runs may span midnight; the horizon is not cyclic)
    for s, ln in rs:
        if ln > params.max_consec:
            v.append(f"max_consec: feeder {i} shed {ln} consecutive slots "
                     f"from slot {s} (max {params.max_consec})")
    # 4. min restoration gap between consecutive runs
    for (s0, l0), (s1, _) in zip(rs, rs[1:]):
        gap = s1 - (s0 + l0)
        if gap < params.min_gap:
            v.append(f"min_gap: feeder {i} restored only {gap} slot(s) "
                     f"between slots {s0 + l0} and {s1} (min {params.min_gap})")
    # 5. daily cap
    per_day = np.asarray(row).reshape(-1, SLOTS_PER_DAY).sum(axis=1)
    for d in np.flatnonzero(per_day > params.max_daily):
        v.append(f"max_daily: feeder {i} shed {per_day[d]} h on day {d} "
                 f"(max {params.max_daily})")
    return v


def shed_hours(sol: Solution) -> np.ndarray:
    """Per-feeder total shed hours over the horizon, int array [n] (all feeders)."""
    return sol.x.sum(axis=1).astype(np.int64)


def weighted_gini(values, weights) -> float:
    """Weighted Gini coefficient of non-negative values.

    G = sum_ij w_i w_j |v_i - v_j| / (2 * W * sum_i w_i v_i),  W = sum w.
    Returns 0.0 for empty input, zero total weight or all-zero values.
    O(n log n) via sorting.
    """
    v = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if v.shape != w.shape:
        raise ValueError("values and weights must have the same length")
    if (v < 0).any() or (w < 0).any():
        raise ValueError("values and weights must be non-negative")
    W = w.sum()
    total = float((w * v).sum())
    if v.size == 0 or W <= 0 or total <= 0:
        return 0.0
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cum_before = np.cumsum(w) - w
    # sum_ij w_i w_j |v_i - v_j| = 2 * sum_i w_i v_i (W_before_i - W_after_i)
    num = 2.0 * float((w * v * (2.0 * cum_before + w - W)).sum())
    return max(0.0, num / (2.0 * W * total))


def gini(values) -> float:
    """Standard (unweighted) Gini coefficient; 0.0 for empty / all-zero input."""
    v = np.asarray(values, dtype=float).ravel()
    return weighted_gini(v, np.ones_like(v))


def overshoot_mw(inst: Instance, sol: Solution) -> float:
    """Sum over slots of max(0, shed MW - S[t])."""
    covered = (inst.L * sol.x).sum(axis=0)
    return float(np.maximum(covered - inst.S, 0.0).sum())


def unmet_mw(inst: Instance, sol: Solution) -> float:
    """Sum over slots of max(0, S[t] - shed MW); 0 for coverage-feasible schedules."""
    covered = (inst.L * sol.x).sum(axis=0)
    return float(np.maximum(inst.S - covered, 0.0).sum())


def objective(inst: Instance, sol: Solution, lam: float = 1.0) -> float:
    """Scalar objective (lower is better), defined for any schedule:

        gini(shed hours of non-critical feeders) + lam * overshoot_mw / sum(S)

    Both terms are dimensionless: Gini is in [0, 1) and overshoot is expressed
    as a fraction of the total shortfall. If sum(S) == 0 the raw overshoot (MW)
    is used. Feasibility is NOT checked here; `evaluate` returns inf for
    infeasible schedules.
    """
    hours = shed_hours(sol)[inst.noncritical_mask]
    total_s = float(inst.S.sum())
    over = overshoot_mw(inst, sol)
    return gini(hours) + lam * (over / total_s if total_s > 0 else over)


def evaluate(inst: Instance, sol: Solution, lam: float = 1.0) -> dict[str, Any]:
    """All metrics for a solution. Shed-hour stats use non-critical feeders only.

    "objective" is `objective(inst, sol, lam)` if feasible, else +inf.
    """
    feasible, violations = check_feasibility(inst, sol)
    if sol.x.shape != (inst.n, inst.H):
        nan = float("nan")
        return {"feasible": False, "n_violations": len(violations), "gini": nan,
                "weighted_gini": nan, "max_shed_hours": nan, "min_shed_hours": nan,
                "overshoot_mw": nan, "unmet_mw": nan, "total_shed_mwh": nan,
                "objective": float("inf"), "runtime_s": float(sol.runtime_s)}
    nc = inst.noncritical_mask
    hours = shed_hours(sol)[nc]
    return {
        "feasible": feasible,
        "n_violations": len(violations),
        "objective": objective(inst, sol, lam) if feasible else float("inf"),
        "gini": gini(hours),
        "weighted_gini": weighted_gini(hours, inst.consumers[nc]),
        "max_shed_hours": int(hours.max()) if hours.size else 0,
        "min_shed_hours": int(hours.min()) if hours.size else 0,
        "overshoot_mw": overshoot_mw(inst, sol),
        "unmet_mw": unmet_mw(inst, sol),
        "total_shed_mwh": float((inst.L * sol.x).sum()),
        "runtime_s": float(sol.runtime_s),
    }
