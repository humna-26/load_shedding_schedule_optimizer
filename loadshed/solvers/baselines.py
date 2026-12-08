"""Baseline constructive solvers (for comparison against greedy / ILP / LS).

All three build the schedule slot by slot with `ConstraintState`, so their
output always satisfies constraints 2-5. In each slot they add eligible
feeders in some order until S[t] is covered. If even all eligible feeders
cannot cover S[t], they first try `repair_slot` (un-shed earlier hours of a
blocked feeder where that slot has surplus, to make it available now); if
that also fails they shed everything allowed and continue, and `evaluate`
reports the coverage violation. The slots where this happened are listed in
`meta["uncovered_slots"]`. `time_limit` is ignored (they run in
O(H * n log n) or better).
"""
from __future__ import annotations

import time

import numpy as np

from ..evaluate import COVER_TOL
from ..model import Instance, Solution
from .base import Solver
from .common import ConstraintState, fill_in_order, repair_slot


def _run(inst: Instance, name: str, pick) -> Solution:
    """Shared loop. pick(t, state, eligible_mask) -> indices to shed in slot t."""
    t0 = time.perf_counter()
    st = ConstraintState(inst)
    uncovered, n_repairs = [], 0
    for t in range(inst.H):
        chosen = pick(t, st, st.eligible_mask(t))
        if inst.L[chosen, t].sum() < inst.S[t] - COVER_TOL:
            chosen, k = repair_slot(st, t, chosen)
            n_repairs += k
            if inst.L[chosen, t].sum() < inst.S[t] - COVER_TOL:
                uncovered.append(t)
        st.commit_slot(t, chosen)
    return st.to_solution(name, time.perf_counter() - t0,
                          {"uncovered_slots": uncovered, "n_repairs": n_repairs})


class StaticSolver(Solver):
    """Fixed priority: non-critical feeders by load at slot 0, descending.

    Each slot sheds from the top of that list (skipping ineligible feeders)
    until covered. Deliberately unfair: the same big feeders take the cuts
    until their caps force rotation.
    """

    name = "static"

    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        nc = np.flatnonzero(inst.noncritical_mask)
        prio = nc[np.argsort(-inst.L[nc, 0], kind="stable")]

        def pick(t, st, elig):
            return fill_in_order(prio[elig[prio]], inst.L[:, t], inst.S[t])

        return _run(inst, self.name, pick)


class RoundRobinSolver(Solver):
    """Rotating pointer over non-critical feeders (in index order).

    Each slot takes eligible feeders starting at the pointer until covered,
    then moves the pointer to just past the last feeder taken.
    """

    name = "round_robin"

    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        nc = np.flatnonzero(inst.noncritical_mask)
        m = nc.size
        pos_of = {int(f): k for k, f in enumerate(nc)}
        ptr = [0]

        def pick(t, st, elig):
            rot = np.roll(nc, -ptr[0])
            chosen = fill_in_order(rot[elig[rot]], inst.L[:, t], inst.S[t])
            if chosen.size:
                ptr[0] = (pos_of[int(chosen[-1])] + 1) % m
            return chosen

        return _run(inst, self.name, pick)


class RandomSolver(Solver):
    """Each slot: a seeded random permutation of eligible feeders, until covered."""

    name = "random"

    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        rng = np.random.default_rng(seed)

        def pick(t, st, elig):
            return fill_in_order(rng.permutation(np.flatnonzero(elig)),
                                 inst.L[:, t], inst.S[t])

        return _run(inst, self.name, pick)
