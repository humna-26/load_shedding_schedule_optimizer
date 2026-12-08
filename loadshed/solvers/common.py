"""Shared helpers for slot-by-slot constructive solvers."""
from __future__ import annotations

import numpy as np

from ..evaluate import COVER_TOL
from ..model import SLOTS_PER_DAY, Instance, Solution

# Sentinel for "never shed yet": larger than any min_gap.
_NEVER = np.iinfo(np.int64).max // 2


class ConstraintState:
    """Incremental state of constraints 2-5 for building a schedule slot by slot.

    The semantics match `check_feasibility` exactly: the horizon is one
    continuous timeline (runs and gaps carry across midnight), the daily cap
    is per calendar day, a run is a maximal block of shed slots, and the gap
    between two runs must be >= min_gap off-slots. Coverage (constraint 1) is
    the solver's job; this class only tracks what is *allowed*.

    Usage, for t = 0 .. H-1 in order:
        mask = state.eligible_mask(t)          # or state.can_shed(i, t)
        state.commit(i, t) ... ; state.advance()
      or in one call:
        state.commit_slot(t, chosen_indices_or_bool_mask)
    then `state.x` / `state.to_solution(...)` gives the schedule.

    Why backward checks are sufficient (no lookahead needed)
    -------------------------------------------------------
    Constraints 2-5 only ever *forbid* shedding; none of them can require a
    feeder to be shed. Hence from any violation-free prefix, "never shed this
    feeder again" is always a violation-free completion, so a prefix can never
    be forced into a violation later. Every violation is attributable to the
    single slot where it is created, and that is exactly where `can_shed`
    checks it:
      * max_consec: the slot that makes a run longer than max_consec;
      * min_gap:    the slot that starts a run fewer than min_gap slots after
                    the previous run ended;
      * max_daily:  the slot that exceeds the day's count;
      * protection: any slot of a critical feeder.
    So `can_shed(i, t)` is True iff the committed prefix + {x[i,t]=1} has no
    violation of constraints 2-5 involving feeder i (verified against
    `check_feasibility` in tests/test_common.py). Note the *coverage* of future
    slots can still become unachievable; that is a capacity question, not
    a legality question.

    Cost: `can_shed` is O(1) (precomputed boolean array); `advance` is O(n)
    vectorised numpy, no loops over history.

    Per-feeder state arrays (int64, shape [n], valid for the current slot t):
        cum_hours    total shed slots in [0, t)
        run_len      length of the run ending at t-1 (0 if not shed at t-1)
        since_end    off-slots since the last run ended (huge if never shed)
        day_hours    shed slots so far in the calendar day containing t
    """

    def __init__(self, inst: Instance):
        self.inst = inst
        p = inst.params
        self.max_consec, self.min_gap, self.max_daily = p.max_consec, p.min_gap, p.max_daily
        n = inst.n
        self.sheddable = inst.noncritical_mask.copy()
        self.cum_hours = np.zeros(n, dtype=np.int64)
        self.run_len = np.zeros(n, dtype=np.int64)
        self.since_end = np.full(n, _NEVER, dtype=np.int64)
        self.day_hours = np.zeros(n, dtype=np.int64)
        self.t = 0
        self.x = np.zeros((n, inst.H), dtype=bool)
        self._pending = np.zeros(n, dtype=bool)
        self._elig = self._compute_eligible()

    # ------------------------------------------------------------ queries
    def _compute_eligible(self) -> np.ndarray:
        in_run = self.run_len > 0
        temporal = np.where(in_run, self.run_len < self.max_consec,
                            self.since_end >= self.min_gap)
        return self.sheddable & temporal & (self.day_hours < self.max_daily)

    def _check_t(self, t: int) -> None:
        if t != self.t:
            raise ValueError(f"state is at slot {self.t}, not {t}")

    @property
    def done(self) -> bool:
        return self.t >= self.inst.H

    def can_shed(self, i: int, t: int) -> bool:
        """True iff shedding feeder i in slot t keeps constraints 2-5 satisfied."""
        self._check_t(t)
        return bool(self._elig[i])

    def eligible_mask(self, t: int) -> np.ndarray:
        """Bool [n] copy: can_shed(i, t) for all i."""
        self._check_t(t)
        return self._elig.copy()

    def continuing_mask(self, t: int) -> np.ndarray:
        """Bool [n]: feeders shed at t-1 whose run may legally continue at t."""
        self._check_t(t)
        return self._elig & (self.run_len > 0)

    @property
    def pending(self) -> np.ndarray:
        """Bool [n]: feeders committed for the current slot so far."""
        return self._pending.copy()

    # ------------------------------------------------------------ updates
    def commit(self, i: int, t: int) -> None:
        """Mark feeder i as shed in the current slot t (must be allowed)."""
        self._check_t(t)
        if not self._elig[i]:
            raise ValueError(f"feeder {i} cannot be shed in slot {t}")
        self._pending[i] = True

    def uncommit(self, i: int, t: int) -> None:
        """Undo `commit(i, t)` before the slot is advanced."""
        self._check_t(t)
        self._pending[i] = False

    def advance(self) -> None:
        """Finalise the current slot with the pending set and move to t+1. O(n)."""
        if self.done:
            raise ValueError("horizon already complete")
        shed = self._pending
        t = self.t
        self.x[:, t] = shed
        self.cum_hours += shed
        self.day_hours += shed
        self.since_end = np.where(shed, 0, np.minimum(self.since_end + 1, _NEVER))
        self.run_len = np.where(shed, self.run_len + 1, 0)
        self.t = t + 1
        if self.t % SLOTS_PER_DAY == 0:
            self.day_hours[:] = 0
        self._pending = np.zeros(self.inst.n, dtype=bool)
        self._elig = self._compute_eligible()

    def commit_slot(self, t: int, shed) -> None:
        """Commit a whole slot at once (indices or bool mask [n]) and advance."""
        self._check_t(t)
        shed = np.asarray(shed)
        if shed.dtype != bool:
            m = np.zeros(self.inst.n, dtype=bool)
            m[shed.astype(np.int64)] = True
            shed = m
        if (shed & ~self._elig).any():
            bad = np.flatnonzero(shed & ~self._elig)
            raise ValueError(f"feeders {bad.tolist()} cannot be shed in slot {t}")
        self._pending = shed.copy()
        self.advance()

    def rewind(self, t: int) -> None:
        """Recompute the state at slot t by replaying x[:, :t] (x[:, t:] is
        cleared). O(t * n); used only by the rare repair step."""
        x = self.x.copy()
        self.__init__(self.inst)
        for s in range(t):
            self._pending = x[:, s].copy()
            self.advance()

    def to_solution(self, solver_name: str, runtime_s: float = 0.0,
                    meta: dict | None = None) -> Solution:
        return Solution(self.x.copy(), solver_name=solver_name, runtime_s=runtime_s,
                        meta=dict(meta or {}))


def _removal_options(row_prefix: np.ndarray, t: int) -> list[np.ndarray]:
    """Candidate sets of earlier shed slots of one feeder to un-shed so that it
    may become sheddable at t: any single shed slot in the current calendar
    day (frees daily-cap hours), and every trailing suffix of its latest run
    (frees min_gap / max_consec)."""
    day_start = (t // SLOTS_PER_DAY) * SLOTS_PER_DAY
    opts = [np.array([s]) for s in np.flatnonzero(row_prefix[day_start:t]) + day_start]
    shed = np.flatnonzero(row_prefix)
    if shed.size:
        end = shed[-1]
        start = end
        while start - 1 >= 0 and row_prefix[start - 1]:
            start -= 1
        for k in range(end - 1, start - 1, -1):   # suffixes, shortest first
            opts.append(np.arange(k, end + 1))
    return opts


def repair_slot(st: ConstraintState, t: int, chosen: np.ndarray) -> tuple[np.ndarray, int]:
    """Try to cover S[t] when the eligible feeders are not enough.

    Repeatedly picks a non-critical feeder j that is blocked at t and un-sheds
    some of its earlier slots (see `_removal_options`) so that feeder j's row
    with x[j,t]=1 satisfies constraints 3-5. Each earlier slot r that would
    become uncovered gets a substitute feeder k (not shed at r, best fit:
    smallest L[k,r] that restores coverage) whose own row, with x[k,r]=1 and
    its current decision at t, also satisfies constraints 3-5. All temporal
    checks use `temporal_violations`, the same code `check_feasibility`
    uses, so a repair can never introduce a violation. Among valid repairs it
    takes the largest L[j,t]. Stops when S[t] is covered or no repair exists;
    the state is then rewound to t.

    Returns (new chosen indices, number of repairs). Only triggered on
    dead ends; each repair costs O(n^2 * t) row checks in the worst case plus
    an O(t * n) rewind.
    """
    from ..evaluate import temporal_violations  # local: avoid import cycle

    inst = st.inst
    L, S, H, p = inst.L, inst.S, inst.H, inst.params
    nc = np.flatnonzero(inst.noncritical_mask)
    mask = np.zeros(inst.n, dtype=bool)
    mask[np.asarray(chosen, dtype=np.int64)] = True
    x = st.x
    covered = (L[:, :t] * x[:, :t]).sum(axis=0)

    def row_ok(i, adds=(), removes=(), at_t=None):
        row = np.zeros(H, dtype=bool)
        row[:t] = x[i, :t]
        row[list(removes)] = False
        row[list(adds)] = True
        row[t] = mask[i] if at_t is None else at_t
        return not temporal_violations(row, p, i)

    def plan_for(j):
        """Return (removals, [(r, k), ...]) or None."""
        for rem in _removal_options(x[j, :t], t):
            if not row_ok(j, removes=rem, at_t=True):
                continue
            subs, added = [], {}
            for r in rem:
                deficit = S[r] - COVER_TOL - (covered[r] - L[j, r])
                if deficit <= 0:
                    continue
                cands = [k for k in nc if k != j and not x[k, r] and L[k, r] >= deficit
                         and row_ok(k, adds=added.get(k, []) + [r])]
                if not cands:
                    break
                k = min(cands, key=lambda k: L[k, r])
                subs.append((r, k))
                added.setdefault(k, []).append(r)
            else:
                return rem, subs
        return None

    repairs = 0
    while L[mask, t].sum() < S[t] - COVER_TOL:
        best = None
        for j in sorted(np.flatnonzero(inst.noncritical_mask & ~mask), key=lambda j: -L[j, t]):
            plan = plan_for(j)
            if plan is not None:
                best = (j, *plan)
                break
        if best is None:
            break
        j, rem, subs = best
        x[j, rem] = False
        covered[rem] -= L[j, rem]
        for r, k in subs:
            x[k, r] = True
            covered[r] += L[k, r]
        mask[j] = True
        repairs += 1
    if repairs:
        st.rewind(t)
    return np.flatnonzero(mask), repairs


def fill_in_order(order: np.ndarray, loads: np.ndarray, need: float) -> np.ndarray:
    """Smallest prefix of `order` whose loads sum to >= need (within COVER_TOL).

    Returns all of `order` if even that is not enough, and an empty array if
    need <= 0. O(len(order)) via cumsum + searchsorted.
    """
    order = np.asarray(order, dtype=np.int64)
    if need <= COVER_TOL or order.size == 0:
        return order[:0]
    cs = np.cumsum(loads[order])
    k = int(np.searchsorted(cs, need - COVER_TOL, side="left"))
    return order if k >= order.size else order[:k + 1]


class FlipChecker:
    """O(max_consec + min_gap) check of whether flipping one cell x[i,t] keeps
    row i temporally valid (constraints 2-5), with apply/undo.

    Precondition: every row is valid (no `temporal_violations`, critical rows
    all 0) when `can_flip` is called. Under that precondition the verdict is
    exactly "temporal_violations(row after flip) is empty" (plus protection),
    with the same semantics: continuous timeline across midnight, calendar-day
    cap, at least min_gap off-slots between runs. Only the cells around t are
    inspected:

    * 0 -> 1 at t: day count of day(t) < max_daily; the merged run
      [t-left, t+right] (left/right = adjacent 1s, at most max_consec each in
      a valid row) has length <= max_consec; and if min_gap >= 2, there are no
      1s in [a-g, a-2] and [b+2, b+g] (a-1 and b+1 are 0 by maximality). Other
      runs and gaps are unchanged.
    * 1 -> 0 at t: runs only shrink and gaps only grow, except when t splits a
      run (x[t-1] = x[t+1] = 1), which leaves a gap of 1 < min_gap if
      min_gap >= 2. The daily count only decreases.

    Two sequential flips (e.g. a shift: off at t, then on at t') are exact as
    long as each intermediate state is valid, which is how the local search
    uses it (off first, rollback if the second flip is rejected).

    rows are bytearrays (fast scalar access); day counts are python int lists.
    """

    def __init__(self, x, params, sheddable=None):
        x = np.asarray(x, dtype=bool)
        self.n, self.H = x.shape
        self.c, self.g, self.cap = params.max_consec, params.min_gap, params.max_daily
        self.rows = [bytearray(r.astype(np.uint8).tobytes()) for r in x]
        nd = -(-self.H // SLOTS_PER_DAY)
        self.day = [[sum(r[d * SLOTS_PER_DAY:(d + 1) * SLOTS_PER_DAY]) for d in range(nd)]
                    for r in self.rows]
        self.sheddable = ([True] * self.n if sheddable is None
                          else [bool(s) for s in sheddable])

    def can_flip(self, i: int, t: int) -> bool:
        r = self.rows[i]
        if r[t]:                                   # 1 -> 0
            g = self.g
            return not (g >= 2 and 0 < t < self.H - 1 and r[t - 1] and r[t + 1])
        # 0 -> 1
        if not self.sheddable[i] or self.day[i][t // SLOTS_PER_DAY] >= self.cap:
            return False
        c, H = self.c, self.H
        a = t
        while a > 0 and r[a - 1]:
            a -= 1
        b = t
        while b < H - 1 and r[b + 1]:
            b += 1
        if b - a + 1 > c:
            return False
        g = self.g
        if g >= 2:
            for s in range(max(0, a - g), a - 1):
                if r[s]:
                    return False
            for s in range(b + 2, min(H, b + g + 1)):
                if r[s]:
                    return False
        return True

    def can_set(self, i: int, t: int, value: bool) -> bool:
        return bool(self.rows[i][t]) == bool(value) or self.can_flip(i, t)

    def apply(self, i: int, t: int) -> None:
        """Flip x[i,t] (no check) and update the day counter."""
        r = self.rows[i]
        if r[t]:
            r[t] = 0
            self.day[i][t // SLOTS_PER_DAY] -= 1
        else:
            r[t] = 1
            self.day[i][t // SLOTS_PER_DAY] += 1

    undo = apply     # a flip is its own inverse

    def to_array(self) -> np.ndarray:
        return np.array([list(r) for r in self.rows], dtype=bool).reshape(self.n, self.H)
