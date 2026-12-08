"""Fairness-first greedy constructive solver."""
from __future__ import annotations

import time

import numpy as np

from ..evaluate import COVER_TOL, gini
from ..model import Instance, Solution
from .base import Solver
from .common import ConstraintState, fill_in_order, repair_slot

TIEBREAKS = ("load_desc", "load_asc")


class GreedySolver(Solver):
    """Slot-by-slot greedy: shed the feeders that have suffered least so far.

    For each slot t:
      1. Eligible = non-critical feeders with `ConstraintState.can_shed(i, t)`.
      2. Rank by cumulative shed hours ascending. Ties are broken by
         (if continue_bonus) feeders whose current run can legally continue
         first, then by load: "load_asc" (default since session 6) or
         "load_desc" (fewer feeders needed per slot).
         continue_bonus effect: among equally-treated feeders, extending an
         outage that is already in progress (up to max_consec) is preferred
         over switching another feeder off, so outages come in fewer, longer
         blocks and fewer switching operations happen. It never overrides
         the fairness ordering, since it only breaks ties in cumulative hours.
      3. Take feeders in rank order until sum L[i,t] >= S[t]. If all eligible
         feeders together cannot cover S[t], call `repair_slot` (un-shed
         earlier hours of a blocked feeder where that slot has surplus); if
         still uncovered, shed everything allowed, record t in
         meta["uncovered_slots"] and continue.
      4. Trim: walk the chosen feeders from highest cumulative hours down
         (larger load first on ties) and drop any whose removal keeps S[t]
         covered. One pass is enough: removals only lower the total, so a
         feeder that could not be dropped earlier cannot be dropped later.
      5. Best-fit swap (if swap=True, at most `max_swaps` accepted swaps per
         slot): for a chosen feeder c (highest cumulative hours first), find
         the unchosen eligible feeder u with cum[u] < cum[c] whose swap still
         covers S[t] with the smallest resulting overshoot. Accept if the local
         objective gini(cum after this slot) + lam * slot_overshoot / sum(S)
         strictly decreases. Since cum[u] < cum[c], the swap is a
         Pigou-Dalton transfer and never raises Gini; it is rejected only if
         the extra overshoot outweighs the fairness gain.
         In practice this almost never fires: step 2 already chose a
         lowest-cum-hours prefix, so an unchosen feeder with *fewer* hours
         only exists if trim removed it while keeping a higher-hours one.
         It is kept as a cheap safety net (0 swaps on all benchmark seeds).

    FROZEN DEFAULTS (session 6, 2026-12-08): continue_bonus=True,
    tiebreak="load_asc". Chosen by mean objective on the tuning instances
    (seeds 0-9, n in {50, 200}, D=1, lam=1; results/tuning_summary.md):
    0.0451 vs 0.0603 (False, load_asc), 0.0622 (False, load_desc, the old
    default) and 0.0656 (True, load_desc); best at both n separately.
    (Session 3 had preferred continue_bonus=False, but only with load_desc,
    on seeds 0-4 at other sizes.) Not to be re-tuned on test seeds.

    Complexity per slot: O(n log n) for the ranking sort; trim is O(k)
    (k = feeders chosen); swap does at most `max_swaps` accepted plus k
    tried candidates per round, each O(n) to scan plus an O(n log n) Gini
    evaluation. Total O(H * max_swaps * k * n log n) worst case, in practice
    close to O(H * n log n) because few swaps qualify. Deterministic: `seed`
    is unused. `time_limit` is ignored (the solver is single-pass).
    """

    name = "greedy"

    def __init__(self, tiebreak: str = "load_asc", continue_bonus: bool = True,
                 swap: bool = True, max_swaps: int = 5, lam: float = 1.0):
        if tiebreak not in TIEBREAKS:
            raise ValueError(f"tiebreak must be one of {TIEBREAKS}")
        self.tiebreak = tiebreak
        self.continue_bonus = continue_bonus
        self.swap = swap
        self.max_swaps = max_swaps
        self.lam = lam

    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        t0 = time.perf_counter()
        st = ConstraintState(inst)
        nc = inst.noncritical_mask
        total_s = float(inst.S.sum())
        norm = self.lam / total_s if total_s > 0 else self.lam
        uncovered: list[int] = []
        n_trimmed = n_swaps = n_repairs = 0

        for t in range(inst.H):
            Lt, need = inst.L[:, t], float(inst.S[t])
            elig = np.flatnonzero(st.eligible_mask(t))
            if need <= COVER_TOL:
                st.commit_slot(t, elig[:0])
                continue

            cum = st.cum_hours
            cont = (st.run_len[elig] > 0) if self.continue_bonus else np.zeros(elig.size, bool)
            load_key = -Lt[elig] if self.tiebreak == "load_desc" else Lt[elig]
            order = elig[np.lexsort((load_key, ~cont, cum[elig]))]   # last key = primary
            chosen = fill_in_order(order, Lt, need)
            total = float(Lt[chosen].sum())

            if total < need - COVER_TOL:
                chosen, k = repair_slot(st, t, chosen)
                n_repairs += k
                if float(Lt[chosen].sum()) < need - COVER_TOL:
                    uncovered.append(t)
            else:
                # 4. trim
                tord = chosen[np.lexsort((-Lt[chosen], -cum[chosen]))]
                keep = np.ones(tord.size, dtype=bool)
                for k, i in enumerate(tord):
                    if total - Lt[i] >= need - COVER_TOL:
                        total -= Lt[i]
                        keep[k] = False
                n_trimmed += int((~keep).sum())
                chosen = tord[keep]

                # 5. best-fit swap
                if self.swap and self.max_swaps > 0:
                    chosen, total, k_sw = self._swaps(st, elig, chosen, total, Lt,
                                                      need, nc, norm)
                    n_swaps += k_sw

            st.commit_slot(t, chosen)

        return st.to_solution(self.name, time.perf_counter() - t0, {
            "uncovered_slots": uncovered, "n_trimmed": n_trimmed, "n_swaps": n_swaps,
            "n_repairs": n_repairs,
            "tiebreak": self.tiebreak, "continue_bonus": self.continue_bonus,
        })

    def _swaps(self, st, elig, chosen, total, Lt, need, nc, norm):
        cum = st.cum_hours

        def local_obj(ch, tot):
            v = cum.copy()
            v[ch] += 1
            return gini(v[nc]) + norm * max(0.0, tot - need)

        cur = local_obj(chosen, total)
        accepted = 0
        while accepted < self.max_swaps:
            unchosen = np.setdiff1d(elig, chosen, assume_unique=True)
            if unchosen.size == 0:
                break
            improved = False
            for c in chosen[np.argsort(-cum[chosen], kind="stable")]:
                new_tot = total - Lt[c] + Lt[unchosen]
                ok = (cum[unchosen] < cum[c]) & (new_tot >= need - COVER_TOL)
                if not ok.any():
                    continue
                j = np.flatnonzero(ok)[np.argmin(new_tot[ok])]
                u = unchosen[j]
                cand = np.where(chosen == c, u, chosen)
                val = local_obj(cand, float(new_tot[j]))
                if val < cur - 1e-12:
                    chosen, total, cur = cand, float(new_tot[j]), val
                    accepted += 1
                    improved = True
                    break
            if not improved:
                break
        return chosen, total, accepted
