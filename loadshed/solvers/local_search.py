"""Local search: simulated annealing (mode="sa") or hill climbing (mode="hill").

Design: temporal constraints are ROW-local (one feeder) and coverage is
COLUMN-local (one slot). A move flips at most two cells, so it re-checks only
the touched rows (`FlipChecker`, O(max_consec + min_gap)) and slots (O(1)),
and the fairness term is updated in O(1):

  P = sum_{i<j} |h_i - h_j|, Gini = P / (m * sum h)   (true Gini, = evaluate)
  cnt_le[v] = #{feeders with h <= v}
  h_k: v -> v+1   dP = (cnt_le[v] - 1) - (m - cnt_le[v]),  then cnt_le[v] -= 1
  h_k: v -> v-1   dP = (m - cnt_le[v-1] - 1) - cnt_le[v-1], then cnt_le[v-1] += 1
  (every other feeder j contributes +-1 depending on h_j <= v or >= v+1)

Search objective (minimise), equal to `evaluate`'s objective when feasible:
  f = gini + lam * overshoot / sum(S) + unmet_penalty * unmet / sum(S)
with unmet_t = S_t - cov_t if that exceeds COVER_TOL, else 0 (so "no unmet
slot" is exactly check_feasibility's coverage test). Moves never create
temporal violations; the only infeasibility is unmet coverage, which is
penalised.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np

from ..evaluate import COVER_TOL, check_feasibility, evaluate, temporal_violations
from ..model import Instance, Solution
from .base import Solver
from .common import FlipChecker

MOVES = ("remove", "swap", "shift", "add")
DEFAULT_WEIGHTS = {"remove": 0.25, "swap": 0.35, "shift": 0.25, "add": 0.15}


class _LSState:
    """Incremental state over the m sheddable feeders (internal index k)."""

    def __init__(self, inst: Instance, x0: np.ndarray, lam: float, mu: float):
        self.idx = np.flatnonzero(inst.noncritical_mask)
        m = self.m = int(self.idx.size)
        H = self.H = inst.H
        self.chk = FlipChecker(x0[self.idx], inst.params)
        self.rows = self.chk.rows
        self.L = [[float(v) for v in inst.L[i]] for i in self.idx]
        self.S = [float(v) for v in inst.S]
        total_s = float(inst.S.sum())
        self.no = lam / total_s if total_s > 0 else lam
        self.nu = mu / total_s if total_s > 0 else mu
        self.shed = [[] for _ in range(H)]
        self.pos = [dict() for _ in range(H)]
        for k, r in enumerate(self.rows):
            for t in range(H):
                if r[t]:
                    self.pos[t][k] = len(self.shed[t])
                    self.shed[t].append(k)
        self.h = [sum(r) for r in self.rows]
        self.sumh = sum(self.h)
        self.cnt_le = [0] * (H + 2)
        for v in self.h:
            self.cnt_le[v] += 1
        for v in range(1, H + 2):
            self.cnt_le[v] += self.cnt_le[v - 1]
        hs = sorted(self.h)
        self.P = sum(v * (2 * j - m + 1) for j, v in enumerate(hs))
        self.recompute_coverage()

    # -------------------------------------------------------------- coverage
    def recompute_coverage(self) -> None:
        """Exact O(mH) recomputation (also used periodically against drift)."""
        H, S = self.H, self.S
        self.cov = [0.0] * H
        for k in range(self.m):
            r, Lk = self.rows[k], self.L[k]
            for t in range(H):
                if r[t]:
                    self.cov[t] += Lk[t]
        self.over = 0.0
        self.unmet = 0.0
        self.unmet_slots = []
        self.unmet_pos = {}
        for t in range(H):
            d = self.cov[t] - S[t]
            if d > 0:
                self.over += d
            elif -d > COVER_TOL:
                self.unmet += -d
                self.unmet_pos[t] = len(self.unmet_slots)
                self.unmet_slots.append(t)

    # -------------------------------------------------------------- objective
    def gini(self) -> float:
        return self.P / (self.m * self.sumh) if self.sumh > 0 else 0.0

    def objective(self) -> float:
        g = self.P / (self.m * self.sumh) if self.sumh > 0 else 0.0
        return g + self.no * self.over + self.nu * self.unmet

    # -------------------------------------------------------------- the flip
    def flip(self, k: int, t: int) -> None:
        """Toggle x[k,t] and update every incremental quantity. O(1)."""
        r = self.rows[k]
        on = r[t]
        Lv = self.L[k][t]
        s = self.S[t]
        c0 = self.cov[t]
        d0 = c0 - s
        c1 = c0 - Lv if on else c0 + Lv
        self.cov[t] = c1
        d1 = c1 - s
        # overshoot / unmet deltas
        if d0 > 0:
            self.over -= d0
        if d1 > 0:
            self.over += d1
        u0 = -d0 > COVER_TOL
        u1 = -d1 > COVER_TOL
        if u0:
            self.unmet += d0
        if u1:
            self.unmet -= d1
        if u0 != u1:
            us, up = self.unmet_slots, self.unmet_pos
            if u1:
                up[t] = len(us)
                us.append(t)
            else:
                j = up.pop(t)
                last = us.pop()
                if last != t:
                    us[j] = last
                    up[last] = j
        # row + day counter
        self.chk.apply(k, t)
        # slot shed list
        sh, ps = self.shed[t], self.pos[t]
        if on:
            j = ps.pop(k)
            last = sh.pop()
            if last != k:
                sh[j] = last
                ps[last] = j
        else:
            ps[k] = len(sh)
            sh.append(k)
        # hours + pairwise sum
        hv = self.h[k]
        cl = self.cnt_le
        if on:
            c = cl[hv - 1]
            self.P += (self.m - c - 1) - c
            cl[hv - 1] = c + 1
            self.h[k] = hv - 1
            self.sumh -= 1
        else:
            c = cl[hv]
            self.P += (c - 1) - (self.m - c)
            cl[hv] = c - 1
            self.h[k] = hv + 1
            self.sumh += 1

    def snapshot(self) -> list[bytes]:
        return [bytes(r) for r in self.rows]

    def to_x(self, rows, n: int) -> np.ndarray:
        x = np.zeros((n, self.H), dtype=bool)
        if self.m:
            x[self.idx] = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(self.m, self.H)
        return x


class LocalSearchSolver(Solver):
    """Simulated annealing / hill climbing over schedules, started from a
    constructive solution (`init`, resolved through the registry).

    Each iteration picks a slot t (an unmet slot with probability
    p_unmet_slot when any exist), then a move by `move_weights`:
      remove  turn off a shed feeder at t (tournament: higher hours) if t stays covered
      swap    at t, replace shed feeder i (higher hours) by unshed eligible j
              (lowest hours of a few samples)
      shift   move one shed hour of feeder i from t to t' (|t'-t| <= shift_window,
              or anywhere in t's day): off at t, then on at t', with rollback
      add     turn on an eligible feeder (lowest hours of a few samples) at an
              unmet slot; if none is unmet, at t with probability p_add_anywhere.
              At an unmet slot, half the time (always if no feeder is
              eligible) it instead does a "pull": move one shed hour of a
              feeder from elsewhere in the day into the unmet slot.
    Invalid proposals (temporal violation or no candidate) are counted as
    proposed but not evaluated. Acceptance: Metropolis (sa) or delta <= 0
    (hill). T0=None calibrates T0 from 300 sampled moves at the init state so
    that the mean Metropolis acceptance probability of the sampled worsening
    moves equals `accept0` (solved by bisection).
    FROZEN DEFAULTS (session 6, 2026-12-08): mode="sa", accept0=0.1,
    cooling="auto". Tuned on seeds 0-9 at n=50 (10 s) and n=200 (20 s), D=1,
    single-threaded (results/tuning_summary.md). Mean objective over the 20
    tuning instances: accept0=0.1/auto 0.0131, 0.05/auto 0.0155, 0.2/auto
    0.0186 (the session-4 default), 0.02/auto 0.0202, hill 0.0297. Hill was
    worse than the chosen SA on 18/20 instances (paired Wilcoxon p=2e-4). A
    fixed schedule (T *= 0.9995 per 100 iterations) at accept0=0.1 averaged
    0.0113, but the difference from auto was within noise (11/20, p=0.17),
    so the budget-aware "auto" was kept. Session-4 history: 0.5 ran too hot
    (n=50: 0.053 vs hill 0.032). Moves that create or increase unmet
    coverage are left out of the sample: their penalty (unmet_penalty ×
    deficit / sum S) is about 100x a typical fairness/overshoot delta. Including
    them set T0 ≈ 2-5x the whole objective, so SA kept breaking coverage and
    never beat its greedy start.
    Cooling:
      cooling="auto" (default): budget-aware geometric schedule
          T = T0 * T_end_ratio ** progress, where progress in [0, 1] is the
          fraction of this restart's iteration or time budget used (whichever
          is further along), updated every 256 iterations.
      cooling=<float>: fixed geometric T *= cooling every cool_every iterations.
    Why auto is the default: with the calibrated T0 (about 2-5x the whole
    objective) the fixed 0.999 / 100 iterations leaves T at about 0.14 * T0
    after 200k iterations. SA then random-walks for the entire run
    (n=50: final objective 0.19, never better than its greedy start), while
    hill climbing reaches 0.03.

    Budget: `time_limit` seconds and/or `max_iters`, whichever comes first.
    time_limit=None means 10 s if max_iters is None, and no time limit
    otherwise. With only max_iters the result is fully deterministic. The
    budget is split evenly over `restarts`; each restart starts from the init
    solution with its own RNG stream.

    Returns the best state seen (best feasible state preferred; otherwise
    the best penalised one). meta: init, init_objective, best_objective
    (evaluate), search_best_objective, final_objective (last state), iters,
    iters_per_s, moves {type: {proposed, accepted, improved, invalid}}, T0,
    final_T, restarts, trace [(elapsed_s, best feasible objective or inf)],
    verified_feasible, mode, init_rows_reset.
    """

    name = "local_search"

    def __init__(self, lam: float = 1.0, init: str = "greedy", mode: str = "sa",
                 T0: float | None = None, cooling: float | str = "auto",
                 cool_every: int = 100, T_end_ratio: float = 1e-4,
                 accept0: float = 0.1,
                 max_iters: int | None = None, restarts: int = 1,
                 unmet_penalty: float = 50.0, move_weights: dict | None = None,
                 trace_every_s: float = 0.25, shift_window: int = 3,
                 p_add_anywhere: float = 0.1, p_unmet_slot: float = 0.5):
        if mode not in ("sa", "hill"):
            raise ValueError("mode must be 'sa' or 'hill'")
        if init == self.name:
            raise ValueError("init cannot be local_search itself")
        w = dict(DEFAULT_WEIGHTS)
        if move_weights:
            unknown = set(move_weights) - set(MOVES)
            if unknown:
                raise ValueError(f"unknown move types {sorted(unknown)}")
            w.update(move_weights)
        if sum(w.values()) <= 0:
            raise ValueError("move weights must sum to > 0")
        self.lam, self.init, self.mode = lam, init, mode
        if cooling != "auto" and not (isinstance(cooling, (int, float)) and 0 < cooling <= 1):
            raise ValueError("cooling must be 'auto' or a number in (0, 1]")
        self.T0, self.cooling, self.cool_every = T0, cooling, int(cool_every)
        self.T_end_ratio = T_end_ratio
        if not 0 < accept0 < 1:
            raise ValueError("accept0 must be in (0, 1)")
        self.accept0 = accept0
        self.max_iters, self.restarts = max_iters, max(1, int(restarts))
        self.mu = unmet_penalty
        self.move_weights = w
        self.trace_every_s = trace_every_s
        self.shift_window = shift_window
        self.p_add_anywhere, self.p_unmet_slot = p_add_anywhere, p_unmet_slot

    # ------------------------------------------------------------------
    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        t_start = time.perf_counter()
        from . import get_solver   # local: registry imports this module

        if time_limit is None and self.max_iters is None:
            time_limit = 10.0
        init_sol = get_solver(self.init).solve(inst, seed=seed)
        x0 = init_sol.x.copy()
        # defensive: constructive solvers never violate 2-5, but the search
        # requires valid rows; reset any invalid row to all-off
        x0[inst.critical_mask] = False
        reset = [int(i) for i in np.flatnonzero(inst.noncritical_mask)
                 if temporal_violations(x0[i], inst.params, int(i))]
        for i in reset:
            x0[i] = False
        init_obj = evaluate(inst, init_sol, lam=self.lam)["objective"]

        stats = {mv: {"proposed": 0, "accepted": 0, "improved": 0, "invalid": 0}
                 for mv in MOVES}
        trace: list[tuple[float, float]] = []
        best = None        # (key, rows, state_for_to_x)
        iters_total = 0
        T0_used, T_final = None, None
        last_obj = None
        n_r = self.restarts
        for r in range(n_r):
            rng = random.Random(seed * 1_000_003 + r * 7919 + 17)
            st = _LSState(inst, x0, self.lam, self.mu)
            tl = None if time_limit is None else time_limit / n_r
            it = None if self.max_iters is None else self.max_iters // n_r
            res = self._run(st, rng, tl, it, stats, trace, t_start,
                            None if best is None else best[0])
            iters_total += res["iters"]
            T0_used = res["T0"] if T0_used is None else T0_used
            T_final = res["T"]
            last_obj = res["final_objective"]
            if best is None or res["best_key"] < best[0]:
                best = (res["best_key"], res["best_rows"], st)

        key, rows, st = best
        x = st.to_x(rows, inst.n)
        elapsed = time.perf_counter() - t_start
        sol = Solution(x, solver_name=self.name, runtime_s=elapsed)
        m = evaluate(inst, sol, lam=self.lam)
        trace.append((elapsed, m["objective"] if m["feasible"] else math.inf))
        sol.meta = {
            "init": self.init, "init_objective": init_obj, "mode": self.mode,
            "best_objective": m["objective"], "search_best_objective": key[1],
            "final_objective": last_obj, "iters": iters_total,
            "iters_per_s": iters_total / max(elapsed, 1e-9),
            "moves": stats, "T0": T0_used, "final_T": T_final, "restarts": n_r,
            "trace": trace, "init_rows_reset": reset,
            "verified_feasible": check_feasibility(inst, sol)[0],
        }
        return sol

    # ------------------------------------------------------------------
    def _propose(self, st: _LSState, rng: random.Random, mv: str, t: int):
        """Apply a random valid move of type mv at slot t; return the list of
        applied flips (to undo in reverse) or None if no valid move."""
        shed, h, chk, m, H = st.shed[t], st.h, st.chk, st.m, st.H
        rows = st.rows
        rand, randrange = rng.random, rng.randrange
        if mv == "remove":
            if not shed:
                return None
            i = shed[randrange(len(shed))]
            j = shed[randrange(len(shed))]
            if h[j] > h[i]:
                i = j
            if st.cov[t] - st.L[i][t] < st.S[t] - COVER_TOL or not chk.can_flip(i, t):
                return None
            st.flip(i, t)
            return [(i, t)]
        if mv == "swap":
            if not shed:
                return None
            i = shed[randrange(len(shed))]
            j2 = shed[randrange(len(shed))]
            if h[j2] > h[i]:
                i = j2
            if not chk.can_flip(i, t):
                return None
            j = self._pick_unshed(st, rng, t)
            if j is None:
                return None
            st.flip(i, t)
            st.flip(j, t)
            return [(i, t), (j, t)]
        if mv == "shift":
            if not shed:
                return None
            i = shed[randrange(len(shed))]
            if rand() < 0.5:
                w = self.shift_window
                t2 = t + randrange(-w, w)
                if t2 >= t:
                    t2 += 1
            else:
                d0 = (t // 24) * 24
                t2 = d0 + randrange(min(24, H - d0))
            if t2 < 0 or t2 >= H or t2 == t or rows[i][t2] or not chk.can_flip(i, t):
                return None
            st.flip(i, t)
            if not chk.can_flip(i, t2):
                st.flip(i, t)
                return None
            st.flip(i, t2)
            return [(i, t), (i, t2)]
        # add
        unmet = bool(st.unmet_slots)
        if unmet:
            t = st.unmet_slots[randrange(len(st.unmet_slots))]
        elif rand() >= self.p_add_anywhere:
            return None
        j = self._pick_unshed(st, rng, t)
        if unmet and (j is None or rand() < 0.5):
            pulled = self._pull(st, rng, t)
            if pulled is not None:
                return pulled
        if j is None:
            return None
        st.flip(j, t)
        return [(j, t)]

    def _pull(self, st, rng, t, tries=6):
        """Pull-shift into slot t: for a feeder k not shed at t, move one of its
        shed hours in t's day (or within shift_window) to t: off at t2, then on
        at t, with rollback. Unlike `add`, this can cover a slot where no
        feeder is eligible because of the caps (what `repair_slot` does)."""
        rows, chk, H, w = st.rows, st.chk, st.H, self.shift_window
        d0 = (t // 24) * 24
        lo, hi = min(d0, max(0, t - w)), max(min(H, d0 + 24), min(H, t + w + 1))
        for _ in range(tries):
            k = rng.randrange(st.m)
            r = rows[k]
            if r[t]:
                continue
            cands = [s for s in range(lo, hi) if r[s]]
            if not cands:
                continue
            t2 = cands[rng.randrange(len(cands))]
            if not chk.can_flip(k, t2):
                continue
            st.flip(k, t2)
            if chk.can_flip(k, t):
                st.flip(k, t)
                return [(k, t2), (k, t)]
            st.flip(k, t2)
        return None

    @staticmethod
    def _pick_unshed(st, rng, t, tries=6):
        """Lowest-hours feeder among a few random unshed, eligible ones."""
        best, bh = None, None
        rows, h, chk, m = st.rows, st.h, st.chk, st.m
        for _ in range(tries):
            k = rng.randrange(m)
            if not rows[k][t] and (bh is None or h[k] < bh) and chk.can_flip(k, t):
                best, bh = k, h[k]
        return best

    def _calibrate_T0(self, st: _LSState, rng, names, cum) -> float:
        pos = []
        f0 = st.objective()
        u0 = st.unmet
        H = st.H
        for _ in range(300):
            mv = names[_pick(cum, rng.random())]
            flips = self._propose(st, rng, mv, rng.randrange(H))
            if flips is None:
                continue
            d = st.objective() - f0
            more_unmet = st.unmet > u0 + COVER_TOL
            for k, t in reversed(flips):
                st.flip(k, t)
            if d > 1e-12 and not more_unmet:
                pos.append(d)
        if not pos:
            return 1e-3
        # T0 such that the MEAN acceptance probability of the sampled
        # worsening moves is 0.5: solve mean(exp(-d/T)) = 0.5 (bisection on log T)
        d = np.asarray(pos)
        lo, hi = math.log(d.min() * 1e-3), math.log(d.max() * 1e3)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.exp(-d / math.exp(mid)).mean() < self.accept0:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi))

    def _run(self, st, rng, time_limit, max_iters, stats, trace, t_start, prev_best_key):
        names = list(MOVES)
        tot = sum(self.move_weights[k] for k in names)
        cum, acc = [], 0.0
        for k in names:
            acc += self.move_weights[k] / tot
            cum.append(acc)
        sa = self.mode == "sa"
        T = (self.T0 if self.T0 is not None else self._calibrate_T0(st, rng, names, cum)) \
            if sa else 0.0
        T0 = T if sa else None
        if st.m == 0:
            key = (0 if not st.unmet_slots else 1, st.objective())
            return {"iters": 0, "T0": T0, "T": T, "best_key": key,
                    "best_rows": st.snapshot(), "final_objective": key[1]}

        f = st.objective()
        best_key = (0 if not st.unmet_slots else 1, f)
        best_rows = None
        pending = True          # current state is the best, not yet copied
        overall_best = best_key if prev_best_key is None else min(best_key, prev_best_key)

        deadline = None if time_limit is None else time.perf_counter() + time_limit
        next_trace = (time.perf_counter() - t_start) if not trace else trace[-1][0] + self.trace_every_s
        H = st.H
        rand, randrange = rng.random, rng.randrange
        p_unmet = self.p_unmet_slot
        cool_every, cooling = self.cool_every, self.cooling
        auto = cooling == "auto"
        ratio = self.T_end_ratio
        t_run0 = time.perf_counter()
        objective, flip, propose = st.objective, st.flip, self._propose
        it = 0
        while True:
            if max_iters is not None and it >= max_iters:
                break
            if (it & 255) == 0:
                now = time.perf_counter()
                if deadline is not None and now >= deadline:
                    break
                el = now - t_start
                if el >= next_trace:
                    ob = overall_best
                    trace.append((el, ob[1] if ob[0] == 0 else math.inf))
                    next_trace = el + self.trace_every_s
                if sa and auto:
                    prog = 0.0
                    if max_iters:
                        prog = it / max_iters
                    if time_limit:
                        prog = max(prog, (now - t_run0) / time_limit)
                    T = T0 * ratio ** min(1.0, prog)
                if it and (it % 65536) == 0:
                    st.recompute_coverage()      # guard against float drift
                    f = objective()
            it += 1
            if sa and not auto and it % cool_every == 0:
                T *= cooling

            r = rand()
            mv = names[0] if r < cum[0] else names[1] if r < cum[1] else \
                names[2] if r < cum[2] else names[3]
            us = st.unmet_slots
            t = us[randrange(len(us))] if us and rand() < p_unmet else randrange(H)
            s = stats[mv]
            s["proposed"] += 1
            flips = propose(st, rng, mv, t)
            if flips is None:
                s["invalid"] += 1
                continue
            f_new = objective()
            delta = f_new - f
            if delta <= 0 or (sa and T > 0 and rand() < math.exp(-delta / T)):
                s["accepted"] += 1
                if delta < -1e-15:
                    s["improved"] += 1
                key = (0 if not st.unmet_slots else 1, f_new)
                if key < best_key:
                    best_key = key
                    pending = True
                    if key < overall_best:
                        overall_best = key
                elif pending and key > best_key:
                    # leaving the best state: snapshot it (undo, copy, redo)
                    for k, tt in reversed(flips):
                        flip(k, tt)
                    best_rows = st.snapshot()
                    pending = False
                    for k, tt in flips:
                        flip(k, tt)
                f = f_new
            else:
                for k, tt in reversed(flips):
                    flip(k, tt)
        if pending:
            best_rows = st.snapshot()
        return {"iters": it, "T0": T0, "T": T, "best_key": best_key,
                "best_rows": best_rows, "final_objective": f}


def _pick(cum, r):
    for j, c in enumerate(cum):
        if r < c:
            return j
    return len(cum) - 1
