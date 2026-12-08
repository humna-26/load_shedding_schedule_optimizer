# CONTEXT — Load-Shedding Schedule Optimizer

Read this first. It is the authoritative spec for the code in `loadshed/`.
Interfaces listed here are stable; solvers and experiments build on them.

## 1. Problem

- `n` feeders, horizon of `D` days × 24 hourly slots, `H = 24·D`. Slot `t`
  belongs to day `t // 24`, hour `t % 24`.
- `L[i,t]` ≥ 0: load of feeder `i` in slot `t` (MW). `S[t]` ≥ 0: shortfall (MW).
- Decision `x[i,t] ∈ {0,1}`: 1 = feeder `i` is shed (switched off) in slot `t`.

Constraints (checked exactly by `check_feasibility`):

| # | tag | rule |
|---|-----|------|
| 1 | `coverage` | `Σ_i L[i,t]·x[i,t] ≥ S[t] − 1e-6` for every `t` (tolerance `COVER_TOL`) |
| 2 | `protection` | `x[i,t] = 0` for every feeder with class `"critical"` |
| 3 | `max_consec` | every maximal run of 1s in `x[i,:]` has length ≤ `max_consec` (default 2) |
| 4 | `min_gap` | between two consecutive maximal runs of feeder `i`, the number of 0-slots is ≥ `min_gap` (default **2**) |
| 5 | `max_daily` | `Σ_{t in day d} x[i,t] ≤ max_daily` for every feeder and day (default 6) |

Semantics:
- The horizon is **contiguous across days and not cyclic**: a run 23:00→00:00
  counts as consecutive for constraints 3 and 4; slot `H-1` is not adjacent to slot 0.
  Nothing is assumed about slots before 0 or after `H-1`.
- Because runs are maximal, the gap between them is always ≥ 1, so
  `min_gap ≤ 1` is implied by the definition and never binding. The default is
  therefore `min_gap = 2` (changed from 1 in session 2): with the defaults a
  feeder's tightest pattern is 2 h off, 2 h on, repeating.
- Days are calendar days (slots `24d … 24d+23`), not sliding 24 h windows.

Objective (bi-criteria):
- primary: minimise **Gini** of per-feeder total shed hours over non-critical feeders;
- secondary: keep **overshoot** `Σ_t max(0, Σ_i L[i,t]x[i,t] − S[t])` low.

Scalar objective used to compare solvers (lower is better), `objective(inst, sol, lam=1.0)`:

    objective = gini(shed hours of non-critical feeders) + lam · overshoot_mw / Σ_t S[t]

Overshoot is divided by total shortfall so that both terms are dimensionless
and of comparable scale: Gini ∈ [0,1), and the second term is the *fraction*
of extra MWh shed relative to what was needed. Without this, the term's value
would depend on instance size (n, D) and MW units, and `lam` would need to be
re-tuned per instance. `lam = 1` means "1% extra shedding costs as much as
0.01 Gini". If Σ S = 0, the raw overshoot is used. `evaluate` reports
`objective = inf` for infeasible schedules (its other metrics are still filled).

## 2. Package layout

```
loadshed/
  __init__.py          re-exports everything below
  model.py             Params, Instance, Solution, CLASSES, SLOTS_PER_DAY
  generator.py         generate_instance, sanity_check, SanityReport, max_shed_slots, daily_curve
  evaluate.py          check_feasibility, evaluate, objective, gini, weighted_gini,
                       shed_hours, overshoot_mw, unmet_mw, runs, temporal_violations,
                       COVER_TOL, VIOLATION_KINDS
  run.py               CLI runner (python -m loadshed.run)
  solvers/__init__.py  SOLVERS registry, register, get_solver (+ re-exports)
  solvers/base.py      Solver (abstract base class)
  solvers/common.py    ConstraintState, FlipChecker, fill_in_order, repair_slot
  solvers/baselines.py StaticSolver, RoundRobinSolver, RandomSolver
  solvers/greedy.py    GreedySolver
  solvers/ilp.py       ILPSolver, solve_cpsat, model_objective_value, default_h_ref
  solvers/local_search.py  LocalSearchSolver (SA / hill climbing), _LSState
scripts/ilp_report.py  ILP report runs (greedy vs ILP, scaling probe)
scripts/ls_report.py   local-search report runs (session 4)
  solvers/multistart.py    MultiStartSolver, LSSAx8, LSHillx8 (session 6)
experiments/           experiment harness: run_experiments (session 5), run_v2 + tuning
                       (session 6), aggregate, plot
results/ figures/      session-5 outputs (seeds 100+, pre-fix ILP) + results/tuning.csv,
                       tuning_summary.md (session 6, seeds 0-9)
results_v2/ figures_v2/  session-6 outputs (test seeds 200+); *_quick for --quick
tests/                 pytest suite (conftest.py has the hand-built tiny instance)
```

## 3. Interfaces

### model.py
```python
SLOTS_PER_DAY = 24
CLASSES = ("critical", "industrial", "residential")

@dataclass(frozen=True)
class Params:
    max_consec: int = 2      # >= 1
    min_gap: int = 2         # >= 0 (values 0 and 1 are non-binding)
    max_daily: int = 6       # 0..24

@dataclass(eq=False)
class Instance:
    n: int
    D: int
    H: int                   # must equal 24*D
    L: np.ndarray            # float [n, H], MW
    S: np.ndarray            # float [H], MW
    cls: list[str]           # len n, each in CLASSES
    consumers: np.ndarray    # int64 [n]
    params: Params = Params()
    seed: int | None = None
    # read-only properties
    critical_mask -> bool [n]
    noncritical_mask -> bool [n]
    total_load -> float [H]
    noncritical_load -> float [H]

@dataclass(eq=False)
class Solution:
    x: np.ndarray            # bool [n, H] (coerced to bool in __post_init__)
    solver_name: str = "unknown"
    runtime_s: float = 0.0
    meta: dict = {}          # free-form solver info
```
`Instance.__post_init__` validates shapes, classes and non-negativity and raises
`ValueError` on bad input. `Params` is a dataclass (not a dict).

### generator.py
```python
generate_instance(n, D=1, seed=0, shortfall_frac=0.15, critical_frac=0.08,
                  **params) -> Instance        # params: max_consec, min_gap, max_daily
sanity_check(inst) -> SanityReport             # ok: bool, issues: list[str], max_ratio: float
max_shed_slots(H, params) -> int               # per-feeder upper bound on shed slots
daily_curve(cls) -> np.ndarray[24]             # mean-1 hour-of-day multipliers
```
Generation (all randomness from one `np.random.default_rng(seed)`, fully deterministic):
1. base load per feeder ~ lognormal(median 2.5 MW, σ=0.8), clipped to [0.5, 20] MW.
2. classes: `round(critical_frac·n)` critical (≥1 if `critical_frac>0`, ≤ n−1),
   `round(0.2·n)` industrial, rest residential; assigned via a random permutation.
3. `L[i,t] = base_i · curve[cls_i][hour] · noise[i,hour]`, noise ~ lognormal(0, 0.05);
   one 24 h profile per feeder, **tiled identically** over D days.
   Curves: residential evening peak (18–21h ≈1.5× mean), industrial flat
   working-hours plateau, critical nearly flat.
4. `consumers_i = max(1, round(mean_t L[i,t] · 800 · lognormal(0, 0.2)))`.
5. `S[t] = shortfall_frac · Σ_i L[i,t] · U(0.9, 1.1)`, then clipped per slot to
   `S[t] ≤ 0.6 · noncritical_load[t]`.
6. `sanity_check` runs; if it fails, a `RuntimeWarning` is emitted (no exception).

`sanity_check` tests **necessary** (not sufficient) conditions; `max_ratio` is the
worst required/available ratio (>1 ⇒ provably infeasible):
- per slot: `S[t] ≤ noncritical_load[t]`;
- per day: `Σ_day S ≤ Σ_i (sum of feeder i's max_daily largest loads that day)`;
- every window of `w = max_consec + max(min_gap,1)` slots:
  `Σ_window S ≤ Σ_i (sum of feeder i's max_consec largest loads in the window)`;
- horizon: `Σ S ≤ Σ_i (sum of feeder i's max_shed_slots(H) largest loads)`.

### evaluate.py
```python
check_feasibility(inst, sol) -> tuple[bool, list[str]]
shed_hours(sol) -> np.ndarray[int64, n]        # ALL feeders
gini(values) -> float
weighted_gini(values, weights) -> float
overshoot_mw(inst, sol) -> float               # Σ_t max(0, shed_t − S_t)
unmet_mw(inst, sol) -> float                   # Σ_t max(0, S_t − shed_t)
runs(row) -> list[tuple[int, int]]             # maximal runs (start, length) of a bool row
temporal_violations(row, params, i=0) -> list[str]   # constraints 3-5 for one feeder row
objective(inst, sol, lam=1.0) -> float         # finite even if infeasible (see §1)
evaluate(inst, sol, lam=1.0) -> dict
```
- Violation strings are `"<kind>: <details>"`, `kind ∈ VIOLATION_KINDS =
  ("shape","coverage","protection","max_consec","min_gap","max_daily")`.
  One message per violating slot (coverage), critical feeder-slot (protection),
  run (max_consec), gap (min_gap), feeder-day (max_daily). If `x` has the wrong
  shape, only a single `shape` violation is returned.
- `gini`: `G = Σ_ij |v_i − v_j| / (2 n² mean)`; returns 0 for empty or all-zero.
  `weighted_gini`: `G = Σ_ij w_i w_j |v_i − v_j| / (2 W Σ_i w_i v_i)`, `W = Σ w`;
  0 for empty/zero total. Both O(n log n). Inputs must be non-negative.
- `evaluate` keys: `feasible, n_violations, objective, gini, weighted_gini,
  max_shed_hours, min_shed_hours, overshoot_mw, unmet_mw, total_shed_mwh,
  runtime_s`. `objective` is inf if infeasible. `total_shed_mwh = Σ L·x`
  (slots are 1 h). On shape mismatch the numeric metrics are NaN.
- `temporal_violations` is the single implementation of constraints 3-5; both
  `check_feasibility` and the solvers' `repair_slot` use it.

### solvers/common.py — ConstraintState
Incremental constraint tracker for slot-by-slot construction, with exactly
`check_feasibility`'s semantics (continuous timeline, calendar-day cap).
```python
st = ConstraintState(inst)
st.t                          # current slot (starts at 0)
st.can_shed(i, t) -> bool     # O(1); t must equal st.t
st.eligible_mask(t) -> bool[n]       # can_shed for all feeders (copy)
st.continuing_mask(t) -> bool[n]     # shed at t-1 and may continue at t
st.commit(i, t) / st.uncommit(i, t)  # mark/unmark i for the current slot
st.pending -> bool[n]
st.advance()                  # finalise slot t with the pending set, O(n) numpy
st.commit_slot(t, idx_or_mask)       # commit a whole slot + advance (validates)
st.rewind(t)                  # replay x[:, :t] (used by repair; O(t·n))
st.done -> bool
st.x -> bool[n, H]            # schedule so far
st.to_solution(name, runtime_s, meta) -> Solution
# per-feeder int64[n] arrays, valid at slot st.t:
st.cum_hours   # shed slots in [0, t)
st.run_len     # length of run ending at t-1 (0 if off at t-1)
st.since_end   # off slots since last run ended (huge if never shed)
st.day_hours   # shed slots so far in t's calendar day
```
can_shed(i,t) = non-critical ∧ day_hours < max_daily ∧ (run_len > 0 ? run_len <
max_consec : since_end ≥ min_gap). **Checking only the past is enough**:
constraints 2-5 only forbid shedding, so "never shed again" always completes a
violation-free prefix, and every violation is created at the slot that
`can_shed` checks. tests/test_common.py checks every query against
`check_feasibility`.

```python
fill_in_order(order, loads, need) -> idx   # shortest prefix of order covering need
repair_slot(st, t, chosen) -> (idx, n_repairs)
```
`repair_slot` is the shared dead-end handler. When the eligible feeders cannot
cover S[t], it un-sheds earlier hours of a blocked feeder j (one same-day hour,
or a trailing suffix of its last run) so that j becomes legal at t. Any earlier
slot that this would leave uncovered gets a best-fit substitute feeder k whose
own row stays legal. All checks go through `temporal_violations`, so a repair
never introduces a constraint 2-5 violation. It is a single level of repair,
not a full backtracking search.

### Solvers (all slot-by-slot, use ConstraintState, so constraints 2-5 always hold)
| name | class | rule per slot |
|------|-------|---------------|
| `greedy` | `GreedySolver(tiebreak="load_asc", continue_bonus=True, swap=True, max_swaps=5, lam=1.0)` (frozen, session 6) | rank eligible by cum hours ↑, then (if continue_bonus) continuing-run first, then load ↑ (or ↓); take a prefix until covered; trim (highest cum first); bounded best-fit swap |
| `static` | `StaticSolver()` | fixed order: load at slot 0 ↓ |
| `round_robin` | `RoundRobinSolver()` | rotating pointer over non-critical feeders, moved past the last feeder taken |
| `random` | `RandomSolver()` | seeded random permutation of eligible feeders |

If a slot cannot be covered, a solver calls `repair_slot`. If coverage still
fails, it sheds everything allowed, records the slot in
`meta["uncovered_slots"]` and continues (`evaluate` then flags infeasibility).
meta always has `uncovered_slots` and `n_repairs`; greedy also has `n_trimmed`,
`n_swaps`, `tiebreak` and `continue_bonus`. Constructive solvers ignore
`time_limit`. Greedy costs O(H·n log n) (n=1000, D=7: about 0.3 s).

### ILP — solvers/ilp.py (OR-Tools CP-SAT)
```python
ILPSolver(fairness="gini"|"range", lam=1.0, num_workers=None,   # None = all CPUs
          warm_start=True, feasibility_only=False, load_scale=1000,
          max_deterministic_time=None, keep_best=True, repair_hint=None,
          hint_conflict_limit=1000, coverage_slack_int=0)
ILPRange8w / ILPGini8w     # names "ilp_range_8w" / "ilp_gini_8w": same with num_workers=8
solve_cpsat(L, S, sheddable, params, *, fairness, lam, h_ref, load_scale,
            feasibility_only, time_limit, seed, num_workers, hint,
            max_deterministic_time, repair_hint=None, hint_conflict_limit=1000,
            coverage_slack_int=0) -> (x | None, info)   # array-level core, any H
model_objective_value(L, S, sheddable, x, h_ref, fairness, lam) -> float
default_h_ref(L, S, sheddable) -> float
```
Variables exist only for non-critical feeders N (m = |N|); critical rows stay 0.

    x[i,t] ∈ {0,1}                                          i ∈ N, t < H
    coverage    Σ_i Lint[i,t]·x[i,t] ≥ Sint[t]                         ∀t
    max_consec  Σ_{s=t}^{t+c} x[i,s] ≤ c          (c = max_consec)  ∀i, windows
    min_gap     x[i,t] − x[i,t+1] + x[i,t+k] ≤ 1   k = 2..g (g = min_gap), ∀i,t
    daily cap   Σ_{t∈day d} x[i,t] ≤ max_daily                       ∀i,d
    h_i = Σ_t x[i,t]
    gini:  d_ij ≥ h_i − h_j,  d_ij ≥ h_j − h_i                       i < j
           min Σ_{i<j} d_ij / (m·H_ref)  + lam·(Σ L·x − Σ S)/Σ S
    range: hmax ≥ h_i ≥ hmin
           min (hmax − hmin)·m / (2·H_ref) + lam·(Σ L·x − Σ S)/Σ S

- **min_gap linearisation is exact.** The pattern x[t]=1, x[t+1]=0,
  x[t+k]=1 (2 ≤ k ≤ g) occurs iff some run is followed by another run after
  fewer than g zeros. This matches `temporal_violations`, and the brute-force
  tests check it, including a min_gap=3 case. For g ≤ 1 there are no
  constraints. Windows and gaps run across midnight; days are calendar days.
- **H_ref approximation (gini mode).** The true Gini denominator m·Σh_i is
  variable. The model fixes it to m·H_ref, where H_ref = total shed hours of
  the greedy warm start if that is feasible, else Σ S / (mean non-critical
  L), at least 1. "OPTIMAL" therefore means optimal for the *linearised*
  objective. Always judge schedules by `evaluate()`, which recomputes the true
  objective. On the brute-forced tiny cases the true-objective gap was 0 in
  10/10.
- **range mode** is a scalable surrogate: Gini = E|X−Y|/(2μ) ≤ (hmax−hmin)/(2μ)
  with μ ≈ H_ref/m. It needs O(m) variables instead of m(m−1)/2 pair variables.
- **Integer scaling.** Lint = ⌊L·load_scale⌋ and Sint = ⌈S·load_scale⌉. This
  is conservative: integer-feasible implies real-feasible. It can only reject
  schedules whose real slack is below about m/load_scale MW. Objective
  coefficients are round(coef·OBJ_SCALE) with OBJ_SCALE = 10⁹
  (`meta["obj_scale"]`). The overshoot term uses the real L, and Σ L·x − Σ S
  equals the overshoot exactly because coverage holds.
- `warm_start`: greedy is run first, its schedule (plus h and d) is given to
  CP-SAT as a hint, and its total hours set H_ref if it is feasible.
  `time_limit` covers greedy, model build and solve. `seed` → CP-SAT
  `random_seed`. For reproducible runs use num_workers=1 with
  `max_deterministic_time` (wall-clock limits are timing-dependent).
- `feasibility_only=True`: no objective and no d/hmax/hmin. It finds any
  feasible schedule or proves infeasibility (an oracle for filtering instances).
- No solution (INFEASIBLE / UNKNOWN): returns the greedy warm start if it was
  run, else all zeros, with `meta["fallback"]=True`. It never raises because
  of the instance.
- **keep_best (session 6, default True).** When CP-SAT returns a schedule,
  it and the greedy warm start (if feasible) are scored with the TRUE
  objective (`evaluate`, the solver's lam), and the better one is returned.
  A tie goes to the warm start. meta: `source` ("cpsat" | "warm_start" |
  "zeros"), `cpsat_improved_on_warm_start` (strictly better), plus
  `cpsat_true_objective` and `warm_true_objective` (inf when absent or
  infeasible). `model_objective*`/`best_bound`/`gap` always describe CP-SAT's
  own solution, so the brute-force validation is unaffected.
- **Hint (session 6).** The greedy hint is always passed. With a single
  worker, CP-SAT gets `repair_hint=True, hint_conflict_limit=1000` (ortools
  9.15 parameter names). `repair_hint=None` (the default) means: on only
  when num_workers == 1. With several workers, ortools 9.15 intermittently
  aborts the whole process when repair_hint is on (native `Check failed:
  heuristics.fixed_search != nullptr`; it reproduced on the 11th 8-worker
  solve in one process, and was not seen in 30 1-worker solves). Without
  hint repair, multi-worker CP-SAT still finds its first solution in about
  0.5 s at n=50. meta `hint_int_feasible` / `hint_int_deficit`: greedy trims slack
  to under 1e-3 MW, so its schedule can miss the integer coverage rows by a
  few load_scale units even though it is feasible in real numbers. The model
  is NOT loosened for this. `coverage_slack_int` (default 0) subtracts units
  from Sint. It is a TESTING AID ONLY, because it can accept schedules that
  are infeasible in real numbers.
- **Trace (session 6).** A solution callback records `trace_model`
  [(elapsed_s, model_objective)], `n_solutions` and
  `time_to_first_solution_s`. In `ILPSolver`, elapsed time is measured from
  the start of solve(), greedy included; in `solve_cpsat`, from the start
  of the call.
- meta: `status` (OPTIMAL/FEASIBLE/INFEASIBLE/UNKNOWN/MODEL_INVALID),
  `model_objective` (CP-SAT objective / OBJ_SCALE), `model_objective_exact`
  (same objective recomputed in float), `best_bound`, `gap` ((obj−bound)/obj,
  0 if OPTIMAL), `n_vars`, `n_constraints`, `n_pair_vars`, `H_ref`, `fairness`,
  `lam`, `load_scale`, `obj_scale`, `workers`, `solve_time_s`,
  `build_time_s`, `feasibility_only`, `warm_start_feasible`, `fallback`, `verified_feasible`
  (= `check_feasibility` on the returned schedule).
- Known infeasible instances (CP-SAT proof, default generator params):
  **n=10, D=1: seed 3 only, among seeds 0–29.** With the session-3 greedy
  defaults, greedy fails on n=10 seeds {3, 15}; the ILP solves 15. With the
  frozen session-6 defaults, greedy fails on {3, 34} among seeds 0-39.
- Observed performance: see "ILP results" in §4.

### FlipChecker — solvers/common.py (single-cell validity in O(c + g))
```python
chk = FlipChecker(x, params, sheddable=None)   # x bool [n, H]; any H
chk.can_flip(i, t) -> bool     # would toggling x[i,t] keep row i valid?
chk.can_set(i, t, value) -> bool
chk.apply(i, t) / chk.undo(i, t)               # toggle + day counter (self-inverse)
chk.rows   # list of bytearray rows;  chk.day[i][d] = shed hours of i on day d
chk.to_array() -> bool [n, H]
```
Precondition: all rows are valid. Under it, `can_flip` equals "temporal_violations
(row after flip) is empty, and protection holds". It only looks at:
- 0→1 at t: day(t) count < max_daily; the merged run [a, b] around t has
  length ≤ max_consec; if g ≥ 2, no 1s in [a−g, a−2] or [b+2, b+g].
- 1→0 at t: invalid only if g ≥ 2 and x[t−1] = x[t+1] = 1 (a split leaves a gap of 1).
Two flips in sequence (off at t, then on at t') are exact as long as each
intermediate state is valid. Off-first loses nothing: an invalid
intermediate state is a split, and only t' = t could undo it. Property tests
(tests/test_local_search.py) cover 6 Params sets × D = 1..3, random walks
biased towards midnight, and two-flip shift sequences.

### Local search — solvers/local_search.py
**Row-local / column-local insight.** Constraints 3-5 involve one feeder (a
row) and coverage involves one slot (a column). A move flips ≤ 2 cells, so it
re-checks only those rows (`FlipChecker`) and slots, and every objective term
updates in O(1):
- per-slot covered MW `cov[t]`; running totals `over` and `unmet`, where
  unmet_t = S_t − cov_t if that is > COVER_TOL, else 0 (so "no unmet slot" is
  exactly the `check_feasibility` coverage test);
- hours h_k, Σh, the pairwise sum P = Σ_{i<j}|h_i − h_j|, and
  cnt_le[v] = #{k : h_k ≤ v}. When h_k goes v→v+1:
  ΔP = (cnt_le[v] − 1) − (m − cnt_le[v]), then cnt_le[v] −= 1. When it goes
  v→v−1: ΔP = (m − cnt_le[v−1] − 1) − cnt_le[v−1], then cnt_le[v−1] += 1.
  This is O(1), with no sort and no O(m) pass.

Search objective (minimise); it equals `evaluate`'s objective on feasible states:

    f = P/(m·Σh) + lam·over/ΣS + unmet_penalty·unmet/ΣS        (true Gini)

```python
LocalSearchSolver(lam=1.0, init="greedy", mode="sa"|"hill", T0=None,
                  cooling="auto"|float, cool_every=100, T_end_ratio=1e-4,
                  accept0=0.1, max_iters=None, restarts=1, unmet_penalty=50.0,
                  move_weights=None, trace_every_s=0.25, shift_window=3,
                  p_add_anywhere=0.1, p_unmet_slot=0.5)
.solve(inst, time_limit=None, seed=0)
```
- Budget: `time_limit` and/or `max_iters`, whichever ends first. With
  time_limit=None: 10 s if max_iters is None, otherwise no time limit. With
  only max_iters the run is fully deterministic (python `random.Random`
  seeded from `seed` and the restart index). Restarts split the budget
  evenly and all start from the init solution.
- `init` is any registered solver name except local_search. Rows of the init
  schedule that violate constraints 3-5 are reset to all-off (never happens
  with the constructive solvers; recorded in `meta["init_rows_reset"]`).
- Each iteration picks a slot t (an unmet slot with probability
  `p_unmet_slot` when any exist), then a move by weight (default
  remove .25 / swap .35 / shift .25 / add .15):
  - **remove**: turn off a shed feeder at t (higher hours of 2 samples), only
    if t stays covered.
  - **swap**: at t, replace shed i (higher hours of 2 samples) by unshed
    eligible j (lowest hours among 6 samples).
  - **shift**: move one shed hour of feeder i from t to t' (|t'−t| ≤ 3, or
    anywhere in t's day): off then on, with rollback.
  - **add**: turn on an eligible feeder (lowest hours) at an unmet slot. If
    no slot is unmet, it adds at t with probability `p_add_anywhere`. At an
    unmet slot, half the time (always if no feeder is eligible) it does a
    **pull** instead: move one shed hour of some feeder from elsewhere in the
    day into the unmet slot.
  - A proposal with no valid candidate counts as `proposed` and `invalid`.
    Moves never create temporal violations.
- Acceptance: SA uses Metropolis (accept if Δ ≤ 0, else with probability
  e^{−Δ/T}); hill accepts Δ ≤ 0. **T0=None calibration:** sample 300 moves
  at the init state, keep the worsening ones that do *not* increase unmet,
  and solve mean(e^{−Δ/T0}) = accept0 by bisection. **cooling="auto"**:
  T = T0·T_end_ratio^progress, where progress ∈ [0, 1] is the fraction of
  the restart's iteration or time budget used, updated every 256
  iterations. A float gives a fixed T *= cooling every cool_every
  iterations.
- It returns the best state seen, ordered by (infeasible?, f): any feasible
  state beats any infeasible one. The best state is copied lazily, only when
  the search is about to leave it (undo, copy, redo), so new bests cost
  nothing. Coverage totals are recomputed exactly every 65,536 iterations to
  stop float drift.
- meta: `init`, `init_objective` (evaluate), `mode`, `best_objective`
  (evaluate of the returned schedule, the source of truth),
  `search_best_objective` (internal f), `final_objective` (f of the last
  state), `iters`, `iters_per_s`, `moves` {remove/swap/shift/add:
  {proposed, invalid, accepted, improved}}, `T0`, `final_T`, `restarts`,
  `trace` [(elapsed_s, best feasible objective or inf)] (monotone),
  `init_rows_reset`, `verified_feasible`.
- Speed: pure Python with bytearray rows and python lists, about 60-130k
  iterations/s (n=50 to n=200, D=7, on an idle machine).

### Multi-start — solvers/multistart.py (session 6)
```python
MultiStartSolver(base="local_search", k=8, base_opts=None, lam=1.0)
LSSAx8(**opts)    # name "ls_sa_x8":   8 x local_search(mode="sa", **opts)
LSHillx8(**opts)  # name "ls_hill_x8": 8 x local_search(mode="hill", **opts)
```
It runs k copies with seeds seed + r·100003 in k `spawn` processes (a
ProcessPoolExecutor used as a context manager, so no processes are left
behind), all with one wall-clock deadline fixed when solve() starts. Process
start-up (about 1-2 s on Windows) is therefore charged to the budget. The
schedule with the best true objective is returned (feasible before
infeasible). meta: `k, base, base_opts, seeds, objectives, feasible,
best_index, best_objective, objective_spread, child_meta, iters, startup_s,
startup_max_s`. Used for the equal-compute (8 cores × same wall time)
comparison against ilp_*_8w.

### Registry — solvers/__init__.py
```python
SOLVERS: dict[str, type[Solver]]     # {"greedy", "static", "round_robin", "random", "ilp",
                                     #  "local_search", "ilp_range_8w", "ilp_gini_8w",
                                     #  "multistart", "ls_sa_x8", "ls_hill_x8"}
register(cls) -> cls                 # SOLVERS[cls.name] = cls; also usable as @register
get_solver(name, **kwargs) -> Solver # instantiate by name
```

### CLI — loadshed/run.py
```
python -m loadshed.run --n 50 --D 1 --seed 0 --solvers all|greedy,static \
    [--lam 1.0] [--time-limit SEC] [--csv results.csv] \
    [--solver-opts "fairness=range,lam=1,ilp.num_workers=8"]
```
- `--solver-opts`: comma list of `key=value` (values parsed as bool/None/int/float/str).
  A plain key goes to every selected solver whose `__init__` accepts it (an
  error if none does). `solver.key=value` targets one solver (an error if it
  does not accept the key).
- `--lam` is used by `evaluate` and passed to every solver with a `lam`
  parameter (greedy, ilp) unless `--solver-opts` overrides it.
- With no `--time-limit`, ilp uses `DEFAULT_TIME_LIMITS["ilp"]` = 60 s (it
  prints a note). Note that `--solvers all` includes ilp.
- `status` and `gap` columns appear when any solver sets `meta["status"]`.
Prints an instance header (params, Σ S, sanity result) and an aligned table:
`solver, feasible, gini, weighted_gini, max_shed_h, overshoot_mw, objective, runtime_s`.
`--csv` appends one row per solver (`n, D, seed, solver, lam` plus all
`evaluate` keys, then `status`, `gap`) and writes the header when the file
is new. CSV files from session 2 lack the last two columns, so start a new file.
Programmatic use: `run(n, D, seed, solvers, lam, time_limit, solver_opts) ->
list[dict]`, `parse_solver_opts(spec)`, `build_solver(name, opts, lam)`.

## 4. Design decisions

- **Fairness over non-critical feeders only.** `gini`, `weighted_gini`,
  `max_shed_hours`, `min_shed_hours` in `evaluate` use only feeders with
  `cls != "critical"`. Critical feeders are 0 by constraint; including them
  would inflate inequality for every schedule and reward nothing.
- `weighted_gini` weights each feeder by its `consumers` (a feeder serving more
  people counts more), reported alongside the plain Gini.
- Fairness is measured on **hours**, not MWh: the human impact of an outage is
  its duration.
- `Params` is a frozen dataclass so instances can't be mutated accidentally.
- `unmet_mw` was added to `evaluate` so infeasible (e.g. time-limited) solutions
  can be compared by how badly they miss coverage.
- Load profiles are tiled identically across days (per spec); only `S` varies
  day to day.
- `sanity_check` is only a necessary condition. Example: `generate_instance(10,
  seed=3)` passes it, but CP-SAT proves it infeasible (the only one among n=10
  seeds 0-29). Small instances (n≈10, 9
  sheddable feeders) are tight, and the myopic constructive solvers sometimes
  dead-end on them even when a feasible schedule exists (the n=10 test grid
  uses seeds 0-2, where all solvers succeed). For n ≥ 50 no failures have been
  seen.
- Known greedy behaviour: `continue_bonus=True` (the default until session 3, now False) gave a worse
  objective than `False` in benchmarks (≈0.022 vs 0.014 at n=200, D=7), and
  the swap step practically never fires. See the GreedySolver docstring.
- **ILP results (session 3, 22-core machine; `scripts/ilp_report.py`).**
  - The ILP never proved optimality for n ≥ 10 within 30-60 s. The reported
    `gap` is about 0.85-0.99 because the LP bound of the |h_i − h_j| model is
    weak (the bound stays near 0), so gap is not a useful quality measure here.
  - The true objective still beat greedy in every gini-mode run for n ≤ 200,
    often by 2-10×, mostly through much lower overshoot. At n=400 the gini model
    (67.5k pair variables, 152k constraints) barely improves on its warm start
    (0.0769 vs greedy 0.0774). The range model does much better there
    (≈0.016-0.018) and is the mode to use for n ≥ 400.
  - The range surrogate can be slightly worse than greedy at small n (n=50,
    seed 0: 0.0545 vs 0.0522), because it ignores everything except the
    extremes.
  - Wall time can exceed `time_limit` by about 3-4 s on large models
    (CP-SAT worker shutdown); model build time is counted
    (`meta["build_time_s"]`). Multi-worker runs are not reproducible: the
    same config gave 0.0155 and 0.0181.
- **Local search results (session 4, `scripts/ls_report.py`; 10 s runs, ILP 10 s gini).**
  Mean objective, D=1, seeds 0-2:

  | n | greedy | ilp | ls_sa | ls_hill |
  |---|---|---|---|---|
  | 10 | 0.382 | **0.142** | 0.198 | 0.269 |
  | 20 | 0.168 | **0.041** | 0.064 | 0.101 |
  | 50 | 0.071 | 0.028 | **0.018** | 0.032 |

  Larger runs (30 s): n=200 D=1 SA **0.0040** (greedy 0.0564, ilp range 0.0045);
  n=200 D=7 SA **0.0036** (greedy 0.0107, ilp range 0.0189, which is worse than
  greedy); n=1000 D=1 SA **0.0099** (greedy 0.0643). So the ILP wins at small
  n and local search wins from n ≈ 50 upwards.
  - SA vs hill (n=50, seeds 0-4, 10 s): SA 0.032 ± 0.025, hill 0.038 ± 0.010.
    SA is better on average but has much higher variance (one run ended at
    0.075).
  - With budget-aware cooling, SA is not a good anytime algorithm: at n=200
    the best stayed close to greedy for the first ~5-10 s (hot phase), then
    dropped (0.0545 at 5 s, 0.0072 at 10 s, 0.0040 at 30 s). For short or
    interruptible runs, use mode="hill" or a shorter budget.
  - Repair: from greedy's dead end on n=10 seed 15 (slot 23 needs 5 MW, every
    big feeder is capped), local search does not reach feasibility, even with
    1M iterations or a lower unmet_penalty. From the (also infeasible)
    random / round_robin inits it does. The ILP solves it.
  - Speed: about 55-90k iterations/s on an idle machine (n=50 to 1000), and
    about 20k/s when 4 runs share the CPU with CP-SAT.
  - Tuning caveat (session 4; superseded by FROZEN DEFAULTS, §7): accept0=0.2, cooling="auto" and the coverage-preserving T0
    sample were chosen on n=50 seeds 0-2 and n=200 D=7 seed 1. These overlap
    with the test and report instances.

## 5. How to add a solver

1. Create `loadshed/solvers/<name>.py`:
   ```python
   import time
   import numpy as np
   from ..model import Instance, Solution
   from .base import Solver

   class MySolver(Solver):
       name = "my_solver"

       def solve(self, inst: Instance, time_limit: float | None = None,
                 seed: int = 0) -> Solution:
           t0 = time.perf_counter()
           rng = np.random.default_rng(seed)       # all randomness from seed
           x = np.zeros((inst.n, inst.H), dtype=bool)
           ...                                     # never shed inst.critical_mask feeders
           return Solution(x, solver_name=self.name,
                           runtime_s=time.perf_counter() - t0,
                           meta={"status": "ok"})
   ```
2. In `loadshed/solvers/__init__.py`: import it and add `register(MySolver)`.
   It is then available as `get_solver("<name>")` and in the CLI.
3. Rules: do not mutate `inst`; respect `time_limit` (seconds, `None` = unlimited);
   be deterministic for a given `seed`; return a Solution even if infeasible
   (record the reason in `meta`); never re-implement feasibility logic for
   reporting — use `check_feasibility` / `evaluate`.
4. A constructive solver should use `ConstraintState` (and `repair_slot` for
   dead ends). An improvement solver (e.g. local search) can start from
   `get_solver("greedy").solve(inst)`.
5. Add the name to `NAMES` in tests/test_solvers.py; the feasibility grid and
   the determinism test then cover it.

## 6. Experiment harness (session 5)

```
python -m experiments.run_experiments e1|e2|e3|e4|e5|e6|all [--quick] [--jobs N]
                                      [--dry-run] [--big-seeds K] [--out DIR]
python -m experiments.aggregate [results_dir]          # -> summary.md, tables/*.csv
python -m experiments.plot [results_dir] [figures_dir] # -> F1..F7 PNGs
```
**Principles**
- Fresh seeds only: 100..109 for n ≤ 200 and 100..104 for n > 200
  (`--big-seeds` can reduce the latter). Seeds 0-4 were used for tuning and
  never appear in results.
- Fair compute: every solver is single-threaded (ILP `num_workers=1`;
  OMP/MKL/OPENBLAS/NUMEXPR threads = 1, set before numpy is imported and
  inherited by the workers).
- Jobs run in parallel processes (`--jobs`, default cores // 2). One job is
  one (instance, solver, budget) run. Parallel load makes timings slightly
  pessimistic, equally for all solvers.
- Phases: E3 and E2b run first with 1 process (timing / memory). Then
  E1, E2a, E4, E5 and E6a-c run in parallel. E6d (8-worker ILP) runs last
  with max(1, jobs // 8) processes.
- Budgets (ILP, SA and hill all get the same wall-clock budget): 10 s for
  n ≤ 100, 20 s for n = 200, 30 s for n ≥ 500. Constructive solvers have no
  budget. `--quick`: seeds {100, 101}, 2 s budgets, smaller n lists, output
  to results_quick/.
- Resumable: the key (experiment, n, D, seed, solver, options, lam,
  budget_s) is skipped if already present in any CSV of the output dir. A job
  that raises is written with status="error". If a worker process dies
  (BrokenProcessPool), the pool is rebuilt and the unfinished jobs are
  retried once.

**Row schema** (one CSV per experiment, results/e1.csv … e6d.csv):
`experiment, n, D, seed, solver, options, lam, budget_s, feasible, gini,
weighted_gini, max_shed_h, min_shed_h, overshoot_mw, unmet_mw, objective (inf
if infeasible), runtime_s (wall time of solve), status, gap, fallback, n_vars,
iters, error, extra`.
- `solver` is one of static, round_robin, random, greedy, ls_sa, ls_hill,
  ilp_gini, ilp_range. Variants are in `options` (e.g.
  `continue_bonus=True,tiebreak=load_asc`, `accept0=0.05`, `num_workers=8`).
- `status` is the ILP status, or "ok", or "error".
- `extra` is JSON: n_pair_vars, n_constraints, proved_optimal, H,
  build_time_s, iters_per_s, solution_file. E4 and E5 schedules are saved as
  results/solutions/*.npz (`x` = np.packbits(x, axis=1), `shape`).

**Experiments**
- **E1**: quality vs n ∈ {10, 20, 50, 100, 200, 500, 1000}, D=1, all 8
  solvers (ilp_gini only for n ≤ 200).
- **E2a**: ILP gini model on H=8 slices (L[:, :8], S[:8], default Params;
  the daily cap applies to the partial day) via `solve_cpsat`, n ∈ {4, ..., 20},
  60 s limit, 1 worker. Records proof status and time.
- **E2b**: model size at H=24 for n up to 1000 (build plus a 1 s solve).
- **E3**: heuristic runtimes (jobs=1), greedy vs D, and local search
  iters/s (5 s runs).
- **E4**: n=100, D=7, 20 s budgets. Cumulative Gini through each day is
  computed from the saved schedules.
- **E5**: per-class burden at n=50 and n=200. Asserts that critical feeders
  are 0 in every schedule.
- **E6a**: λ sweep {0.1, 0.3, 1, 3, 10}. **E6b**: greedy variants.
  **E6c**: SA accept0 and SA vs hill. **E6d**: ilp_range with 8 workers
  (a different compute budget, compared to the 1-worker E1 rows).

**Aggregation rules** (experiments/aggregate.py)
- An instance (experiment, n, D, seed) where no solver was feasible is listed
  under "Unsolved instances" and dropped from all quality aggregates.
- Means and stds are over feasible runs. `feasible_rate` is over all runs on
  solved instances.
- Paired comparisons use `ilp_best`, the per-instance minimum of ilp_gini and
  ilp_range (generous to the ILP). `first_wins` counts infeasible as +inf.
  The Wilcoxon signed-rank test (two-sided) is run on pairs where both are
  feasible, and skipped below 5 pairs.
- "Best by n" ranks only solvers that were feasible on every solved instance.

**Findings and caveats from the full run (not fixed; solver behaviour is unchanged)**
- **Single-worker CP-SAT barely helps beyond n ≈ 20.** With `num_workers=1`,
  CP-SAT does not follow the greedy hint to a solution. It needs about 4–16 s
  on an idle machine to find its own first solution at n = 100–200. Under
  11-process load the 10/20/30 s budgets usually run out first: status
  UNKNOWN, `fallback=True`, and greedy's schedule is returned. ilp_range was a
  fallback in 10/10 E1 runs at n = 100 and n = 200, and in 5/5 at n = 500 and
  1000. At n = 50, ilp_gini often returns the hint unimproved (all 25 E6a runs
  equal greedy). A first CP-SAT solution can also be worse than greedy, and
  `ILPSolver` does not keep the better of the two. The aggregate table
  `ilp_fallback_vs_greedy` counts this. With 8 workers (E6d) the ILP does
  improve on greedy. Possible fixes (not applied): return min(warm start,
  CP-SAT), or tune hint parameters such as `repair_hint`.
- The greedy hint can be integer-infeasible under `load_scale` = 1000:
  greedy trims coverage slack to under 1e-3 MW, and floor/ceil scaling then
  rejects it (n=100 seed 100: 2 of 24 slots).
- The first E2b run was polluted by the machine sleeping (build_time 34263 s).
  E2b was re-run alone; model sizes are deterministic and were unchanged. F3 heuristic runtime
and ILP model size, F4 ILP proof time, F5 cumulative Gini by day, F6 burden
by class, F7 paired differences. Colours and markers per solver are fixed in
`experiments/plot.py::STYLE`.


## 6b. Session-6 harness (v2: fixes, tuning, equal compute)

```
python -m experiments.run_v2 tune-greedy | tune-ls       # -> results/tuning.csv (seeds 0-9)
python -m experiments.tuning [results]                   # -> results/tuning_summary.md
python -m experiments.run_v2 e1|e1mc|e4|e5|e6a|all [--quick] [--jobs 11] [--mc-jobs 2] [--dry-run]
python -m experiments.aggregate results_v2               # v2 mode for any dir named *v2*
python -m experiments.plot results_v2                    # -> figures_v2/
```
- It reuses run_experiments' job, CSV, resume and pool machinery, and writes
  to results_v2/ (results_v2_quick/ for --quick). results/ from session 5
  (seeds 100+, pre-fix ILP) is kept unchanged as history.
- Phases: "1 core" (all single-threaded jobs, --jobs processes), then
  "8 cores" (ilp_*_8w and ls_*_x8, threads=8, --mc-jobs=2 processes, so at
  most 16 threads busy).
- Experiments (test seeds 200..209 for n ≤ 200, 200..204 for n > 200):
  - E1: 1 core, 8 solvers, n 10..1000, budgets 10/10/10/10/20/30/30 s.
  - E1mc: n {20, 50, 100, 200, 500}, 5 seeds, ilp_range_8w, ilp_gini_8w
    (n ≤ 200), ls_sa_x8 and ls_hill_x8, same wall budgets.
  - E4: n=100, D=7, static, round_robin, greedy, frozen LS and
    ilp_range_8w, 20 s; adds per-day ("interim") Gini.
  - E5: n {50, 200}, E1's solvers with the ILP as 8w; asserts critical = 0.
  - E6a: λ sweep with greedy, frozen LS and ilp_range_8w.
  - E2, E3, E6b-d were not re-run; F3/F4 are copied from figures/.
- Extra meta in `extra`: ILP source, cpsat_improved_on_warm_start,
  cpsat/warm true objectives, time_to_first_solution_s, n_solutions,
  hint_int_feasible, workers; x8 per-run objectives, best_index,
  objective_spread, startup_s.
- Paired comparisons only between equal compute: 1 core (LS, ILP, greedy) or
  8 cores (LS x8 vs ILP 8w). Best 1-core LS vs 8-core ILP is not computed.

## 7. FROZEN DEFAULTS (session 6, 2026-12-08)

The solver defaults below were chosen on dedicated tuning instances and are
**frozen**. From now on no solver parameter may be changed because of
test-seed results.

- **Seed policy.** Seeds 0-9 are tuning-only (n = 50 and n = 200, D=1). Test
  seeds are 200..209 (n ≤ 200) and 200..204 (n > 200). Seeds 100-109 (session
  5) have been inspected and are retired.
- **Tuning protocol.** `python -m experiments.run_v2 tune-greedy`, then
  `tune-ls`, writes results/tuning.csv; `python -m experiments.tuning` writes
  results/tuning_summary.md. Each job is single-threaded, 11 run in
  parallel, lam=1, budgets 10 s (n=50) and 20 s (n=200). Greedy was frozen
  first because it is local search's initial solution and the ILP's warm
  start; local search was tuned afterwards with the frozen greedy as init.
- **Selection rule.** Lowest mean true objective over the 20 instances.
  Ties "within noise" (two-sided paired Wilcoxon over the 20 instances,
  p ≥ 0.05) go to the simpler or more robust option. The first draft of the
  tie test (|mean diff| < 1 std of the paired differences) ignored sample
  size and was replaced before any test seed was run.

| solver | frozen default | evidence (mean objective over 20 tuning instances) |
|---|---|---|
| GreedySolver | `continue_bonus=True, tiebreak="load_asc"` | 0.0451 ± 0.0363 vs 0.0603 (False, asc), 0.0622 (False, desc; old default), 0.0656 (True, desc); best at n=50 and at n=200 |
| LocalSearchSolver | `mode="sa", accept0=0.1, cooling="auto"` (other parameters unchanged) | sa 0.1/auto 0.0131 ± 0.0109; 0.05/auto 0.0155; 0.2/auto 0.0186 (old default); 0.02/auto 0.0202; hill 0.0297 ± 0.0229 (worse on 18/20, p=2e-4). Fixed cooling 0.9995/100 it at 0.1: 0.0113, a tie with auto (11/20, p=0.17), so the budget-aware auto was kept |
| ILPSolver | `keep_best=True, repair_hint=None (= on for 1 worker only), hint_conflict_limit=1000` (fixes, not tuned) | see §3 ILP |

The harness name of the frozen LS mode is `experiments.run_v2.ls_frozen()`
(= "ls_sa"). E4 and E6a use it.


### Session-6 results (results_v2/, test seeds 200+; full tables in results_v2/summary.md)
- **1 core:** frozen ls_sa has the lowest mean objective at every n from 10
  to 1000. Against the per-instance best 1-core ILP, ls_sa wins 70-100% of
  instances for n ≥ 20 (Wilcoxon p ≤ 0.03 for n = 20 to 200). n=10 is a tie
  (p=0.57). With keep_best and hint repair, the 1-core ILP improves on greedy
  only for n ≤ 100 (CP-SAT's schedule used in 0-80% of runs). At n ≥ 200 it
  returns greedy in every run, and ilp_gini at n=200 / ilp_range at n=1000
  find no solution.
- **8 cores (equal compute):** ILP 8w is competitive up to n=100. ls_sa_x8
  vs best ILP 8w: n=20 ILP better on 4/5 instances (mean +0.007, p=0.63);
  n=50 and 100 no significant difference (2/5 wins, p=0.81). From n=200 LS
  wins: 4/5 at n=200, 5/5 at n=500 (p=0.06, the minimum possible with 5
  pairs). ls_hill is clearly worse than SA in both settings.
- **Anomalies:**
  - 7 one-core ILP runs ended about 0.5 s after their first solution, well
    before the budget (E1 n=500 ilp_range 5/5 at about 20 of 30 s; n=100
    ilp_gini 2/10). Not reproduced on an idle machine, cause unknown.
  - At n=500, ls_sa_x8 copies ran about 33% fewer iterations each than a
    lone 1-core run (16 busy processes on a hybrid CPU plus about 1.5 s of
    spawn), so x8 was not better than 1 core there.
  - With 1 worker and repair_hint=False, CP-SAT found nothing at n=500 in
    30 s (tuning seed 0); with repair_hint it did.
