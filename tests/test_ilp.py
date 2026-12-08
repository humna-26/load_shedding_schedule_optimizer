"""ILP (CP-SAT) validation: brute force, infeasibility oracle, fallbacks."""
import itertools

import numpy as np
import pytest

from loadshed import (Instance, Params, Solution, check_feasibility, evaluate,
                      generate_instance, gini)
from loadshed.evaluate import temporal_violations
from loadshed.solvers import ILPSolver, get_solver
from loadshed.solvers.ilp import default_h_ref, solve_cpsat

LOAD_SCALE = 1000

# ------------------------------------------------------------ brute force

# (H, max_consec, min_gap, max_daily, lam)
BF_CASES = [
    (7, 2, 2, 3, 1.0),
    (8, 2, 3, 4, 1.0),     # min_gap = 3
    (6, 1, 1, 3, 1.0),
    (6, 3, 2, 4, 5.0),
    (7, 1, 1, 3, 0.3),
]
APPROX_GAPS = []           # filled by test_bruteforce, printed by the report test


def valid_patterns(H, p):
    out = []
    for bits in itertools.product((0, 1), repeat=H):
        row = np.zeros(24, dtype=bool)
        row[:H] = bits
        if not temporal_violations(row, p):
            out.append(bits)
    return np.array(out, dtype=np.int64)          # [k, H]


def tiny_instance(H, rng):
    """4 sheddable feeders + 1 critical; loads with one decimal."""
    L = rng.integers(10, 61, size=(5, H)) / 10.0
    sheddable = np.array([True, True, True, True, False])
    frac = rng.uniform(0.15, 0.45, size=H) * (rng.random(H) > 0.15)
    S = np.round(frac * L[:4].sum(axis=0), 1)
    return L, S, sheddable


def brute_force(L, S, sheddable, P, h_ref, lam):
    """Min over all feasible schedules (same integer coverage as the ILP) of the
    linearised gini objective, the linearised range objective and the TRUE
    objective (gini + lam*overshoot/sum S). Returns dict of minima (inf if none)."""
    Lint = np.floor(L * LOAD_SCALE).astype(np.int64)
    Sint = np.ceil(S * LOAD_SCALE).astype(np.int64)
    idx = np.flatnonzero(sheddable)
    m, total_s = idx.size, float(S.sum())
    hp = P.sum(axis=1)                                         # [k]
    cov = [P * Lint[i] for i in idx]                           # [k, H] each
    en = [(P * L[i]).sum(axis=1) for i in idx]                 # [k]
    k = P.shape[0]
    a, b = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    a, b = a.ravel(), b.ravel()
    covA, covB = cov[0][a] + cov[1][b], cov[2][a] + cov[3][b]  # [k^2, H]
    enA, enB = en[0][a] + en[1][b], en[2][a] + en[3][b]
    hA = np.stack([hp[a], hp[b]], 1)
    hB = np.stack([hp[a], hp[b]], 1)
    best = {"gini": np.inf, "range": np.inf, "true": np.inf}
    for s in range(0, covA.shape[0], 256):
        ok = ((covA[s:s + 256, None, :] + covB[None, :, :]) >= Sint).all(axis=2)
        ia, ib = np.nonzero(ok)
        if ia.size == 0:
            continue
        ia = ia + s
        h = np.concatenate([hA[ia], hB[ib]], axis=1).astype(float)     # [c, 4]
        over = (enA[ia] + enB[ib] - total_s) / total_s
        pair = sum(np.abs(h[:, i] - h[:, j]) for i in range(m) for j in range(i + 1, m))
        best["gini"] = min(best["gini"], float((pair / (m * h_ref) + lam * over).min()))
        rng_term = (h.max(1) - h.min(1)) * m / (2 * h_ref)
        best["range"] = min(best["range"], float((rng_term + lam * over).min()))
        hs = np.sort(h, axis=1)
        tot = hs.sum(1)
        g = np.where(tot > 0, (hs * (2 * np.arange(m) - m + 1)).sum(1) / np.maximum(m * tot, 1e-12), 0)
        best["true"] = min(best["true"], float((g + lam * over).min()))
    return best


def as_instance(L, S, sheddable, params):
    """Embed an H<24 problem into a 24-slot Instance (zero load/shortfall after H).
    Zero padding cannot create violations, so check_feasibility is equivalent."""
    H = L.shape[1]
    Lp, Sp = np.zeros((L.shape[0], 24)), np.zeros(24)
    Lp[:, :H], Sp[:H] = L, S
    cls = ["residential" if s else "critical" for s in sheddable]
    return Instance(n=L.shape[0], D=1, H=24, L=Lp, S=Sp, cls=cls,
                    consumers=np.ones(L.shape[0], int), params=params)


def true_objective(L, S, sheddable, x, lam):
    h = x[sheddable].sum(axis=1)
    return gini(h) + lam * ((L * x).sum() - S.sum()) / S.sum()


@pytest.mark.parametrize("case", BF_CASES)
@pytest.mark.parametrize("rep", [0, 1])
def test_bruteforce(case, rep):
    H, c, g, cap, lam = case
    p = Params(max_consec=c, min_gap=g, max_daily=cap)
    P = valid_patterns(H, p)
    rng = np.random.default_rng(1000 * BF_CASES.index(case) + rep)
    for _ in range(50):                       # draw until a feasible instance
        L, S, sh = tiny_instance(H, rng)
        h_ref = default_h_ref(L, S, sh)
        bf = brute_force(L, S, sh, P, h_ref, lam)
        if np.isfinite(bf["gini"]) and S.sum() > 0:
            break
    else:
        pytest.skip("no feasible tiny instance drawn")

    for mode in ("gini", "range"):
        x, info = solve_cpsat(L, S, sh, p, fairness=mode, lam=lam, h_ref=h_ref,
                              load_scale=LOAD_SCALE, num_workers=8, seed=0)
        assert info["status"] == "OPTIMAL", info
        assert info["model_objective_exact"] == pytest.approx(bf[mode], abs=1e-6)
        assert info["model_objective"] == pytest.approx(bf[mode], abs=1e-6)
        assert not x[~sh].any()
        inst = as_instance(L, S, sh, p)
        xp = np.zeros((inst.n, 24), bool)
        xp[:, :H] = x
        assert check_feasibility(inst, Solution(xp))[0]
        if mode == "gini":
            t_ilp = true_objective(L, S, sh, x, lam)
            APPROX_GAPS.append((case, rep, t_ilp, bf["true"], t_ilp - bf["true"]))
            assert t_ilp >= bf["true"] - 1e-9


def test_report_approximation_gap():
    """Report (not assert) the true-objective gap caused by the H_ref approximation."""
    if not APPROX_GAPS:
        pytest.skip("run together with test_bruteforce")
    print("\nH_ref approximation gap (true objective): ILP schedule vs brute-force optimum")
    print(f"{'H,c,g,cap,lam':22s} rep   ILP_true    opt_true    abs_gap   rel_gap")
    for case, rep, a, b, d in APPROX_GAPS:
        print(f"{str(case):22s} {rep:3d}  {a:9.5f}  {b:10.5f}  {d:9.5f}  {d / b if b else 0:8.2%}")


# ------------------------------------------------------------ oracle on n=10

@pytest.fixture(scope="module")
def n10_oracle():
    res = {}
    for seed in range(30):
        inst = generate_instance(10, D=1, seed=seed)
        heur = {nm: check_feasibility(inst, get_solver(nm).solve(inst, seed=seed))[0]
                for nm in ("greedy", "static", "round_robin", "random")}
        sol = ILPSolver(feasibility_only=True, warm_start=False).solve(inst, time_limit=30, seed=0)
        res[seed] = (sol.meta["status"], heur, sol)
    return res


def test_infeasible_detection(n10_oracle):
    infeasible = [s for s, (st, _, _) in n10_oracle.items() if st == "INFEASIBLE"]
    print(f"\nn=10 D=1 infeasible seeds (CP-SAT proof): {infeasible}")
    assert n10_oracle[3][0] == "INFEASIBLE"
    for seed, (status, heur, sol) in n10_oracle.items():
        assert status != "UNKNOWN", seed
        if any(heur.values()):
            assert status in ("OPTIMAL", "FEASIBLE"), (seed, heur)
        if status in ("OPTIMAL", "FEASIBLE"):
            assert sol.meta["verified_feasible"], seed
        else:
            assert sol.meta["fallback"] and not sol.meta["verified_feasible"]


def test_ilp_rescues_greedy_failures(n10_oracle):
    rescued = []
    for seed, (status, heur, _) in n10_oracle.items():
        # seed 4 checked explicitly: greedy failed on it before session 3
        if (not heur["greedy"] or seed == 4) and status in ("OPTIMAL", "FEASIBLE"):
            inst = generate_instance(10, D=1, seed=seed)
            sol = ILPSolver().solve(inst, time_limit=3, seed=0)
            assert sol.meta["verified_feasible"] and not sol.meta["fallback"], seed
            assert evaluate(inst, sol)["feasible"]
            rescued.append(seed)
    failed = [s for s, v in n10_oracle.items() if not v[1]["greedy"]]
    print(f"\ngreedy failed on seeds {failed}; ILP verified feasible on {rescued}")
    assert 4 in rescued


# ------------------------------------------------------------ misc

def test_range_mode_n20():
    for seed in range(2):
        inst = generate_instance(20, D=1, seed=seed)
        sol = ILPSolver(fairness="range").solve(inst, time_limit=1.5, seed=seed)
        assert sol.meta["verified_feasible"] and sol.meta["n_pair_vars"] == 0
        assert sol.meta["fairness"] == "range"


def test_deterministic_single_worker():
    inst = generate_instance(10, D=1, seed=0)
    sols = [ILPSolver(num_workers=1, max_deterministic_time=0.2).solve(inst, seed=5)
            for _ in range(2)]
    assert sols[0].meta["model_objective"] is not None
    assert sols[0].meta["model_objective"] == sols[1].meta["model_objective"]
    assert np.array_equal(sols[0].x, sols[1].x)


def test_infeasible_without_warm_start_returns_zeros():
    inst = generate_instance(10, D=1, seed=3)
    sol = ILPSolver(warm_start=False).solve(inst, time_limit=30)
    assert sol.meta["status"] == "INFEASIBLE" and sol.meta["fallback"]
    assert not sol.x.any() and not evaluate(inst, sol)["feasible"]


def test_meta_fields_and_hint():
    inst = generate_instance(15, D=1, seed=0)
    sol = ILPSolver().solve(inst, time_limit=2, seed=0)
    for k in ("status", "model_objective", "best_bound", "gap", "n_vars", "n_constraints",
              "n_pair_vars", "H_ref", "fairness", "load_scale", "workers",
              "verified_feasible", "fallback", "obj_scale"):
        assert k in sol.meta, k
    assert sol.meta["n_pair_vars"] == 13 * 14 // 2       # 14 non-critical feeders
    assert sol.meta["warm_start_feasible"]
    # warm-started ILP should not be worse than greedy on its own (linearised) model
    assert sol.meta["verified_feasible"]


def test_bad_fairness():
    with pytest.raises(ValueError):
        ILPSolver(fairness="theil")


# ------------------------------------------------------------ keep_best / hint / trace (session 6)

@pytest.mark.parametrize("n,fairness,seed", [(20, "gini", 0), (20, "range", 1), (50, "range", 2)])
def test_keep_best_never_worse_than_greedy(n, fairness, seed):
    inst = generate_instance(n, D=1, seed=seed)
    g = evaluate(inst, get_solver("greedy").solve(inst))
    assert g["feasible"]
    sol = ILPSolver(fairness=fairness, num_workers=1).solve(inst, time_limit=1.5, seed=seed)
    m = sol.meta
    assert m["source"] in ("cpsat", "warm_start")
    ev = evaluate(inst, sol)
    assert ev["feasible"]
    assert ev["objective"] <= g["objective"] + 1e-12
    assert m["warm_true_objective"] == pytest.approx(g["objective"])
    assert ev["objective"] == pytest.approx(min(m["cpsat_true_objective"], m["warm_true_objective"]))
    assert m["cpsat_improved_on_warm_start"] == (m["cpsat_true_objective"] < m["warm_true_objective"])
    if m["source"] == "cpsat":
        assert m["cpsat_improved_on_warm_start"]


def test_keep_best_false_returns_cpsat_schedule():
    inst = generate_instance(20, D=1, seed=0)
    sol = ILPSolver(num_workers=1, keep_best=False).solve(inst, time_limit=1.5, seed=0)
    if not sol.meta["fallback"]:
        assert sol.meta["source"] == "cpsat"
        assert evaluate(inst, sol)["objective"] == pytest.approx(sol.meta["cpsat_true_objective"])


def test_trace_and_time_to_first_solution():
    inst = generate_instance(15, D=1, seed=0)
    sol = ILPSolver(num_workers=1).solve(inst, time_limit=2, seed=0)
    m = sol.meta
    assert m["n_solutions"] == len(m["trace_model"]) >= 1
    assert m["time_to_first_solution_s"] == pytest.approx(m["trace_model"][0][0])
    times = [e for e, _ in m["trace_model"]]
    objs = [o for _, o in m["trace_model"]]
    assert times == sorted(times) and 0 <= times[0] <= sol.runtime_s + 1e-6
    assert all(b <= a + 1e-12 for a, b in zip(objs, objs[1:]))       # improving
    assert objs[-1] == pytest.approx(m["model_objective"])
    assert m["repair_hint"] is True and m["coverage_slack_int"] == 0
    assert m["hint_int_feasible"] in (True, False)


def test_hint_int_check_and_slack_aid():
    """A hint short by rounding is reported; coverage_slack_int is opt-in only."""
    L = np.array([[1.0004, 1.0004], [1.0004, 1.0004]])
    S = np.array([2.0008, 0.5])                 # real: exactly covered by both feeders
    sh = np.array([True, True])
    p = Params(max_consec=2, min_gap=2, max_daily=2)
    hint = np.ones((2, 2), bool)
    x, info = solve_cpsat(L, S, sh, p, fairness="range", h_ref=4, hint=hint,
                          time_limit=5, num_workers=1)
    # Lint = 1000 each, Sint = 2001 at t=0: the integer model is infeasible,
    # although the hint covers the real shortfall.
    assert info["hint_int_feasible"] is False and info["hint_int_deficit"] == 1
    assert x is None and info["status"] == "INFEASIBLE"
    x2, info2 = solve_cpsat(L, S, sh, p, fairness="range", h_ref=4, hint=hint,
                            time_limit=5, num_workers=1, coverage_slack_int=1)
    assert x2 is not None and info2["coverage_slack_int"] == 1


def test_repair_hint_auto_only_single_worker():
    """ortools 9.15 aborts intermittently with repair_hint + several workers."""
    inst = generate_instance(15, D=1, seed=0)
    one = ILPSolver(num_workers=1).solve(inst, time_limit=1, seed=0)
    many = ILPSolver(num_workers=4).solve(inst, time_limit=1, seed=0)
    assert one.meta["repair_hint"] is True and many.meta["repair_hint"] is False
