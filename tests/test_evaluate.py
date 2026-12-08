import numpy as np
import pytest

from loadshed import (Solution, check_feasibility, evaluate, generate_instance,
                      gini, objective, overshoot_mw, runs, shed_hours, weighted_gini)

from conftest import make_tiny, tiny_valid_x


def kinds(violations):
    return {v.split(":", 1)[0] for v in violations}


# ---------------------------------------------------------------- feasibility

def test_tiny_valid_solution_passes(tiny, tiny_valid):
    ok, v = check_feasibility(tiny, tiny_valid)
    assert ok, v
    assert v == []


def _variant(tiny, edits):
    x = tiny_valid_x(tiny)
    for i, t, val in edits:
        x[i, t] = val
    return Solution(x)


def test_coverage_violation(tiny):
    sol = _variant(tiny, [(1, 0, False)])            # nobody shed in slot 0
    ok, v = check_feasibility(tiny, sol)
    assert not ok and kinds(v) == {"coverage"} and len(v) == 1


def test_protection_violation(tiny):
    sol = _variant(tiny, [(0, 20, True)])            # critical feeder shed
    ok, v = check_feasibility(tiny, sol)
    assert not ok and kinds(v) == {"protection"} and len(v) == 1


def test_max_consec_violation(tiny):
    # feeder 1 is shed at 0,3,6; add a run of 3 -> 6 h/day, gaps fine
    sol = _variant(tiny, [(1, 14, True), (1, 15, True), (1, 16, True)])
    ok, v = check_feasibility(tiny, sol)
    assert not ok and kinds(v) == {"max_consec"} and len(v) == 1


def test_min_gap_violation(tiny):
    # runs at 14 and 16 are separated by a single restored slot (min_gap=2)
    sol = _variant(tiny, [(1, 14, True), (1, 16, True)])
    ok, v = check_feasibility(tiny, sol)
    assert not ok and kinds(v) == {"min_gap"} and len(v) == 1


def test_max_daily_violation(tiny):
    # 3 + 5 = 8 h > 6, runs <= 2, gaps >= 2
    sol = _variant(tiny, [(1, t, True) for t in (12, 13, 16, 17, 20)])
    ok, v = check_feasibility(tiny, sol)
    assert not ok and kinds(v) == {"max_daily"} and len(v) == 1


def test_consecutive_run_spans_midnight():
    inst = make_tiny(D=2)
    x = tiny_valid_x(inst)
    assert x[1, 24] and not x[1, 25]   # feeder 1 already shed at 24 (day 1)
    x[1, [22, 23]] = True              # run 22,23,24 crosses midnight; 5 h on day 0
    ok, v = check_feasibility(inst, Solution(x))
    assert kinds(v) == {"max_consec"}, v


def test_shape_mismatch(tiny):
    ok, v = check_feasibility(tiny, Solution(np.zeros((3, 24), dtype=bool)))
    assert not ok and kinds(v) == {"shape"}


def test_shed_everything_noncritical_fails():
    inst = generate_instance(30, D=1, seed=1)
    x = np.zeros((inst.n, inst.H), dtype=bool)
    x[inst.noncritical_mask] = True
    ok, v = check_feasibility(inst, Solution(x))
    assert not ok
    k = kinds(v)
    assert {"max_consec", "max_daily"} <= k
    assert "coverage" not in k and "protection" not in k


def test_runs_helper():
    assert runs(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)) == [(0, 2), (3, 1), (6, 3)]
    assert runs(np.zeros(5, bool)) == []


# ---------------------------------------------------------------- gini

def test_gini_all_equal():
    assert gini([3, 3, 3, 3]) == pytest.approx(0.0)


def test_gini_known_value():
    assert gini([0, 0, 0, 10]) == pytest.approx(0.75)


def test_gini_empty_and_zero():
    assert gini([]) == 0.0
    assert gini([0, 0, 0]) == 0.0


def test_gini_matches_pairwise_definition():
    rng = np.random.default_rng(3)
    v = rng.integers(0, 10, size=17).astype(float)
    brute = np.abs(v[:, None] - v[None, :]).sum() / (2 * len(v) ** 2 * v.mean())
    assert gini(v) == pytest.approx(brute)


def test_weighted_gini_equal_weights_matches_unweighted():
    v = [1, 4, 2, 9, 0]
    assert weighted_gini(v, [7] * 5) == pytest.approx(gini(v))


def test_weighted_gini_integer_weights_equal_repetition():
    v, w = [1, 5, 2], [3, 1, 2]
    assert weighted_gini(v, w) == pytest.approx(gini([1, 1, 1, 5, 2, 2]))


# ---------------------------------------------------------------- metrics

def test_evaluate_tiny(tiny, tiny_valid):
    m = evaluate(tiny, tiny_valid)
    assert m["feasible"] and m["n_violations"] == 0
    assert m["gini"] == pytest.approx(0.0)          # 3 h each, critical excluded
    assert m["weighted_gini"] == pytest.approx(0.0)
    assert m["max_shed_hours"] == 3 and m["min_shed_hours"] == 3
    assert m["overshoot_mw"] == pytest.approx(9 * 1.0)  # 4 MW shed vs 3 MW, 9 slots
    assert m["total_shed_mwh"] == pytest.approx(36.0)
    assert m["unmet_mw"] == 0.0
    assert overshoot_mw(tiny, tiny_valid) == pytest.approx(9.0)
    assert list(shed_hours(tiny_valid)) == [0, 3, 3, 3]
    # objective = gini + lam * overshoot / sum(S) = 0 + 9 / 27
    assert m["objective"] == pytest.approx(9 / 27)
    assert evaluate(tiny, tiny_valid, lam=3.0)["objective"] == pytest.approx(1.0)


def test_objective_infeasible_is_inf_but_metrics_reported(tiny):
    x = tiny_valid_x(tiny)
    x[1, 0] = False
    sol = Solution(x)
    m = evaluate(tiny, sol)
    assert not m["feasible"] and m["objective"] == float("inf")
    assert m["unmet_mw"] == pytest.approx(3.0)
    assert objective(tiny, sol) == pytest.approx(gini(shed_hours(sol)[1:]) + 8 / 27)
