import math
import warnings

import numpy as np
import pytest

from loadshed import (Solution, check_feasibility, evaluate, generate_instance, gini,
                      overshoot_mw, shed_hours, unmet_mw)
from loadshed.evaluate import temporal_violations
from loadshed.solvers import FlipChecker, LocalSearchSolver, get_solver
from loadshed.solvers.common import ConstraintState
from loadshed.solvers.local_search import _LSState

PARAMS = [
    dict(max_consec=2, min_gap=2, max_daily=6),
    dict(max_consec=3, min_gap=3, max_daily=8),
    dict(max_consec=1, min_gap=0, max_daily=4),
    dict(max_consec=3, min_gap=1, max_daily=5),
    dict(max_consec=2, min_gap=3, max_daily=24),
    dict(max_consec=4, min_gap=2, max_daily=3),
]


def _inst(n, D, seed, params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate_instance(n, D=D, seed=seed, critical_frac=0.2, **params)


def _random_valid_x(inst, rng, p):
    st = ConstraintState(inst)
    for t in range(inst.H):
        st.commit_slot(t, st.eligible_mask(t) & (rng.random(inst.n) < p))
    return st.x.copy()


def _truth(inst, x, i, t):
    row = x[i].copy()
    row[t] = not row[t]
    if row[t] and inst.cls[i] == "critical":
        return False
    return not temporal_violations(row, inst.params, i)


# ------------------------------------------------------------ FlipChecker

@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize("D", [1, 2, 3])
def test_flipchecker_random_walk(params, D):
    rng = np.random.default_rng(D * 31 + params["max_consec"] * 7 + params["min_gap"])
    inst = _inst(6, D, D, params)
    x = _random_valid_x(inst, rng, rng.uniform(0.3, 0.9))
    chk = FlipChecker(x, inst.params, inst.noncritical_mask)
    n_valid = 0
    for _ in range(2500):
        i, t = int(rng.integers(inst.n)), int(rng.integers(inst.H))
        if rng.random() < 0.3:                       # bias towards midnight
            t = int(min(inst.H - 1, max(0, 24 * rng.integers(1, D + 1) + rng.integers(-3, 3))))
        v = chk.can_flip(i, t)
        assert v == _truth(inst, x, i, t), (i, t, x[i].astype(int))
        if v:
            n_valid += 1
            chk.apply(i, t)
            x[i, t] = not x[i, t]
            assert np.array_equal(chk.to_array(), x)
    assert n_valid > 100
    for i in range(inst.n):                          # day counters consistent
        assert chk.day[i] == list(x[i].reshape(-1, 24).sum(axis=1))


@pytest.mark.parametrize("params", PARAMS)
def test_flipchecker_two_flip_shift(params):
    """Shift = off at t then on at t' on the same row, with rollback."""
    rng = np.random.default_rng(params["max_daily"] + 100 * params["min_gap"])
    inst = _inst(6, 2, 5, params)
    x = _random_valid_x(inst, rng, 0.6)
    chk = FlipChecker(x, inst.params, inst.noncritical_mask)
    tested = 0
    for _ in range(3000):
        i = int(rng.integers(inst.n))
        on = np.flatnonzero(x[i])
        if on.size == 0:
            continue
        t = int(rng.choice(on))
        t2 = int(np.clip(t + rng.integers(-4, 5), 0, inst.H - 1))
        if t2 == t or x[i, t2]:
            continue
        v1 = chk.can_flip(i, t)
        assert v1 == _truth(inst, x, i, t)
        if not v1:
            continue
        chk.apply(i, t)
        x[i, t] = False
        v2 = chk.can_flip(i, t2)
        assert v2 == _truth(inst, x, i, t2), (i, t, t2)
        tested += 1
        if v2 and rng.random() < 0.5:
            chk.apply(i, t2)
            x[i, t2] = True
        else:                                        # rollback
            chk.undo(i, t)
            x[i, t] = True
        assert np.array_equal(chk.to_array(), x)
    assert tested > 50


def test_flipchecker_midnight_cases():
    inst = _inst(4, 2, 0, dict(max_consec=2, min_gap=2, max_daily=6))
    i = int(np.flatnonzero(inst.noncritical_mask)[0])
    x = np.zeros((inst.n, inst.H), bool)
    x[i, [22, 23]] = True
    chk = FlipChecker(x, inst.params, inst.noncritical_mask)
    assert not chk.can_flip(i, 24)          # run 22-24 crosses midnight, length 3
    assert not chk.can_flip(i, 25)          # gap of 1 across midnight < min_gap
    assert chk.can_flip(i, 26)              # gap of 2 ok
    assert not chk.can_flip(i, 20)          # gap of 1 before the run
    assert chk.can_flip(i, 19)


# ------------------------------------------------------------ incremental state

def test_incremental_state_matches_evaluate():
    inst = generate_instance(40, D=2, seed=3)
    x0 = get_solver("greedy").solve(inst).x
    st = _LSState(inst, x0, lam=1.0, mu=50.0)
    rng = np.random.default_rng(0)
    done = 0
    while done < 5000:
        k, t = int(rng.integers(st.m)), int(rng.integers(st.H))
        if st.chk.can_flip(k, t):
            st.flip(k, t)
            done += 1
    sol = Solution(st.to_x(st.snapshot(), inst.n))
    hrs = shed_hours(sol)[inst.noncritical_mask]
    assert list(hrs) == st.h
    assert st.over == pytest.approx(overshoot_mw(inst, sol), abs=1e-9)
    assert st.unmet == pytest.approx(unmet_mw(inst, sol), abs=1e-9)
    assert st.gini() == pytest.approx(gini(hrs), abs=1e-12)
    m = evaluate(inst, sol)
    expected = gini(hrs) + m["overshoot_mw"] / inst.S.sum() + 50 * m["unmet_mw"] / inst.S.sum()
    assert st.objective() == pytest.approx(expected, abs=1e-9)
    assert (len(st.unmet_slots) == 0) == check_feasibility(inst, sol)[0]


def test_search_objective_matches_evaluate():
    inst = generate_instance(50, D=1, seed=1)
    sol = LocalSearchSolver(max_iters=30_000).solve(inst, seed=0)
    assert sol.meta["search_best_objective"] == pytest.approx(
        evaluate(inst, sol)["objective"], abs=1e-9)


# ------------------------------------------------------------ solver behaviour

GRID = [(n, D, s) for n in (10, 50, 200) for D in (1, 3) for s in range(3)]


@pytest.mark.parametrize("n,D,seed", GRID)
def test_feasible_and_never_worse(n, D, seed):
    inst = generate_instance(n, D=D, seed=seed)
    sol = LocalSearchSolver(max_iters=20_000).solve(inst, seed=seed)
    m = evaluate(inst, sol)
    init_ok = math.isfinite(sol.meta["init_objective"])
    if init_ok:
        assert m["feasible"] and sol.meta["verified_feasible"]
        assert m["objective"] <= sol.meta["init_objective"] + 1e-12


@pytest.mark.parametrize("mode", ["sa", "hill"])
def test_deterministic_with_max_iters(mode):
    inst = generate_instance(50, D=2, seed=4)
    a = LocalSearchSolver(mode=mode, max_iters=15_000, restarts=2).solve(inst, seed=3)
    b = LocalSearchSolver(mode=mode, max_iters=15_000, restarts=2).solve(inst, seed=3)
    assert np.array_equal(a.x, b.x)
    assert a.meta["moves"] == b.meta["moves"]
    c = LocalSearchSolver(mode=mode, max_iters=15_000, restarts=2).solve(inst, seed=4)
    assert a.meta["moves"] != c.meta["moves"]      # different RNG trajectory


def test_beats_greedy_n50():
    ls, gr = [], []
    for seed in range(3):
        inst = generate_instance(50, D=1, seed=seed)
        gr.append(evaluate(inst, get_solver("greedy").solve(inst))["objective"])
        ls.append(evaluate(inst, LocalSearchSolver(max_iters=200_000).solve(inst, seed=seed))
                  ["objective"])
    print(f"\nn=50 mean objective: greedy {np.mean(gr):.4f}, local_search {np.mean(ls):.4f}")
    assert np.mean(ls) < np.mean(gr)


def test_repair_from_infeasible_greedy():
    # seed 34: the frozen greedy (continue_bonus=True, load_asc) dead-ends here
    # (with the pre-session-6 defaults it was seed 15)
    inst = generate_instance(10, D=1, seed=34)
    g = get_solver("greedy").solve(inst)
    assert not check_feasibility(inst, g)[0]          # greedy fails here
    sol = LocalSearchSolver(max_iters=100_000).solve(inst, seed=0)
    assert isinstance(sol, Solution) and sol.x.shape == (inst.n, inst.H)
    ok, v = check_feasibility(inst, sol)
    assert all(m.startswith("coverage") for m in v)    # never temporal violations
    print(f"\nn=10 seed 15: local search feasible={ok}, unmet={unmet_mw(inst, sol):.3f} MW "
          f"(greedy unmet {unmet_mw(inst, g):.3f} MW)")


def test_infeasible_instance_does_not_crash():
    inst = generate_instance(10, D=1, seed=3)           # provably infeasible
    sol = LocalSearchSolver(max_iters=20_000).solve(inst, seed=0)
    assert not sol.meta["verified_feasible"]
    assert all(m.startswith("coverage") for m in check_feasibility(inst, sol)[1])


@pytest.mark.parametrize("mode", ["sa", "hill"])
def test_modes_and_monotone_trace(mode):
    inst = generate_instance(50, D=1, seed=0)
    sol = LocalSearchSolver(mode=mode, trace_every_s=0.05, restarts=2).solve(
        inst, time_limit=0.6, seed=1)
    tr = [v for _, v in sol.meta["trace"]]
    assert len(tr) >= 3
    assert all(b <= a + 1e-12 for a, b in zip(tr, tr[1:]))
    times = [e for e, _ in sol.meta["trace"]]
    assert times == sorted(times)
    me = sol.meta
    assert me["mode"] == mode and me["restarts"] == 2 and me["iters"] > 0
    assert set(me["moves"]) == {"remove", "swap", "shift", "add"}
    if mode == "sa":
        assert me["T0"] > 0 and me["final_T"] < me["T0"]
    else:
        assert me["T0"] is None
    for s in me["moves"].values():
        assert s["improved"] <= s["accepted"] <= s["proposed"] - s["invalid"]


@pytest.mark.parametrize("init", ["static", "round_robin", "random"])
def test_other_inits(init):
    inst = generate_instance(30, D=1, seed=0)
    sol = LocalSearchSolver(init=init, max_iters=20_000).solve(inst, seed=0)
    assert sol.meta["init"] == init and sol.meta["verified_feasible"]
    assert sol.meta["best_objective"] <= sol.meta["init_objective"] + 1e-12


def test_bad_args():
    with pytest.raises(ValueError):
        LocalSearchSolver(mode="tabu")
    with pytest.raises(ValueError):
        LocalSearchSolver(move_weights={"teleport": 1.0})
    with pytest.raises(ValueError):
        LocalSearchSolver(init="local_search")
