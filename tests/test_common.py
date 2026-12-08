"""Cross-check ConstraintState against check_feasibility."""
import warnings

import numpy as np
import pytest

from loadshed import Solution, check_feasibility, generate_instance
from loadshed.solvers.common import ConstraintState, fill_in_order


def temporal_kinds_for(inst, x, i):
    """Non-coverage violations of feeder i (coverage is the solver's job)."""
    _, v = check_feasibility(inst, Solution(x))
    return [m for m in v if not m.startswith("coverage") and f"feeder {i} " in m]


PARAMS = [
    dict(max_consec=2, min_gap=2, max_daily=6),     # defaults
    dict(max_consec=1, min_gap=0, max_daily=4),
    dict(max_consec=3, min_gap=1, max_daily=5),
    dict(max_consec=2, min_gap=3, max_daily=24),
    dict(max_consec=4, min_gap=2, max_daily=3),
]


@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_can_shed_matches_check_feasibility(params, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inst = generate_instance(6, D=2, seed=seed, critical_frac=0.2, **params)
    rng = np.random.default_rng(100 + seed)
    p_shed = rng.uniform(0.4, 0.9)
    st = ConstraintState(inst)
    for t in range(inst.H):
        for i in range(inst.n):
            q = st.can_shed(i, t)
            # what check_feasibility says about prefix + {x[i,t] = 1}
            x = st.x.copy()
            x[:, t:] = False
            x[i, t] = True
            assert (not temporal_kinds_for(inst, x, i)) == q, (t, i, q)
            if q and rng.random() < p_shed:
                st.commit(i, t)
        st.advance()
    ok, v = check_feasibility(inst, Solution(st.x))
    assert all(m.startswith("coverage") for m in v), v


def test_random_approved_schedules_are_feasible():
    for seed in range(20):
        inst = generate_instance(30, D=3, seed=seed)
        rng = np.random.default_rng(seed)
        st = ConstraintState(inst)
        for t in range(inst.H):
            elig = st.eligible_mask(t)
            st.commit_slot(t, elig & (rng.random(inst.n) < 0.7))
        _, v = check_feasibility(inst, Solution(st.x))
        assert all(m.startswith("coverage") for m in v), v[:3]


def test_state_counters():
    inst = generate_instance(5, D=2, seed=0, critical_frac=0.0,
                             max_consec=2, min_gap=2, max_daily=6)
    st = ConstraintState(inst)
    st.commit_slot(0, [0])
    st.commit_slot(1, [0])
    assert st.run_len[0] == 2 and st.cum_hours[0] == 2 and st.day_hours[0] == 2
    assert not st.can_shed(0, 2)                  # max_consec reached
    st.commit_slot(2, [])
    assert st.since_end[0] == 1 and not st.can_shed(0, 3)   # min_gap = 2
    st.commit_slot(3, [])
    assert st.can_shed(0, 4)
    for t in range(4, 24):
        st.commit_slot(t, [])
    assert st.day_hours[0] == 0 and st.cum_hours[0] == 2     # new day resets


def test_commit_rejects_illegal_and_wrong_slot():
    inst = generate_instance(10, seed=0)
    st = ConstraintState(inst)
    crit = int(np.flatnonzero(inst.critical_mask)[0])
    with pytest.raises(ValueError):
        st.commit(crit, 0)
    with pytest.raises(ValueError):
        st.can_shed(0, 5)


def test_fill_in_order():
    loads = np.array([5.0, 3.0, 2.0, 1.0])
    assert list(fill_in_order(np.array([0, 1, 2, 3]), loads, 7.0)) == [0, 1]
    assert list(fill_in_order(np.array([3, 2]), loads, 10.0)) == [3, 2]
    assert fill_in_order(np.array([0]), loads, 0.0).size == 0
