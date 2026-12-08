"""MultiStartSolver (session 6) and the 8-core solver variants."""
import multiprocessing as mp

import pytest

from loadshed import evaluate, generate_instance
from loadshed.solvers import SOLVERS, ILPSolver, MultiStartSolver, get_solver


def test_multistart_tiny_instance_no_leak():
    inst = generate_instance(15, D=1, seed=0)
    ms = MultiStartSolver("local_search", k=2, base_opts={"mode": "hill"})
    sol = ms.solve(inst, time_limit=4.0, seed=7)
    m = sol.meta
    assert m["k"] == 2 and len(m["objectives"]) == 2 and len(m["seeds"]) == 2
    assert m["seeds"][0] != m["seeds"][1]
    assert 0 <= m["best_index"] < 2
    ev = evaluate(inst, sol)
    assert ev["objective"] == pytest.approx(min(m["objectives"]))
    assert ev["objective"] == pytest.approx(m["best_objective"])
    assert sol.runtime_s < 4.0 + 3.0                 # same wall budget (+ shutdown slack)
    assert mp.active_children() == []                # every worker process has exited


def test_multistart_returns_feasible_over_infeasible():
    # constructive base solvers are fast; random differs by seed
    inst = generate_instance(10, D=1, seed=0)
    sol = MultiStartSolver("random", k=2).solve(inst, time_limit=3.0, seed=0)
    feas = sol.meta["feasible"]
    if any(feas):
        assert evaluate(inst, sol)["feasible"]


def test_registered_8core_names():
    for name in ("ls_sa_x8", "ls_hill_x8", "ilp_range_8w", "ilp_gini_8w", "multistart"):
        assert name in SOLVERS
    s = get_solver("ls_sa_x8")
    assert s.k == 8 and s.base_opts["mode"] == "sa"
    assert get_solver("ls_hill_x8").base_opts["mode"] == "hill"
    r = get_solver("ilp_range_8w")
    assert isinstance(r, ILPSolver) and r.num_workers == 8 and r.fairness == "range"
    g = get_solver("ilp_gini_8w", lam=0.5)
    assert g.num_workers == 8 and g.fairness == "gini" and g.lam == 0.5


def test_bad_k():
    with pytest.raises(ValueError):
        MultiStartSolver(k=0)
