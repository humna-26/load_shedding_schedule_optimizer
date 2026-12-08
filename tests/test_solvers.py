import time

import numpy as np
import pytest

from loadshed import check_feasibility, evaluate, generate_instance
from loadshed.run import format_table, main, run
from loadshed.solvers import SOLVERS, GreedySolver, Solver, get_solver, register

NAMES = ["greedy", "static", "round_robin", "random"]


def test_registry():
    assert set(NAMES) <= set(SOLVERS)
    for name in NAMES:
        s = get_solver(name)
        assert isinstance(s, Solver) and s.name == name
    with pytest.raises(KeyError):
        get_solver("nope")


def test_register_new_solver():
    class Dummy(Solver):
        name = "dummy_test"

        def solve(self, inst, time_limit=None, seed=0):
            raise NotImplementedError

    try:
        assert register(Dummy) is Dummy and SOLVERS["dummy_test"] is Dummy
    finally:
        SOLVERS.pop("dummy_test", None)


_GRID = {(n, D, s): None for n in (10, 50, 200) for D in (1, 3) for s in range(3)}


def _inst(n, D, s):
    if _GRID[(n, D, s)] is None:
        _GRID[(n, D, s)] = generate_instance(n, D=D, seed=s)
    return _GRID[(n, D, s)]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n,D,seed", list(_GRID))
def test_solver_feasible(name, n, D, seed):
    inst = _inst(n, D, seed)
    sol = get_solver(name).solve(inst, seed=seed)
    ok, v = check_feasibility(inst, sol)
    assert ok, v[:5]
    assert sol.solver_name == name and sol.runtime_s >= 0


@pytest.mark.parametrize("name", NAMES)
def test_solver_deterministic(name):
    inst = generate_instance(50, D=2, seed=4)
    a = get_solver(name).solve(inst, seed=7)
    b = get_solver(name).solve(inst, seed=7)
    assert np.array_equal(a.x, b.x)


def test_random_depends_on_seed():
    inst = generate_instance(50, seed=0)
    s = get_solver("random")
    assert not np.array_equal(s.solve(inst, seed=1).x, s.solve(inst, seed=2).x)


def test_greedy_fairer_than_static():
    g, st = [], []
    for seed in range(5):
        inst = generate_instance(50, D=1, seed=seed)
        g.append(evaluate(inst, GreedySolver().solve(inst))["gini"])
        st.append(evaluate(inst, get_solver("static").solve(inst))["gini"])
    assert np.mean(g) < np.mean(st)


@pytest.mark.parametrize("kw", [dict(tiebreak="load_asc"), dict(continue_bonus=True),
                                dict(swap=False)])
def test_greedy_variants_feasible(kw):
    inst = generate_instance(50, D=3, seed=1)
    ok, v = check_feasibility(inst, GreedySolver(**kw).solve(inst))
    assert ok, v[:5]


def test_greedy_bad_tiebreak():
    with pytest.raises(ValueError):
        GreedySolver(tiebreak="random")


def test_greedy_performance():
    inst = generate_instance(1000, D=7, seed=0)
    t0 = time.perf_counter()
    sol = GreedySolver().solve(inst)
    assert time.perf_counter() - t0 < 10.0
    assert check_feasibility(inst, sol)[0]


def test_cli_and_csv(tmp_path, capsys):
    path = tmp_path / "out.csv"
    assert main(["--n", "20", "--solvers", "greedy,static", "--csv", str(path)]) == 0
    assert main(["--n", "20", "--solvers", "random", "--csv", str(path)]) == 0
    out = capsys.readouterr().out
    assert "objective" in out and "greedy" in out
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 4 and lines[0].startswith("n,D,seed,solver")


def test_format_table_aligned():
    rows = run(20, 1, 0, ["greedy", "static"])
    lines = format_table(rows).splitlines()
    assert len({len(l) for l in lines}) == 1


@pytest.mark.parametrize("name", NAMES)
def test_repair_never_breaks_temporal_constraints(name):
    """On tiny, tight instances (where repairs fire and some are even provably
    infeasible), any failure must be coverage only, never constraints 2-5."""
    total_repairs = 0
    for seed in range(3, 20):
        inst = generate_instance(10, D=1, seed=seed)
        sol = get_solver(name).solve(inst, seed=seed)
        total_repairs += sol.meta["n_repairs"]
        _, v = check_feasibility(inst, sol)
        assert all(m.startswith("coverage") for m in v), v[:3]
        assert sorted({int(m.split("slot ")[1].split()[0]) for m in v}) == \
            sorted(sol.meta["uncovered_slots"])
    if name != "greedy":
        assert total_repairs > 0


def test_solver_opts_parsing():
    from loadshed.run import build_solver, parse_solver_opts
    o = parse_solver_opts("fairness=range,lam=0.5,greedy.tiebreak=load_asc,ilp.warm_start=false")
    assert o == {None: {"fairness": "range", "lam": 0.5},
                 "greedy": {"tiebreak": "load_asc"}, "ilp": {"warm_start": False}}
    g = build_solver("greedy", o, lam=2.0)
    assert g.tiebreak == "load_asc" and g.lam == 0.5        # explicit opt beats --lam
    i = build_solver("ilp", o, lam=2.0)
    assert i.fairness == "range" and i.warm_start is False
    with pytest.raises(SystemExit):
        build_solver("static", {"static": {"foo": 1}})


def test_cli_ilp_columns(capsys):
    assert main(["--n", "10", "--solvers", "greedy,ilp", "--time-limit", "2",
                 "--solver-opts", "fairness=range"]) == 0
    out = capsys.readouterr().out
    assert "status" in out and "gap" in out
