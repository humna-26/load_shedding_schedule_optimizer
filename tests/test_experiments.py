"""Light tests for the experiment harness (never runs the real sweep)."""
import csv
import math
import os

import numpy as np
import pytest

from experiments import aggregate as agg
from experiments import run_experiments as rx


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_row_schema_and_writer(tmp_path):
    j = rx.job("E1", 10, 1, 100, "greedy")
    row = rx.run_job(j, str(tmp_path))
    assert set(row) == set(rx.COLUMNS)
    assert row["status"] == "ok" and row["error"] == ""
    rx.append_row(str(tmp_path), row)
    rows = _rows(tmp_path / "e1.csv")
    assert list(rows[0].keys()) == rx.COLUMNS and len(rows) == 1
    assert rx.row_key(rows[0]) == rx.job_key(j)


def test_error_is_recorded_not_raised(tmp_path):
    j = rx.job("E1", 10, 1, 100, "greedy", options={"tiebreak": "nonsense"})
    row = rx.run_job(j, str(tmp_path))
    assert row["status"] == "error" and "ValueError" in row["error"]


def test_resumable_no_duplicates(tmp_path):
    jobs = [rx.job("E1", 10, 1, 100, "greedy"), rx.job("E1", 10, 1, 100, "static")]
    s1 = rx.run_jobs(jobs, str(tmp_path), 1, "t")
    s2 = rx.run_jobs(jobs, str(tmp_path), 1, "t")
    assert s1["ran"] == 2 and s2["ran"] == 0 and s2["skipped"] == 2
    assert len(_rows(tmp_path / "e1.csv")) == 2


def test_job_lists_use_fresh_seeds():
    c = rx.Config()
    for fn in (rx.jobs_e1, rx.jobs_e2, rx.jobs_e3, rx.jobs_e4, rx.jobs_e5, rx.jobs_e6,
               rx.jobs_e6d):
        for j in fn(c):
            assert j["seed"] >= 100, (fn.__name__, j)
    e1 = rx.jobs_e1(c)
    assert {j["seed"] for j in e1 if j["n"] == 1000} == set(range(100, 105))
    assert {j["seed"] for j in e1 if j["n"] == 200} == set(range(100, 110))
    assert not any(j["solver"] == "ilp_gini" and j["n"] > 200 for j in e1)
    assert {j["budget_s"] for j in e1 if j["solver"] == "ls_sa"} == {10.0, 20.0, 30.0}
    keys = [rx.job_key(j) for fn in (rx.jobs_e1, rx.jobs_e2, rx.jobs_e3, rx.jobs_e4,
                                      rx.jobs_e5, rx.jobs_e6, rx.jobs_e6d) for j in fn(c)]
    assert len(keys) == len(set(keys))


def _hand_csv(path):
    rows = []
    for seed in range(100, 106):
        for solver, obj in (("greedy", 0.10), ("ls_sa", 0.05), ("ilp_gini", 0.06),
                            ("ilp_range", 0.07), ("ls_hill", 0.08)):
            r = {c: "" for c in rx.COLUMNS}
            r.update(experiment="E1", n=20, D=1, seed=seed, solver=solver, options="", lam=1.0,
                     budget_s=10 if solver != "greedy" else "", feasible=True, gini=obj / 2,
                     overshoot_mw=1.0, objective=obj + 0.001 * seed, runtime_s=1.0, status="ok")
            rows.append(r)
    for solver in ("greedy", "ls_sa"):                 # an unsolved instance
        r = {c: "" for c in rx.COLUMNS}
        r.update(experiment="E1", n=20, D=1, seed=999, solver=solver, options="", lam=1.0,
                 feasible=False, objective=math.inf, runtime_s=1.0, status="ok")
        rows.append(r)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rx.COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_aggregate_hand_made(tmp_path):
    _hand_csv(tmp_path / "e1.csv")
    text = agg.aggregate(str(tmp_path))
    assert "## Unsolved instances" in text and "| E1 | 20 | 1 | 999 |" in text
    df = agg.load(str(tmp_path))
    q = agg.drop_unsolved(df, agg.unsolved_instances(df))
    assert 999 not in set(q.seed)
    st = agg.paired_stats(q[q.experiment == "E1"], "ls_sa", "greedy")
    assert st["first_wins"] == "1.00" and st["both_feasible"] == 6
    assert st["mean_diff"] == pytest.approx(-0.05)
    assert float(st["wilcoxon_p"]) < 0.05
    best = agg.paired_stats(q, "ls_sa", "ilp_best")       # ilp_best = per-seed min(gini, range)
    assert best["mean_diff"] == pytest.approx(-0.01)
    assert os.path.exists(tmp_path / "tables" / "e1_quality.csv")
    assert "ls_sa" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_quick_pipeline_and_plots(tmp_path):
    """Tiny in-process run of every experiment kind, then aggregate + plot."""
    J = rx.job
    jobs = [J("E1", 10, 1, s, sv, budget=0.5 if sv in rx.BUDGETED else None)
            for s in (100, 101) for sv in rx.SOLVER_NAMES]
    jobs += [J("E2a", 4, 1, 100, "ilp_gini", budget=2.0, kind="e2a"),
             J("E2b", 10, 1, 100, "ilp_range", budget=0.2, kind="e2b"),
             J("E3", 50, 1, 100, "greedy"),
             J("E3", 50, 1, 100, "ls_sa", budget=0.3, kind="ls_speed")]
    jobs += [J("E4", 20, 2, 100, sv, budget=0.5 if sv in rx.BUDGETED else None, save=True)
             for sv in ("greedy", "ls_sa")]
    jobs += [J("E5", 20, 1, 100, sv, save=True) for sv in ("greedy", "static")]
    jobs += [J("E6a", 20, 1, 100, "greedy", lam=lam) for lam in (0.3, 1.0)]
    jobs += [J("E6a", 20, 1, 100, "static")]
    for j in jobs:
        row = rx.run_job(j, str(tmp_path))
        assert row["status"] != "error", row["error"]
        rx.append_row(str(tmp_path), row)
    text = agg.aggregate(str(tmp_path))
    for sec in ("E1", "E2a", "E2b", "E3", "E4", "E5", "E6a"):
        assert f"## {sec}" in text, sec
    from experiments.plot import plot_all
    paths = plot_all(str(tmp_path), str(tmp_path / "fig"))
    names = {os.path.basename(p)[:2] for p in paths}
    assert names == {"F1", "F2", "F3", "F4", "F5", "F6", "F7"}
    assert all(os.path.getsize(p) > 5000 for p in paths)
    z = np.load(next((tmp_path / "solutions").iterdir()))
    assert "x" in z and "shape" in z


# ------------------------------------------------------------ v2 (session 6)
def test_v2_seed_hygiene_and_job_lists():
    from experiments import run_v2 as r2
    tune = r2.jobs_tune_greedy() + r2.jobs_tune_ls()
    assert {j["seed"] for j in tune} == set(range(10))
    c = r2.Config2()
    jobs = [j for f in r2.EXPERIMENTS.values() for j in f(c)]
    seeds = {j["seed"] for j in jobs}
    assert seeds <= set(range(200, 210))                 # fresh test seeds only
    keys = [rx.job_key(j) for j in jobs]
    assert len(keys) == len(set(keys))                   # no duplicate jobs
    for j in jobs:                                       # 8-core jobs carry threads=8
        assert (j["threads"] == 8) == (j["solver"] in r2.MC)
        assert (j["budget_s"] is not None) == (j["solver"] in rx.BUDGETED)
    one, many = [p[1] for p in r2.plan(list(r2.EXPERIMENTS), c, 11, 2)]
    assert all(j["solver"] not in r2.MC for j in one) and all(j["solver"] in r2.MC for j in many)
    e1 = r2.jobs_e1(c)
    assert len(e1) == 5 * 10 * 8 + 2 * 5 * 7


def test_v2_resumable_tiny(tmp_path):
    from experiments import run_v2 as r2
    j = rx.job("E1", 10, 1, 200, "greedy")
    rx.run_jobs([j], str(tmp_path), 1, "t")
    rx.run_jobs([j], str(tmp_path), 1, "t")
    rows = list(csv.DictReader(open(tmp_path / "e1.csv")))
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert r2.ls_frozen() in ("ls_sa", "ls_hill")
