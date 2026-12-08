"""Multi-start wrapper: k independent copies of a solver in k processes.

Used for the equal-compute comparison (8 cores x same wall time) against the
multi-worker ILP. Each copy gets a different seed and the SAME wall-clock
deadline: the deadline is fixed when solve() starts, so process start-up
(spawn + imports, about 1-2 s on Windows) is charged to the budget, as it
would be for any real 8-core run. The best schedule by the true objective
(`evaluate`, feasible beats infeasible) is returned.

Processes: a fresh `spawn` ProcessPoolExecutor per solve(), used as a context
manager, so every child has exited when solve() returns (also on errors).
Each child should be single-threaded; the experiment harness sets
OMP/MKL/OPENBLAS threads = 1 in the environment, which children inherit.

meta: k, base, base_opts, seeds, objectives (per run, true objective),
feasible (per run), best_index, best_objective, child_meta (meta of the best
run, without its trace), iters (sum over runs), startup_s (time until the
first child started solving), plus `status` = "ok".
"""
from __future__ import annotations

import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..model import Instance, Solution
from .base import Solver

SEED_STRIDE = 100_003
END_MARGIN_S = 0.3        # leave time to pickle and return the result


def _child(base: str, base_opts: dict, inst: Instance, seed: int, deadline: float,
           lam: float) -> dict:
    """Runs in a worker process. Uses time.time() (wall clock shared by processes)."""
    from ..evaluate import evaluate
    from . import get_solver
    start = time.time()
    tl = max(0.05, deadline - start - END_MARGIN_S)
    sol = get_solver(base, **base_opts).solve(inst, time_limit=tl, seed=seed)
    ev = evaluate(inst, sol, lam=lam)
    meta = {k: v for k, v in sol.meta.items() if k not in ("trace", "trace_model")}
    return {"x": np.packbits(sol.x, axis=1), "shape": sol.x.shape,
            "objective": float(ev["objective"]), "feasible": bool(ev["feasible"]),
            "unmet": float(ev["unmet_mw"]), "meta": meta, "start": start}


class MultiStartSolver(Solver):
    """Run `k` copies of solver `base` (registry name) with seeds
    seed + r * SEED_STRIDE in k parallel processes; return the best."""

    name = "multistart"

    def __init__(self, base: str = "local_search", k: int = 8, base_opts: dict | None = None,
                 lam: float = 1.0):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.base, self.k = base, int(k)
        self.base_opts = dict(base_opts or {})
        self.lam = lam
        if "lam" not in self.base_opts:
            import inspect
            from . import SOLVERS
            cls = SOLVERS.get(base)
            if cls is not None and "lam" in inspect.signature(cls.__init__).parameters:
                self.base_opts["lam"] = lam

    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        t0 = time.perf_counter()
        if time_limit is None:
            time_limit = 10.0
        deadline = time.time() + float(time_limit)
        seeds = [int(seed) + r * SEED_STRIDE for r in range(self.k)]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=self.k, mp_context=ctx) as pool:
            futs = [pool.submit(_child, self.base, self.base_opts, inst, s, deadline, self.lam)
                    for s in seeds]
            res = [f.result() for f in futs]
        # best: feasible first, then objective, then unmet
        order = sorted(range(self.k), key=lambda r: (not res[r]["feasible"],
                                                     res[r]["objective"], res[r]["unmet"]))
        b = order[0]
        shape = tuple(res[b]["shape"])
        x = np.unpackbits(res[b]["x"], axis=1, count=shape[1]).astype(bool)
        starts = [r["start"] for r in res]
        meta = {
            "status": "ok", "k": self.k, "base": self.base, "base_opts": self.base_opts,
            "seeds": seeds, "objectives": [r["objective"] for r in res],
            "feasible": [r["feasible"] for r in res], "best_index": b,
            "best_objective": res[b]["objective"], "child_meta": res[b]["meta"],
            "iters": int(sum(r["meta"].get("iters", 0) or 0 for r in res)),
            "startup_s": float(min(starts) - (deadline - time_limit)),
            "startup_max_s": float(max(starts) - (deadline - time_limit)),
        }
        obj = [o for o in meta["objectives"] if math.isfinite(o)]
        meta["objective_spread"] = float(max(obj) - min(obj)) if obj else math.nan
        return Solution(x, solver_name=self.name, runtime_s=time.perf_counter() - t0, meta=meta)


class LSSAx8(MultiStartSolver):
    """8 x local_search(mode="sa", frozen defaults otherwise)."""
    name = "ls_sa_x8"

    def __init__(self, k: int = 8, lam: float = 1.0, **opts):
        super().__init__("local_search", k=k, base_opts={"mode": "sa", **opts}, lam=lam)


class LSHillx8(MultiStartSolver):
    """8 x local_search(mode="hill")."""
    name = "ls_hill_x8"

    def __init__(self, k: int = 8, lam: float = 1.0, **opts):
        super().__init__("local_search", k=k, base_opts={"mode": "hill", **opts}, lam=lam)
