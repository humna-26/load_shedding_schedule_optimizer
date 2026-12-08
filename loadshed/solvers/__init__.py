"""Solvers and the solver registry.

To add a solver: implement a `Solver` subclass with a unique `name`, import it
here and add one `register(...)` line. `SOLVERS` maps name -> class.
"""
from __future__ import annotations

from .base import Solver
from .baselines import RandomSolver, RoundRobinSolver, StaticSolver
from .common import ConstraintState, FlipChecker, fill_in_order
from .greedy import GreedySolver
from .ilp import ILPGini8w, ILPRange8w, ILPSolver
from .local_search import LocalSearchSolver
from .multistart import LSHillx8, LSSAx8, MultiStartSolver

SOLVERS: dict[str, type[Solver]] = {}


def register(cls: type[Solver]) -> type[Solver]:
    """Add a Solver class to SOLVERS under cls.name (usable as a decorator)."""
    if cls.name in SOLVERS and SOLVERS[cls.name] is not cls:
        raise ValueError(f"solver name {cls.name!r} already registered")
    SOLVERS[cls.name] = cls
    return cls


def get_solver(name: str, **kwargs) -> Solver:
    """Instantiate a registered solver by name."""
    try:
        return SOLVERS[name](**kwargs)
    except KeyError:
        raise KeyError(f"unknown solver {name!r}; available: {sorted(SOLVERS)}") from None


register(GreedySolver)
register(StaticSolver)
register(RoundRobinSolver)
register(RandomSolver)
register(ILPSolver)
register(LocalSearchSolver)
register(ILPRange8w)
register(ILPGini8w)
register(MultiStartSolver)
register(LSSAx8)
register(LSHillx8)

__all__ = ["Solver", "SOLVERS", "register", "get_solver", "ConstraintState",
           "fill_in_order", "GreedySolver", "StaticSolver", "RoundRobinSolver",
           "RandomSolver", "ILPSolver", "LocalSearchSolver", "FlipChecker",
           "ILPRange8w", "ILPGini8w", "MultiStartSolver", "LSSAx8", "LSHillx8"]
