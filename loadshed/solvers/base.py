"""Solver interface. Concrete solvers live in sibling modules."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..model import Instance, Solution


class Solver(ABC):
    """Base class for all solvers.

    Subclasses set a class attribute `name` and implement `solve`, which must
    return a Solution with x of shape [inst.n, inst.H], solver_name=self.name
    and runtime_s set to the wall-clock solve time.
    """

    name: str = "base"

    @abstractmethod
    def solve(self, inst: Instance, time_limit: float | None = None,
              seed: int = 0) -> Solution:
        """Return a schedule for `inst` within `time_limit` seconds (None = no limit)."""
