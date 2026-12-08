"""Core data model: problem parameters, instances and solutions.

These classes are the stable contract between the generator, the evaluator and
all solvers. See CONTEXT.md for the full specification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

SLOTS_PER_DAY = 24
CLASSES: tuple[str, ...] = ("critical", "industrial", "residential")


@dataclass(frozen=True)
class Params:
    """Temporal constraint parameters (all in hourly slots).

    max_consec : a feeder may be shed for at most this many consecutive slots.
    min_gap    : after an outage run ends, the feeder stays on for at least
                 this many slots before it can be shed again.
    max_daily  : at most this many shed slots per feeder per calendar day.
    """

    max_consec: int = 2
    min_gap: int = 2
    max_daily: int = 6

    def __post_init__(self) -> None:
        if self.max_consec < 1:
            raise ValueError("max_consec must be >= 1")
        if self.min_gap < 0:
            raise ValueError("min_gap must be >= 0")
        if not 0 <= self.max_daily <= SLOTS_PER_DAY:
            raise ValueError(f"max_daily must be in [0, {SLOTS_PER_DAY}]")


@dataclass(eq=False)
class Instance:
    """A load-shedding problem instance.

    n         : number of feeders
    D         : number of days
    H         : number of hourly slots, always 24 * D
    L         : float array [n, H], load of feeder i in slot t (MW)
    S         : float array [H], shortfall to cover in slot t (MW)
    cls       : list[str] of length n, each in CLASSES
    consumers : int array [n], number of consumers served by each feeder
    params    : Params
    seed      : seed used to generate the instance (None if hand-built)
    """

    n: int
    D: int
    H: int
    L: np.ndarray
    S: np.ndarray
    cls: list[str]
    consumers: np.ndarray
    params: Params = field(default_factory=Params)
    seed: int | None = None

    def __post_init__(self) -> None:
        self.L = np.asarray(self.L, dtype=float)
        self.S = np.asarray(self.S, dtype=float)
        self.consumers = np.asarray(self.consumers, dtype=np.int64)
        self.cls = list(self.cls)
        if self.H != SLOTS_PER_DAY * self.D:
            raise ValueError(f"H must equal 24*D ({SLOTS_PER_DAY * self.D}), got {self.H}")
        if self.L.shape != (self.n, self.H):
            raise ValueError(f"L must have shape {(self.n, self.H)}, got {self.L.shape}")
        if self.S.shape != (self.H,):
            raise ValueError(f"S must have shape {(self.H,)}, got {self.S.shape}")
        if self.consumers.shape != (self.n,):
            raise ValueError(f"consumers must have shape {(self.n,)}")
        if len(self.cls) != self.n:
            raise ValueError("cls must have length n")
        bad = set(self.cls) - set(CLASSES)
        if bad:
            raise ValueError(f"unknown feeder classes: {sorted(bad)}")
        if (self.L < 0).any() or (self.S < 0).any():
            raise ValueError("L and S must be non-negative")

    @property
    def critical_mask(self) -> np.ndarray:
        """Bool array [n], True for critical (never-shed) feeders."""
        return np.array([c == "critical" for c in self.cls], dtype=bool)

    @property
    def noncritical_mask(self) -> np.ndarray:
        """Bool array [n], True for feeders that may be shed."""
        return ~self.critical_mask

    @property
    def total_load(self) -> np.ndarray:
        """Float array [H], total demand per slot (MW)."""
        return self.L.sum(axis=0)

    @property
    def noncritical_load(self) -> np.ndarray:
        """Float array [H], sheddable demand per slot (MW)."""
        return self.L[self.noncritical_mask].sum(axis=0)


@dataclass(eq=False)
class Solution:
    """A shedding schedule.

    x           : bool array [n, H]; x[i, t] True means feeder i is shed in slot t
    solver_name : name of the solver that produced it
    runtime_s   : wall-clock solve time in seconds
    meta        : free-form solver info (objective value, status, iterations...)
    """

    x: np.ndarray
    solver_name: str = "unknown"
    runtime_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=bool)
        if self.x.ndim != 2:
            raise ValueError(f"x must be 2-D [n, H], got shape {self.x.shape}")
