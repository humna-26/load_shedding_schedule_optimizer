import numpy as np
import pytest

from loadshed import Instance, Params, Solution


def make_tiny(D: int = 1) -> Instance:
    """n=4: feeder 0 critical (5 MW), feeders 1-3 sheddable (4 MW each).

    S = 3 MW in slots 0..8 of each day, 0 elsewhere.
    Params: max_consec=2, min_gap=2 (so the gap constraint can be violated),
    max_daily=6.
    """
    H = 24 * D
    L = np.tile(np.array([[5.0], [4.0], [4.0], [4.0]]), (1, H))
    S = np.zeros(H)
    for d in range(D):
        S[24 * d: 24 * d + 9] = 3.0
    return Instance(n=4, D=D, H=H, L=L, S=S,
                    cls=["critical", "residential", "residential", "industrial"],
                    consumers=np.array([100, 200, 300, 50]),
                    params=Params(max_consec=2, min_gap=2, max_daily=6), seed=None)


def tiny_valid_x(inst: Instance) -> np.ndarray:
    """Round robin: in slot t (S>0) shed feeder 1 + (t % 3). Runs of 1, gaps of 2,
    3 h/day per feeder, coverage 4 >= 3."""
    x = np.zeros((inst.n, inst.H), dtype=bool)
    for t in np.flatnonzero(inst.S > 0):
        x[1 + (t % 3), t] = True
    return x


@pytest.fixture
def tiny():
    return make_tiny()


@pytest.fixture
def tiny_valid(tiny):
    return Solution(tiny_valid_x(tiny), solver_name="hand")
