import numpy as np
import pytest

from loadshed import CLASSES, generate_instance, sanity_check


def _same(a, b):
    return (np.array_equal(a.L, b.L) and np.array_equal(a.S, b.S)
            and a.cls == b.cls and np.array_equal(a.consumers, b.consumers)
            and a.params == b.params)


def test_deterministic_same_seed():
    assert _same(generate_instance(40, D=2, seed=7), generate_instance(40, D=2, seed=7))


def test_different_seed_differs():
    a, b = generate_instance(40, seed=1), generate_instance(40, seed=2)
    assert not np.array_equal(a.L, b.L)
    assert not np.array_equal(a.S, b.S)


def test_shapes_and_tiling():
    inst = generate_instance(25, D=3, seed=0)
    assert inst.H == 72 and inst.L.shape == (25, 72) and inst.S.shape == (72,)
    assert inst.consumers.shape == (25,) and (inst.consumers >= 1).all()
    assert np.array_equal(inst.L[:, :24], inst.L[:, 24:48])
    assert set(inst.cls) <= set(CLASSES)


def test_critical_present_and_shortfall_bounded():
    for seed in range(5):
        inst = generate_instance(50, D=2, seed=seed)
        assert inst.critical_mask.sum() >= 1
        assert (inst.S <= 0.6 * inst.noncritical_load + 1e-9).all()
        assert (inst.S > 0).all()


def test_shortfall_clipped_when_requested_too_high():
    inst = generate_instance(50, seed=0, shortfall_frac=0.9, max_daily=24, max_consec=24)
    assert (inst.S <= 0.6 * inst.noncritical_load + 1e-9).all()


def test_params_passed_through():
    inst = generate_instance(10, seed=0, max_consec=3, min_gap=2, max_daily=8)
    p = inst.params
    assert (p.max_consec, p.min_gap, p.max_daily) == (3, 2, 8)


def test_default_instance_passes_sanity_check():
    rep = sanity_check(generate_instance(50, D=1, seed=0))
    assert rep.ok, rep.issues
    assert rep.max_ratio < 1


def test_tight_params_warn_not_crash():
    with pytest.warns(RuntimeWarning, match="infeasible"):
        inst = generate_instance(50, seed=0, shortfall_frac=0.5, max_daily=1)
    assert not sanity_check(inst).ok
