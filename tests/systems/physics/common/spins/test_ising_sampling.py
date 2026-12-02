"""Test the `_ising_sampling` module of `skcomplex.systems.physics.common.spins`."""

import numpy as np

from skcomplex.systems.physics.common.spins import IsingSamplingInteraction

from .conftest import _run


def test_ising_orders_cold_and_disorders_hot():
    """Test that Ising spins stay magnetized far below the critical temperature and lose order far above it."""
    up = np.ones((12, 12))
    cold = _run(IsingSamplingInteraction('ising', target='sites', temperature=1.0), 'spin', {'spin': up})
    hot = _run(IsingSamplingInteraction('ising', target='sites', temperature=10.0), 'spin', {'spin': up})
    assert cold[-1].mean() > 0.9
    assert abs(hot[-20:].mean()) < 0.3


def test_field_aligns_the_spins():
    """Test that a strong field turns spins that start down at a high temperature."""
    down = -np.ones((12, 12))
    spins = _run(IsingSamplingInteraction('ising', target='sites', h=5.0, temperature=2.0), 'spin', {'spin': down})
    assert spins[-1].mean() > 0.9
