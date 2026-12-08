"""Test the `_physiology` module of `skcomplex.systems.biology.physiology`."""

import numpy as np

from skcomplex.systems.biology.physiology import MackeyGlassSystem


def test_mackey_glass_is_periodic_for_a_short_delay():
    """Test that the Mackey-Glass concentration keeps oscillating for the delay 6 and stays positive."""
    trajectory = MackeyGlassSystem(tau=6.0).prepare().simulate(horizon=np.arange(301.0))
    late = trajectory.get_values('cells.x')[trajectory.times > 150]
    assert late.min() > 0
    assert np.ptp(late) > 0.1
