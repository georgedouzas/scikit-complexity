"""Test the `_clocks` module of `skcomplex.systems.biology.systems_biology`."""

import numpy as np
import pytest

from skcomplex.systems.biology.systems_biology import CircadianClockSystem

from ....conftest import _horizon


def _crossing_periods(times, series, level):
    """Return the intervals between upward crossings of a level."""
    above = np.asarray(series) >= level
    crossings = np.flatnonzero(~above[:-1] & above[1:])
    return np.diff(np.asarray(times)[crossings])


def test_circadian_clock_period_is_about_a_day():
    """Test that Goldbeter's PER system oscillates with a period of about 23.7 hours."""
    trajectory = CircadianClockSystem().prepare().simulate(horizon=_horizon(240, 0.5))
    keep = trajectory.times > 48
    mrna = trajectory.get_values('clock.M')[keep]
    periods = _crossing_periods(trajectory.times[keep], mrna, mrna.mean())
    assert abs(periods.mean() - 23.7) < 1.0


def test_circadian_clock_period_lengthens_with_degradation():
    """Test that a larger maximal degradation rate of PER lengthens the period of Goldbeter's clock."""
    periods = []
    for v_d in (0.8, 1.6):
        trajectory = CircadianClockSystem(v_d=v_d).prepare().simulate(horizon=_horizon(480, 0.1))
        keep = trajectory.times > 240
        mrna = trajectory.get_values('clock.M')[keep]
        periods.append(_crossing_periods(trajectory.times[keep], mrna, mrna.mean()).mean())
    assert periods[0] == pytest.approx(22.6, abs=0.5)
    assert periods[1] == pytest.approx(29.3, abs=0.5)
