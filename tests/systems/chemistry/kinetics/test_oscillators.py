"""Test the `_oscillators` module of `skcomplex.systems.chemistry.kinetics`."""

import numpy as np

from skcomplex.systems.chemistry.kinetics import CubicAutocatalysisSystem, OregonatorSystem

from ....conftest import _horizon
from .conftest import _run


def _upward_crossings(times, values, level):
    """Return the interpolated times where a series crosses a level upwards."""
    below, above = values[:-1], values[1:]
    rising = np.flatnonzero((below < level) & (above >= level))
    fractions = (level - below[rising]) / (above[rising] - below[rising])
    return times[rising] + fractions * (times[rising + 1] - times[rising])


def test_oregonator_oscillates():
    """Test that the Oregonator with its standard parameters settles on a relaxation limit cycle of stable period."""
    trajectory = _run(OregonatorSystem(), until=25.0, dt=0.02)
    late = trajectory.times > 5.0
    x = trajectory.get_values('reactor.x')[late]
    periods = np.diff(_upward_crossings(trajectory.times[late], x, 0.1))
    assert len(periods) >= 2
    assert np.ptp(periods) < 0.01 * periods.mean()
    assert x.max() / x.min() > 100


def test_cubic_autocatalysis_is_bistable():
    """Test that cubic autocatalysis settles on the washout or on the reacting state depending on its start."""
    washout = _run(CubicAutocatalysisSystem(a=1.0, b=0.05), until=500.0, dt=5.0)
    reacting = _run(CubicAutocatalysisSystem(a=0.5, b=0.5), until=500.0, dt=5.0)
    assert washout.get_values('reactor.b')[-1] < 1e-3
    assert np.isclose(reacting.get_values('reactor.a')[-1], (1 - np.sqrt(1 - 4 * 0.09**2 / 0.04)) / 2, atol=1e-3)


def test_oscillators_hold_their_parameters_on_the_reactions():
    """Test that the scales and the rates are parameters of the reactions and flows, not of the reactor."""
    oregonator = OregonatorSystem(epsilon=0.05, f=0.8).prepare().system_.get_params()
    assert (oregonator['scales__epsilon'], oregonator['catalyst_reduction__f']) == (0.05, 0.8)
    built = CubicAutocatalysisSystem(F=0.03, k=0.06).prepare().system_
    params = built.get_params()
    assert (params['feed__F'], params['decay__k']) == (0.03, 0.06)
    reacting = CubicAutocatalysisSystem(a=0.5, b=0.5).prepare().system_
    flushed = reacting.set_params(feed__F=0.5).prepare().simulate(horizon=_horizon(200, 200))
    assert flushed.get_values('reactor.b')[-1] < 1e-3
    washed = built.set_params(decay__k=1.0).prepare().simulate(horizon=_horizon(200, 200))
    assert washed.get_values('reactor.b')[-1] < 1e-3
