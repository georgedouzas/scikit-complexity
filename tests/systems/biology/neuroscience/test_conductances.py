"""Test the `_conductances` module of `skcomplex.systems.biology.neuroscience`."""

import numpy as np

from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.systems.biology.neuroscience import FitzhughNagumoSystem, HodgkinHuxleySystem

from ..conftest import TOLERANCE

HODGKIN_HUXLEY_THRESHOLD = 6.2


def _spike_times(trajectory):
    """Return the times of the spike events of a trajectory."""
    return np.array([event.time for event in trajectory.events if event.label == 'spike'])


def test_hodgkin_huxley_spikes():
    """Test that Hodgkin-Huxley fires periodically above a threshold current within 10% of the published 6.2."""
    trajectory = HodgkinHuxleySystem(I=10.0).prepare().simulate(dt=0.5, until=100)
    intervals = np.diff(_spike_times(trajectory))[1:]
    assert len(intervals) >= 4
    assert np.ptp(intervals) < 0.01 * intervals.mean()
    below = (
        HodgkinHuxleySystem(I=(1 - TOLERANCE) * HODGKIN_HUXLEY_THRESHOLD)
        .prepare()
        .system_.prepare()
        .simulate(until=150, dt=0.5)
    )
    above = (
        HodgkinHuxleySystem(I=(1 + TOLERANCE) * HODGKIN_HUXLEY_THRESHOLD)
        .prepare()
        .system_.prepare()
        .simulate(until=150, dt=0.5)
    )
    assert len(_spike_times(below)) <= 1
    assert len(_spike_times(above)) >= 6


def test_fitzhugh_nagumo_neuron_needs_current_to_oscillate():
    """Test that the FitzHugh-Nagumo neuron oscillates with current and rests without."""
    amplitudes = []
    for current in (0.0, 0.5):
        trajectory = FitzhughNagumoSystem(I=current).prepare().simulate(dt=0.5, until=200)
        amplitudes.append(np.ptp(trajectory.get_values('neuron.v')[trajectory.times > 100]))
    assert amplitudes[0] < 0.01
    assert amplitudes[1] > 3


def test_fitzhugh_nagumo_spiral_keeps_medium_active():
    """Test that the broken wave of the FitzHugh-Nagumo medium becomes a spiral that keeps exciting a probe."""
    system = FitzhughNagumoSystem(
        shape=(100, 100),
        w=-0.62,
        epsilon=0.02,
        I=0.0,
        solver=RungeKuttaSolver(dt=0.05),
    )
    trajectory = system.prepare().simulate(dt=5, until=400)
    potential = trajectory.get_lattice('medium.v')
    probe = potential[:, 25, 75]
    excitations = np.sum((probe[1:] > 0) & (probe[:-1] <= 0))
    assert potential[-1].max() > 1
    assert excitations >= 3
