"""Test the `_regulation` module of `skcomplex.systems.engineering.control`."""

import numpy as np
import pytest

from skcomplex.core.analysis import linearization
from skcomplex.core.components.elements import Element
from skcomplex.core.systems import System
from skcomplex.systems.engineering.control import (
    CartPendulumInteraction,
    DrivenOscillatorInteraction,
    LqrOscillatorSystem,
    PidInvertedPendulumSystem,
)

from ....conftest import _horizon


def test_pid_inverted_pendulum_returns_upright():
    """Test that the PID controller brings the pendulum from a tilt of 0.1 to within 0.01 of upright within 5 s."""
    trajectory = PidInvertedPendulumSystem().prepare().simulate(horizon=np.arange(101) * 0.05)
    assert trajectory.get_values('cart.theta')[0] == pytest.approx(0.1)
    late = trajectory.times >= 2.0
    assert np.all(np.abs(trajectory.get_values('cart.theta')[late]) < 0.01)
    assert np.all(np.abs(trajectory.get_values('tilt')) <= 0.1 + 1e-12)


def test_lqr_oscillator_comes_to_rest():
    """Test that the regulated oscillator loses its energy, unlike the free oscillator, which keeps it."""
    trajectory = LqrOscillatorSystem().prepare().simulate(horizon=np.arange(201) * 0.05)
    assert trajectory.get_values('energy')[0] == pytest.approx(0.5)
    assert trajectory.get_values('energy')[-1] < 1e-4
    free = LqrOscillatorSystem(r=1e6).prepare().simulate(horizon=np.arange(201) * 0.05)
    assert free.get_values('energy')[-1] > 0.4


def test_lqr_oscillator_is_controllable():
    """Test that the oscillator with its force as control is controllable."""
    motion = DrivenOscillatorInteraction('motion', target='oscillator')
    plant = System(elements=list(LqrOscillatorSystem().prepare().system_.elements), interactions=[motion])
    assert linearization(plant, controls=['oscillator.force']).controllability == 2


def test_pendulum_without_control_falls():
    """Test that the pendulum without its controller falls away from upright."""
    cart = Element('cart', values={'x': 0.0, 'theta': 0.1, 'force': 0.0})
    system = System(elements=[cart], interactions=[CartPendulumInteraction('motion', target='cart')])
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.1))
    assert trajectory.get_values('cart.theta')[-1] > 0.5


def test_regulated_plants_hold_their_parameters_on_the_motion():
    """Test that the motions hold the length of the rod and the frequency, read by the energy after `set_params`."""
    pendulum = PidInvertedPendulumSystem().prepare().system_
    assert pendulum.get_params()['motion__l'] == 0.5
    oscillator = LqrOscillatorSystem(r=1e6).prepare().system_
    assert oscillator.get_params()['motion__omega'] == 1.0
    energy = oscillator.set_params(motion__omega=2.0).prepare().simulate(horizon=0.0).get_values('energy')[0]
    assert energy == pytest.approx(2.0)
