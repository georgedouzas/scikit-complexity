"""Test the `_phase_rotation` module of `skcomplex.systems.physics.common.oscillators`."""

import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.systems import System
from skcomplex.systems.physics.common.oscillators import PhaseRotationInteraction

from .....conftest import _horizon


def test_phase_turns_at_the_natural_frequency():
    """Test that a free phase grows linearly at its natural frequency."""
    clock = Element('clock', values={'theta': 0.5})
    system = System(elements=[clock], interactions=[PhaseRotationInteraction('rotation', target='clock', omega=-1.5)])
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.5))
    assert trajectory.get_values('clock.theta')[-1] == pytest.approx(0.5 - 3.0)


def test_every_member_turns_at_its_own_frequency():
    """Test that the phases of a group turn at the frequencies of their members."""
    clocks = Element('clocks', values={'theta': [0.0, 1.0]}, n_members=2)
    rotation = PhaseRotationInteraction('rotation', target='clocks', omega=[2.0, -1.0])
    system = System(elements=[clocks], interactions=[rotation])
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.5))
    assert trajectory.get_values('clocks.theta')[-1] == pytest.approx([2.0, 0.0])


def test_the_frequencies_follow_set_params():
    """Test that the natural frequencies are one parameter of the rotation that `set_params` moves."""
    clocks = Element('clocks', values={'theta': [0.0, 0.0]}, n_members=2)
    system = System(elements=[clocks], interactions=[PhaseRotationInteraction('rotation', target='clocks')])
    system.set_params(rotation__omega=[0.5, 1.5])
    phases = system.prepare().simulate(horizon=_horizon(1, 0.5)).get_values('clocks.theta')[-1]
    assert phases == pytest.approx([0.5, 1.5])
