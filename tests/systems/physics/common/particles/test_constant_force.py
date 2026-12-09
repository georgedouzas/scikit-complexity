"""Test the `_constant_force` module of `skcomplex.systems.physics.common.particles`."""

import numpy as np

from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.systems import System
from skcomplex.systems.general.elements import PointElement
from skcomplex.systems.physics.common.particles import ConstantForceInteraction, InertiaInteraction

from .....conftest import _horizon


def test_particle_constant_acceleration():
    """Test that a constant force displaces a particle by `F * t**2 / (2 * m)`."""
    system = System(
        elements=[PointElement('p', x=[0.0, 0.0, 0.0])],
        interactions=[
            InertiaInteraction('inertia', target='p', mass=2.0),
            ConstantForceInteraction('push', target='p', F=[4.0, 0.0, -2.0]),
        ],
        space=ContinuousSpace(n_dim=3),
    )
    position = system.prepare().simulate(horizon=_horizon(2, 0.5)).get_values('p.x')[-1]
    assert np.allclose(position, [4.0, 0.0, -2.0])


def test_a_number_pushes_every_component():
    """Test that a force given as a number pushes every component of the position."""
    system = System(
        elements=[PointElement('p', x=[0.0, 0.0])],
        interactions=[InertiaInteraction('inertia', target='p'), ConstantForceInteraction('push', target='p', F=1.0)],
        space=ContinuousSpace(n_dim=2),
    )
    assert np.allclose(system.prepare().simulate(horizon=np.arange(3.0)).get_values('p.x')[-1], [2.0, 2.0])
