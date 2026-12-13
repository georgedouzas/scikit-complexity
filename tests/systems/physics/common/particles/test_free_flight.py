"""Test the `_free_flight` module of `skcomplex.systems.physics.common.particles`."""

import numpy as np

from skcomplex.core.components.elements import Element
from skcomplex.core.systems import System
from skcomplex.systems.physics.common.particles import FreeFlightInteraction

from .....conftest import _horizon


def test_free_flight_moves_a_particle_along_a_straight_line():
    """Test that a free particle moves as `x = x0 + vx t` and `y = y0 + vy t`."""
    particle = Element('particle', values={'x': 1.0, 'y': -1.0, 'vx': 0.5, 'vy': 2.0})
    flight = FreeFlightInteraction('flight', target='particle')
    system = System(elements=[particle], interactions=[flight]).prepare()
    trajectory = system.simulate(horizon=_horizon(2, 0.5))
    np.testing.assert_allclose(trajectory.get_values('particle.x'), 1.0 + 0.5 * trajectory.times, rtol=1e-6)
    np.testing.assert_allclose(trajectory.get_values('particle.y'), -1.0 + 2.0 * trajectory.times, rtol=1e-6)
