"""Test the `_inertia` module of `skcomplex.systems.physics.common.particles`."""

import numpy as np

from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.systems import System
from skcomplex.systems.general.elements import PointElement
from skcomplex.systems.physics.common.particles import (
    InertiaInteraction,
    LinearDragInteraction,
    RestoringForceInteraction,
)

from .....conftest import _horizon


def _springs(mass):
    """Return balls on springs whose masses one inertia holds."""
    return System(
        elements=[PointElement('balls', x=1.0, n_members=3)],
        interactions=[
            InertiaInteraction('inertia', target='balls', mass=mass),
            RestoringForceInteraction('spring', target='balls', k=1.0),
            LinearDragInteraction('air', target='balls', gamma=0.0),
        ],
        solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
    )


def test_every_member_oscillates_at_the_frequency_of_its_own_mass():
    """Test that a ball of mass `m` on a unit spring oscillates as `cos(t / sqrt(m))`."""
    trajectory = _springs([1.0, 4.0, 9.0]).prepare().simulate(horizon=_horizon(3, 0.5))
    expected = np.cos(trajectory.times[:, None] / np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(trajectory.get_values('balls.x'), expected, atol=1e-6)


def test_the_mass_lives_once_and_every_force_follows_set_params():
    """Test that the masses are one parameter of the inertia that every force reads after `set_params`."""
    system = _springs(1.0)
    assert [name for name in system.get_params() if name.endswith('mass')] == ['inertia__mass']
    system.set_params(inertia__mass=[4.0, 4.0, 4.0])
    trajectory = system.prepare().simulate(horizon=_horizon(3, 0.5))
    np.testing.assert_allclose(trajectory.get_values('balls.x')[:, 0], np.cos(trajectory.times / 2.0), atol=1e-6)
