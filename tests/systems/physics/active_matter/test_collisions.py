"""Test the `_collisions` module of `skcomplex.systems.physics.active_matter`."""

import numpy as np

from skcomplex.systems.physics.active_matter import BinaryCollisionFlockingSystem

from .conftest import _stationary_polarization


def test_binary_collision_flocking_orders_below_noise_threshold() -> None:
    """Particles flock at low noise and stay disordered above the largest threshold noise of about 0.90."""
    polarizations = []
    for sigma in (0.2, 1.0):
        system = BinaryCollisionFlockingSystem(n_particles=400, size=20.0, sigma=sigma, random_state=0)
        trajectory = system.prepare().simulate(horizon=np.arange(201.0))
        polarizations.append(_stationary_polarization(trajectory, 100))
    ordered, disordered = polarizations
    assert ordered > 0.6
    assert disordered < 0.2
