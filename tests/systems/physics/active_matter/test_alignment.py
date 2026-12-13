"""Test the `_alignment` module of `skcomplex.systems.physics.active_matter`."""

import numpy as np

from skcomplex.core.engine.solvers import SDESolver
from skcomplex.systems.physics.active_matter import AligningActiveBrownianParticlesSystem

from .conftest import _stationary_polarization


def test_aligning_active_brownian_particles_alignment_transition() -> None:
    """Polarization stays below 0.2 at weak alignment and exceeds 0.6 at strong alignment, at one density and noise."""
    polarizations = []
    for gamma in (0.02, 1.0):
        system = AligningActiveBrownianParticlesSystem(n_particles=200, size=20.0, gamma=gamma, D_r=0.1, random_state=0)
        prepared = system.set_params(solver=SDESolver(dt=0.05)).prepare()
        trajectory = prepared.set_params(random_state=0).prepare().simulate(horizon=np.arange(201.0))
        polarizations.append(_stationary_polarization(trajectory, 100))
    low, high = polarizations
    assert low < 0.2
    assert high > 0.6
