"""Test the `_evacuation` module of `skcomplex.systems.social.crowds`."""

import numpy as np
import pytest

from skcomplex.core.engine.solvers import KineticSolver
from skcomplex.systems.social.crowds import EvacuationSystem

from ....conftest import _horizon


def test_evacuation_empties_the_building():
    """Test that the evacuated fraction grows monotonically to the whole crowd and the density is kept."""
    trajectory = EvacuationSystem().prepare().simulate(horizon=_horizon(40, 2))
    evacuated = trajectory.get_values('evacuated')
    assert evacuated[0] == 0.0
    assert np.all(np.diff(evacuated) >= -1e-12)
    assert evacuated[-1] > 0.99
    np.testing.assert_allclose(np.asarray(trajectory.get_values('crowd.x')).sum(axis=1), 1.0, rtol=1e-9)


@pytest.mark.slow
def test_evacuation_runs_with_particles():
    """Test that the particle solver evacuates the building like the gain and loss equations."""
    equations = EvacuationSystem().prepare().simulate(horizon=_horizon(6, 3))
    particles = EvacuationSystem(solver=KineticSolver(n=20_000, dt=0.01)).prepare().simulate(horizon=_horizon(6, 3))
    np.testing.assert_allclose(particles.get_values('evacuated'), equations.get_values('evacuated'), atol=0.03)
