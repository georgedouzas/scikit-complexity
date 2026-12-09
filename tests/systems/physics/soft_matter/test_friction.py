"""Test the `_friction` module of `skcomplex.systems.physics.soft_matter`."""

import numpy as np

from skcomplex.core.engine.solvers import SDESolver
from skcomplex.systems.physics.soft_matter import ShakenSpringBlockSystem

from ....conftest import _horizon


def _elongation_statistics(positions):
    """Return the energy per spring and the correlation length of the elongations of blocked chains."""
    elongations = np.diff(positions, axis=1)
    correlations = np.array(
        [np.mean(elongations[:, : elongations.shape[1] - shift] * elongations[:, shift:]) for shift in range(30)],
    )
    correlations /= correlations[0]
    positive = correlations[: np.argmax(correlations < 0)] if np.any(correlations < 0) else correlations
    return np.mean(elongations**2 / 2), positive.sum()


def test_shaken_spring_block_blocked_configurations():
    """Test that every cycle ends blocked and that stronger shaking gives more energy and longer correlations."""
    statistics = []
    for amplitude, relax_time in ((1.0, 10.0), (3.0, 38.0)):
        period = 2.0 + relax_time
        system = ShakenSpringBlockSystem(
            n_blocks=50,
            amplitude=amplitude,
            relax_time=relax_time,
            solver=SDESolver(dt=0.01),
            random_state=0,
        )
        trajectory = system.prepare().simulate(horizon=np.arange(0.0, 12 * period + period / 2, period))
        positions, velocities = trajectory.get_values('chain.x')[1:], trajectory.get_values('chain.v')[1:]
        assert np.all(np.abs(velocities) <= 0.02)
        assert np.all(np.abs(np.diff(positions, n=2, axis=1)) < 1.0)
        statistics.append(_elongation_statistics(positions))
    (weak_energy, weak_length), (strong_energy, strong_length) = statistics
    assert strong_energy > 2 * weak_energy
    assert strong_length > 2 * weak_length


def test_shaken_spring_block_independent_anchored_blocks():
    """Test that independent blocks held by springs stop inside the blocked interval |x| < mu_s / anchor."""
    system = ShakenSpringBlockSystem(n_blocks=100, k=0.0, anchor=2.0, amplitude=2.0, relax_time=20.0, random_state=0)
    system.set_params(solver=SDESolver(dt=0.01))
    trajectory = system.prepare().simulate(horizon=_horizon(110, 22))
    positions = trajectory.get_values('chain.x')[1:]
    assert np.all(np.abs(positions) < 0.5)
    assert np.abs(positions).max() > 0.3
