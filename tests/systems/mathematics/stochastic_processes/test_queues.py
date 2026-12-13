"""Test the `_queues` module of `skcomplex.systems.mathematics.stochastic_processes`."""

import numpy as np

from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.systems.mathematics.stochastic_processes import BirthDeathQueueSystem

from ....conftest import _horizon


def test_birth_death_queue_stationary_distribution():
    """Test that an M/M/1 queue of load 1/2 occupies n customers a fraction (1 - rho) rho^n of the time."""
    rho = 0.5
    system = BirthDeathQueueSystem(n_queues=200, arrival_rate=rho, service_rate=1.0).prepare().system_
    trajectory = (
        system.set_params(backend=NumbaBackend())
        .set_params(random_state=0)
        .prepare()
        .simulate(horizon=_horizon(2000, 0.5))
    )
    lengths = trajectory.get_values('queues.n')[100:]
    occupation = np.array([np.mean(lengths == n) for n in range(6)])
    assert np.all(np.abs(occupation - (1 - rho) * rho ** np.arange(6)) < 0.01)
