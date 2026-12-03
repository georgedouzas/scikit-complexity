"""Test the `_queues` module of `skcomplex.systems.social.organizations`."""

import numpy as np
import pytest

from skcomplex.systems.social.organizations import (
    PriorityQueuesSystem,
)

from ..conftest import _run


def _waits(trajectory, frames):
    """Return the waiting times of the tasks executed in a run of the priority queue."""
    waits = []
    for frame in range(1, frames + 1):
        values = trajectory.get_agents('tasks', frame).values
        waits += values['wait'][values['age'] == 0].tolist()
    return np.array(waits)


def test_priority_queue_waits():
    """Test that random execution gives a mean wait of two for two tasks, and greedy execution gives long waits."""
    random = _waits(_run(PriorityQueuesSystem(greed=0.0, random_state=0), 2000), 2000)
    assert random.mean() == pytest.approx(2.0, rel=0.1)
    greedy = _waits(_run(PriorityQueuesSystem(random_state=0), 2000), 2000)
    assert np.median(greedy) == 1
    assert greedy.max() > 100


def test_priority_queue_reports_every_wait():
    """Test that the execution reports the wait of every executed task as a series of the trajectory."""
    trajectory = _run(PriorityQueuesSystem(random_state=0), 500)
    np.testing.assert_array_equal(trajectory.get_values('execution.wait')[1:], _waits(trajectory, 500))


def test_priority_queue_execution_holds_the_greed():
    """Test that the execution holds the greed, and random execution after `set_params` gives a mean wait of two."""
    system = PriorityQueuesSystem(random_state=0).prepare().system_
    assert system.get_params()['execution__greed'] == 0.99999
    random = _waits(_run(system.set_params(execution__greed=0.0), 2000), 2000)
    assert random.mean() == pytest.approx(2.0, rel=0.1)
