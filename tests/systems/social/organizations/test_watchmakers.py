"""Test the `_watchmakers` module of `skcomplex.systems.social.organizations`."""

import numpy as np
import pytest

from skcomplex.systems.social.organizations import WatchmakersSystem

from ..conftest import _run, _values


def test_hora_finishes_watches_at_the_expected_rate_and_tempus_none():
    """Test that Hora finishes a watch every `111 ((1 - p)^-10 - 1) / p` steps on average and Tempus finishes none."""
    trajectory = _run(WatchmakersSystem(), 20000)
    finished = _values(trajectory, 'watchmakers', 'watches')
    expected = 20000 / (111 * (0.99**-10 - 1) / 0.01)
    assert finished[0] == pytest.approx(expected, rel=0.25)
    assert finished[1] == 0.0


def test_watchmakers_without_interruptions_finish_in_their_number_of_actions():
    """Test that without interruptions Tempus takes 1000 actions per watch and Hora 1110."""
    trajectory = _run(WatchmakersSystem(interruption=0.0), 5550)
    np.testing.assert_array_equal(_values(trajectory, 'watchmakers', 'watches'), [5.0, 5.0])


def test_assembly_holds_the_tasks_of_every_watchmaker():
    """Test that the assembly holds one task size per watchmaker, and a smaller one finishes watches faster."""
    system = WatchmakersSystem(interruption=0.0).prepare().system_
    assert np.asarray(system.get_params()['assembly__task_size']).tolist() == [10.0, 1000.0]
    trajectory = _run(system.set_params(assembly__task_size=[10.0, 500.0]), 1000)
    np.testing.assert_array_equal(_values(trajectory, 'watchmakers', 'watches'), [0.0, 2.0])
