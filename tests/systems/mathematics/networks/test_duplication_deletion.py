"""Test the `_duplication_deletion` module of `skcomplex.systems.mathematics.networks`."""

import numpy as np
import pytest

from skcomplex.systems.mathematics.networks import DuplicationDeletionSystem


def test_duplication_deletion_settles_at_the_connectance_of_jensen():
    """Test that the mean connectance of the steady state is Eq.

    8.84 of Jensen and that the size stays fixed.
    """
    n_nodes, inherit, parent, new = 100, 0.5, 0.5, 0.01
    system = DuplicationDeletionSystem(n_nodes=n_nodes, inherit=inherit, parent=parent, new=new, random_state=0)
    trajectory = system.prepare().simulate(horizon=4000)
    frames = range(2000, 4001, 10)
    connectance = [len(trajectory.get_network(frame).sources) / (n_nodes * (n_nodes - 1) / 2) for frame in frames]
    expected = (new * (n_nodes - 2) + parent) / (n_nodes - 1 + (new - inherit) * (n_nodes - 2))
    assert {len(trajectory.get_network(frame).nodes) for frame in frames} == {n_nodes}
    assert np.mean(connectance) == pytest.approx(expected, rel=0.15)


def test_duplication_deletion_holds_the_kill_on_the_death():
    """Test that the deletion probability is a parameter of the death, so no node leaves when it is set to 0."""
    built = DuplicationDeletionSystem(n_nodes=20, kill=0.5, random_state=0).prepare().system_
    assert built.get_params()['death__kill'] == 0.5
    trajectory = built.set_params(death__kill=0.0).prepare().simulate(horizon=10)
    assert len(trajectory.get_network(-1).nodes) == 30
