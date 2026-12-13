"""Test the `_network_snapshot_result` module of `skcomplex.core.engine.problems`."""

import dataclasses

import numpy as np
import pytest

from skcomplex.core.engine.problems import NetworkSnapshotResult
from skcomplex.systems.mathematics.networks import ExplosivePercolationSystem


def test_network_snapshot_builds_the_graph_of_its_edges():
    """Test that a snapshot holds its nodes and edges and builds their graph."""
    snapshot = NetworkSnapshotResult(np.arange(3), np.array([0, 1]), np.array([1, 2]), np.array([0, 1]))
    assert sorted(snapshot.get_graph().edges()) == [(0, 1), (1, 2)]
    assert snapshot.hyperedges is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.hyperedges = np.array([[0, 1, 2]])


def test_trajectory_returns_a_network_snapshot_result():
    """Test that the network of a run of a growing network is a result with the edges added so far."""
    trajectory = ExplosivePercolationSystem(n_nodes=20, random_state=0).prepare().simulate(horizon=5)
    snapshot = trajectory.get_network(-1)
    assert isinstance(snapshot, NetworkSnapshotResult)
    assert len(snapshot.sources) == len(snapshot.targets) == 5
