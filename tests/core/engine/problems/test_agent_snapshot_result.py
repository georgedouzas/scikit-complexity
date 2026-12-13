"""Test the `_agent_snapshot_result` module of `skcomplex.core.engine.problems`."""

import dataclasses

import numpy as np
import pytest

from skcomplex.core.engine.problems import AgentSnapshotResult
from skcomplex.systems.economics.econophysics import BoltzmannWealthSystem


def test_agent_snapshot_holds_its_agents_without_a_space():
    """Test that a snapshot keeps the ids and values of its agents and has no places or roles by default."""
    snapshot = AgentSnapshotResult(np.array([1, 2]), {'wealth': np.array([1.0, 0.0])})
    assert (snapshot.locations, dict(snapshot.roles)) == (None, {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.locations = np.zeros(2)


def test_trajectory_returns_an_agent_snapshot_result():
    """Test that the agents of a run of traders are a result with one id per trader."""
    trajectory = BoltzmannWealthSystem(n_agents=5).prepare().simulate(horizon=1)
    snapshot = trajectory.get_agents('traders', 1)
    assert isinstance(snapshot, AgentSnapshotResult)
    assert snapshot.ids.tolist() == [1, 2, 3, 4, 5]
