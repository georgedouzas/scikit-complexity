"""Test the `_agent_snapshot_result` module of `skcomplex.engine.problems`."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import transfer
from skcomplex.engine.problems import AgentSnapshotResult
from skcomplex.systems import System


def _give(system: SimpleNamespace) -> None:
    """Let every trader with wealth give one unit to a random trader."""
    traders = list(system.get_agents('target'))
    for giver in traders:
        receiver = traders[int(system.random_state.integers(len(traders)))]
        if giver.wealth > 0:
            transfer(giver, receiver, 1.0, 'wealth')


def _gift_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rule of the gifts between the traders."""
    return [DynamicLaw(target=s, update=_give)]


def _traders(n_agents: int) -> System:
    """Return the traders `traders`, each starting with one unit, who give units to each other."""
    return System(
        elements=[Element('traders', values={'wealth': 1.0}, n_members=n_agents)],
        interactions=[Interaction('gifts', roles={'target': 'traders'}, laws=_gift_laws)],
        random_state=0,
    )


def test_agent_snapshot_holds_its_agents_without_a_space():
    """Test that a snapshot keeps the ids and values of its agents and has no places or roles by default."""
    snapshot = AgentSnapshotResult(np.array([1, 2]), {'wealth': np.array([1.0, 0.0])})
    assert (snapshot.locations, dict(snapshot.roles)) == (None, {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.locations = np.zeros(2)


def test_trajectory_returns_an_agent_snapshot_result():
    """Test that the agents of a run of traders are a result with one id per trader."""
    trajectory = _traders(5).prepare().simulate(horizon=1)
    snapshot = trajectory.get_agents('traders', 1)
    assert isinstance(snapshot, AgentSnapshotResult)
    assert snapshot.ids.tolist() == [1, 2, 3, 4, 5]
