"""Test the `_network_snapshot_result` module of `skcomplex.engine.problems`."""

import dataclasses
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, UpdateTerm
from skcomplex.components.laws.utils import components
from skcomplex.components.spaces import NetworkSpace
from skcomplex.engine.problems import NetworkSnapshotResult
from skcomplex.systems import System


def _get_product(node: SimpleNamespace) -> object:
    """Return the product of the sizes of the components a candidate edge joins."""
    return node.cluster_size * node.source.cluster_size


def _size_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the size of the component of every node."""
    return [DynamicLaw(target=s.target.cluster_size, update=components(1, kind='size'))]


def _percolation(n_nodes: int, random_state: int) -> System:
    """Return a network of isolated nodes that adds one edge a step by the product rule of two candidates."""
    space = NetworkSpace(nx.empty_graph(n_nodes))
    linking = UpdateTerm(None, 1, request='add-edge', request_params={'candidates': 2, 'score': _get_product})
    return System(
        elements=[
            Element('nodes', values={'cluster_size': 1.0}, space=space),
            Element('links', space=space, on='edges'),
        ],
        interactions=[
            Interaction('size', roles={'target': 'nodes'}, laws=_size_laws),
            Interaction('linking', laws=[linking]),
        ],
        space=space,
        random_state=random_state,
    )


def test_network_snapshot_builds_the_graph_of_its_edges():
    """Test that a snapshot holds its nodes and edges and builds their graph."""
    snapshot = NetworkSnapshotResult(np.arange(3), np.array([0, 1]), np.array([1, 2]), np.array([0, 1]))
    assert sorted(snapshot.get_graph().edges()) == [(0, 1), (1, 2)]
    assert snapshot.hyperedges is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.hyperedges = np.array([[0, 1, 2]])


def test_trajectory_returns_a_network_snapshot_result():
    """Test that the network of a run of a growing network is a result with the edges added so far."""
    trajectory = _percolation(20, 0).prepare().simulate(horizon=5)
    snapshot = trajectory.get_network(-1)
    assert isinstance(snapshot, NetworkSnapshotResult)
    assert len(snapshot.sources) == len(snapshot.targets) == 5
