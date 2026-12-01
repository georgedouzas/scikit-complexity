"""Test the `_processes` module of `skcomplex.systems.mathematics.networks`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.mathematics.networks import (
    NetworkDiffusionSystem,
    NetworkRandomWalkSystem,
    PagerankSystem,
)

from ..conftest import _run


def test_network_random_walk_visits_nodes_in_proportion_to_degree():
    """Test that random walkers occupy the nodes of a connected graph in proportion to their degrees."""
    graph = nx.karate_club_graph()
    trajectory = _run(NetworkRandomWalkSystem(graph=graph, n_walkers=200, random_state=0), 100)
    nodes = np.concatenate([trajectory.get_agents('walkers', frame).locations for frame in range(20, 101)])
    visits = np.bincount(np.ravel(nodes).astype(int), minlength=graph.number_of_nodes())
    degrees = np.array([degree for _, degree in graph.degree()])
    assert np.corrcoef(visits, degrees)[0, 1] > 0.95


def test_network_walkers_start_together_at_the_start_node():
    """Test that walkers started at node 3 of a cycle sit there in the first frame and at 2 or 4 in the second."""
    trajectory = (
        NetworkRandomWalkSystem(graph=nx.cycle_graph(10), n_walkers=5, start=3, random_state=0)
        .prepare()
        .simulate(until=1)
    )
    nodes = trajectory.get_values('walkers.node')
    assert nodes[0].tolist() == [3] * 5
    assert set(nodes[1].tolist()) <= {2, 4}


def test_network_walkers_start_at_their_own_nodes_or_at_drawn_ones():
    """Test that a sequence of start nodes places one walker each, and that drawn nodes follow the seed."""
    graph = nx.cycle_graph(10)
    given = (
        NetworkRandomWalkSystem(graph=graph, n_walkers=3, start=[1, 5, 7], random_state=0).prepare().simulate(until=0)
    )
    first = NetworkRandomWalkSystem(graph=graph, n_walkers=20, random_state=1).prepare().simulate(until=0)
    again = NetworkRandomWalkSystem(graph=graph, n_walkers=20, random_state=1).prepare().simulate(until=0)
    assert given.get_values('walkers.node')[0].tolist() == [1, 5, 7]
    assert first.get_values('walkers.node')[0].tolist() == again.get_values('walkers.node')[0].tolist()
    assert len(set(first.get_values('walkers.node')[0].tolist())) > 1


def test_network_walkers_take_their_nodes_from_the_initial_state():
    """Test that `initial_state` places the walkers at the nodes it names."""
    system = NetworkRandomWalkSystem(graph=nx.cycle_graph(10), n_walkers=5, random_state=0).prepare()
    trajectory = system.simulate(until=1, initial_state={'walkers.node': [0, 0, 1, 1, 2]})
    assert trajectory.get_agents('walkers', 0).locations.tolist() == [0, 0, 1, 1, 2]


def test_network_walkers_refuse_start_nodes_of_the_wrong_length():
    """Test that a sequence of start nodes needs one node per walker."""
    with pytest.raises(ValidationError, match='2 nodes, but there are 5 walkers'):
        NetworkRandomWalkSystem(graph=nx.cycle_graph(10), n_walkers=5, start=[0, 1], random_state=0).prepare()


def test_network_master_equation_tends_to_the_stationary_law_of_the_karate_club():
    """Test that `p(t + 1) = p(t) P` from node 0 stays normalized and ends within `1e-6` of `k_i / 2 L`."""
    graph = nx.karate_club_graph()
    system = NetworkRandomWalkSystem(graph=graph, mode='master', start=0, random_state=0).prepare()
    ranks = system.simulate(until=500).get_values('nodes.rank')
    degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
    assert ranks[0].tolist() == [1.0] + [0.0] * 33
    np.testing.assert_allclose(ranks.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(ranks[-1], degrees / degrees.sum(), atol=1e-6)


@pytest.mark.parametrize('graph', [nx.DiGraph([(0, 1), (1, 0)]), nx.empty_graph(3)])
def test_network_master_equation_refuses_graphs_without_a_stochastic_walk(graph):
    """Test that a directed graph or a graph with an isolated node raises an error in the master equation."""
    with pytest.raises(ValidationError, match='undirected graph without isolated nodes'):
        NetworkRandomWalkSystem(graph=graph, mode='master', random_state=0).prepare()


def test_network_random_walk_rejects_an_unknown_mode():
    """Test that an unknown mode raises an error that lists the modes."""
    with pytest.raises(ValidationError, match='walkers, master'):
        NetworkRandomWalkSystem(mode='fokker-planck', random_state=0).prepare()


def test_network_diffusion_conserves_mass_and_equalizes():
    """Test that diffusion on a connected network conserves the total and tends to the uniform content."""
    contents = _run(NetworkDiffusionSystem(), 40, dt=1.0).get_values('nodes.u')
    np.testing.assert_allclose(contents.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(contents[-1], 1 / 34, atol=1e-4)


def test_pagerank_matches_networkx():
    """Test that the PageRank iteration converges to the PageRank computed by NetworkX."""
    graph = nx.les_miserables_graph()
    ranks = _run(PagerankSystem(graph=graph, damping=0.85), 200).get_values('pages.rank')[-1]
    expected = nx.pagerank(graph, alpha=0.85, weight=None, tol=1e-14, max_iter=1000)
    np.testing.assert_allclose(ranks, [expected[node] for node in graph.nodes], atol=1e-8)
