"""Test the `_colony_optimization` module of `skcomplex.systems.biology.collective_behaviour`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.collective_behaviour import (
    AntColonyOptimizationSystem,
    ColonySearchInteraction,
    TrailSegmentElement,
)

BUILT_IN_TAU = [
    0.079464537618,
    0.025721293501,
    4.475415143894,
    4.545085253657,
    0.002007810557,
    0.00532613718,
    10.597576771394,
    6.663735773086,
    5.337516550366,
    1.678830773642,
    2.319093e-06,
    11.178628398134,
    5.305325701223,
    1.514044896158,
    5.06707662326,
    3.919086852531,
    2.62107e-07,
    4.0288415e-05,
    1.842e-09,
    0.001912099546,
    1.957087534723,
    1.842e-09,
    4.947e-09,
    0.002007806541,
    1.7826e-08,
    2.1842e-08,
    0.073195997031,
    0.000145150344,
    2.009993e-06,
    5.802456351325,
    3.217645005797,
    6.501257555493,
    1.32144e-07,
    8.630495514715,
    1.857149664165,
    9.88e-09,
    0.000187164453,
    3.976518167636,
    1.95730839138,
    0.093751503006,
    9.31e-10,
    4.846795594678,
    2.225124625783,
    3.838681768366,
    3.836058437737,
    0.285649643212,
    0.100251827593,
    0.285651473441,
    9.31e-10,
]
BUILT_IN_SHORTEST = [
    np.nan,
    1.41815588346,
    1.448567675564,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.521999010406,
    1.41815588346,
    1.41815588346,
    1.448567675564,
    1.448567675564,
    1.448567675564,
    1.506281050138,
    1.41815588346,
    1.553233505684,
    1.447216153162,
    1.41815588346,
    1.506281050138,
    1.41815588346,
    1.447216153162,
    1.448567675564,
    1.41815588346,
    1.447216153162,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
]
LOCK_IN_RHO = 0.1
LOCK_IN_ROUNDS = 30
BRIDGES = (13.09, 10.91)
DIAMOND = ((0, 1, 1.0), (1, 4, 1.0), (0, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (0, 4, 3.5))


def _shortest(interaction, is_open=None) -> float:
    """Return the length of the shortest path between the start and the target through the open segments."""
    graph = nx.Graph()
    for index, ((first, second), length) in enumerate(zip(interaction.edges, interaction.lengths, strict=True)):
        if is_open is None or is_open[index]:
            graph.add_edge(first, second, weight=length)
    return nx.shortest_path_length(graph, interaction.start, interaction.target, weight='weight')


def test_colony_finds_a_short_path_and_heals_a_disruption():
    """Test exercises 15.7 and 15.12 of Argun et al.: the ants settle near the shortest path, and again after a cut."""
    for seed in (0, 2):
        system = AntColonyOptimizationSystem(cut=50, random_state=seed).prepare().system_
        search = system.interactions[0]
        trajectory = system.set_params(random_state=seed).prepare().simulate(until=100)
        lengths = trajectory.get_values('search.shortest')
        assert lengths[49] < 1.1 * _shortest(search)
        is_open = trajectory.get_agents('roads', 100).values['passable']
        assert (is_open == 0).sum() == 2
        assert np.nanmin(lengths[80:]) < 1.2 * _shortest(search, is_open)
        assert np.nanmin(lengths[80:]) >= _shortest(search, is_open) - 1e-9


def _tau(trajectory) -> np.ndarray:
    """Return the pheromone of every segment at every frame, one row per frame."""
    return trajectory.get_values('roads.tau')


def _bridges(weights=BRIDGES) -> nx.MultiGraph:
    """Return the two bridges between `'A'` and `'B'` with the given lengths."""
    graph = nx.MultiGraph()
    for weight in weights:
        graph.add_edge('A', 'B', weight=weight)
    return graph


@pytest.mark.parametrize('lengths', [BRIDGES, BRIDGES[::-1]])
def test_search_on_parallel_segments_marks_the_shorter_one(lengths):
    """Test that a hand-built search on two parallel segments marks the shorter one, in either order."""
    search = ColonySearchInteraction(
        'search',
        segments='roads',
        edges=((0, 1), (0, 1)),
        lengths=lengths,
        start=0,
        target=1,
        ants=200,
    )
    system = System(elements=[TrailSegmentElement('roads', n_members=2)], interactions=[search])
    trajectory = system.set_params(random_state=0).prepare().simulate(until=20)
    tau = _tau(trajectory)[-1]
    short = int(np.argmin(lengths))
    assert tau[short] > 2 * tau[1 - short]
    assert trajectory.get_values('search.shortest')[-1] == pytest.approx(10.91)


def test_disrupt_keeps_a_parallel_segment_open():
    """Test that cutting one of two parallel segments leaves the other open, as the nodes stay joined."""
    search = ColonySearchInteraction('search', segments='roads', edges=((0, 1), (0, 1)), lengths=BRIDGES, target=1)
    assert search._disrupt(np.array([True, True]), [1]).tolist() == [True, False]


def test_built_in_network_keeps_its_trajectory():
    """Test that the Delaunay network keeps the trajectory recorded before the given graph with the same seed."""
    trajectory = AntColonyOptimizationSystem(n_points=20, random_state=0, until=30).prepare().simulate()
    np.testing.assert_allclose(_tau(trajectory)[-1], BUILT_IN_TAU, atol=1e-9)
    np.testing.assert_allclose(trajectory.get_values('search.shortest'), BUILT_IN_SHORTEST, atol=1e-9)


def test_given_graph_finds_its_shortest_path():
    """Test that the edges of the shortest path of a small graph hold the most pheromone, of the known length."""
    graph = nx.Graph()
    graph.add_weighted_edges_from(DIAMOND)
    system = AntColonyOptimizationSystem(graph=graph, source=0, target=4, ants=50, random_state=0, until=30)
    trajectory = system.prepare().simulate()
    tau = _tau(trajectory)
    assert tau.shape == (31, 6)
    path = [list(graph.edges()).index(edge) for edge in ((0, 1), (1, 4))]
    assert sorted(np.argsort(tau[-1])[-2:].tolist()) == sorted(path)
    assert trajectory.get_values('search.shortest').shape == (31,)
    assert trajectory.get_values('search.shortest')[-1] == pytest.approx(
        nx.shortest_path_length(graph, 0, 4, weight='weight'),
    )


def test_given_graph_takes_labels_of_any_type():
    """Test that string labels give the same run as integer labels."""
    graph = nx.Graph()
    graph.add_weighted_edges_from(DIAMOND)
    named = nx.relabel_nodes(graph, dict(enumerate('ABCDE')))
    runs = [
        AntColonyOptimizationSystem(graph=given, source=source, target=target, random_state=3, until=10)
        .prepare()
        .simulate()
        for given, source, target in ((graph, 0, 4), (named, 'A', 'E'))
    ]
    np.testing.assert_array_equal(_tau(runs[0]), _tau(runs[1]))


def _invalid_graphs() -> list:
    """Return the invalid arguments of a given graph with the parameter each error names."""
    graph = nx.Graph()
    graph.add_weighted_edges_from(DIAMOND)
    unweighted = nx.path_graph(3)
    negative = nx.Graph([(0, 1, {'weight': -1.0})])
    split = nx.Graph([(0, 1, {'weight': 1.0}), (2, 3, {'weight': 1.0})])
    return [
        ({'graph': [(0, 1)], 'source': 0, 'target': 1}, 'graph'),
        ({'graph': nx.DiGraph([(0, 1, {'weight': 1.0})]), 'source': 0, 'target': 1}, 'graph'),
        ({'graph': unweighted, 'source': 0, 'target': 2}, 'graph'),
        ({'graph': negative, 'source': 0, 'target': 1}, 'graph'),
        ({'graph': graph, 'target': 4}, 'source'),
        ({'graph': graph, 'source': 9, 'target': 4}, 'source'),
        ({'graph': graph, 'source': 0}, 'target'),
        ({'graph': graph, 'source': 0, 'target': 'Z'}, 'target'),
        ({'graph': graph, 'source': 0, 'target': 0}, 'target'),
        ({'graph': split, 'source': 0, 'target': 3}, 'target'),
        ({'source': 0}, 'source'),
        ({'target': 1}, 'target'),
    ]


@pytest.mark.parametrize(('params', 'name'), _invalid_graphs())
def test_invalid_given_graph_raises(params, name):
    """Test that an invalid graph, source, or target raises naming the system and the parameter."""
    with pytest.raises(ValidationError, match=f'{name} of the system AntColonyOptimizationSystem'):
        AntColonyOptimizationSystem(**params).prepare()


@pytest.mark.parametrize('weights', [BRIDGES, BRIDGES[::-1]])
def test_two_bridges_send_the_pheromone_to_the_short_bridge(weights):
    """Test the two-bridge experiment of 200 ants: the pheromone moves to the bridge of length 10.91."""
    system = AntColonyOptimizationSystem(graph=_bridges(weights), source='A', target='B', ants=200, random_state=0)
    trajectory = system.set_params(until=20).prepare().simulate()
    tau = _tau(trajectory)[-1]
    short = weights.index(10.91)
    assert tau[short] > 2 * tau[1 - short]
    assert trajectory.get_values('search.shortest')[-1] == pytest.approx(10.91)


@pytest.mark.slow
def test_small_colonies_lock_in_on_the_long_bridge_more_often():
    """Test that over 50 seeds, 2 ants end on the longer bridge more often than 200 ants."""

    def locked(ants: int) -> float:
        shares = []
        for seed in range(50):
            system = AntColonyOptimizationSystem(
                graph=_bridges(),
                source='A',
                target='B',
                ants=ants,
                rho=LOCK_IN_RHO,
                random_state=seed,
                until=LOCK_IN_ROUNDS,
            )
            tau = _tau(system.prepare().simulate())[-1]
            shares.append(tau[0] > tau[1])
        return float(np.mean(shares))

    small, large = locked(2), locked(200)
    assert small > large
    assert small > 0.05
