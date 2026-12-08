"""Test the `_colony_optimization` module of `skcomplex.systems.biology.collective_behaviour`."""

import networkx as nx
import numpy as np
import pytest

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
BRIDGES = (13.09, 10.91)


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
