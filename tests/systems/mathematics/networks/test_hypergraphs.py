"""Test the `_hypergraphs` module of `skcomplex.systems.mathematics.networks`."""

import itertools

import networkx as nx
import numpy as np
import pytest
import xgi
from scipy.optimize import brentq

from skcomplex.core.analysis import fit_law
from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.errors import ValidationError
from skcomplex.systems.mathematics.networks import (
    GrowingSimplicialComplexSystem,
    HypergraphNodeElement,
    HypergraphRandomWalkSystem,
    RandomUniformHypergraphSystem,
)

from .conftest import _final_graph


def _transitions(hypergraph: xgi.Hypergraph) -> np.ndarray:
    """Return the size-biased transition matrix of Carletti and coworkers from the incidence matrix of a hypergraph."""
    incidence = xgi.incidence_matrix(hypergraph, sparse=False)
    sizes = incidence.sum(axis=0)
    weights = incidence @ np.diag(sizes - 1) @ incidence.T
    np.fill_diagonal(weights, 0.0)
    return weights / weights.sum(axis=1, keepdims=True)


@pytest.mark.parametrize('backend', [NumpyBackend(), NumbaBackend()], ids=['numpy', 'numba'])
def test_hypergraph_random_walk_drift_follows_the_master_equation(backend):
    """Test that the drift equals `p T - p` for the size-biased transition matrix of the incidence matrix."""
    hypergraph = xgi.fast_random_hypergraph(12, [0.2, 0.05, 0.01], seed=2)
    problem = (
        PassCompiler(backend=backend)
        .prepare(HypergraphRandomWalkSystem(hypergraph=hypergraph, random_state=0).prepare().system_)
        .apply()
        .problem_
    )
    state = problem.initial_state.copy()
    state[:] = np.random.default_rng(0).dirichlet(np.ones(state.size))
    drift = problem.states.read(problem.drift(0.0, state, problem.initial_parameters), 'nodes.p')
    probabilities = problem.states.read(state, 'nodes.p')
    expected = probabilities @ _transitions(hypergraph) - probabilities
    assert np.allclose(drift, expected, atol=1e-12)


def test_hypergraph_random_walk_settles_on_the_hyperedge_weights():
    """Test that the probability keeps its sum and settles on the weights of the hyperedges of every node."""
    system = HypergraphRandomWalkSystem(random_state=0).prepare().system_
    trajectory = system.simulate(horizon=np.arange(61.0))
    probabilities = np.asarray(trajectory.get_values('nodes.p'))
    weights = np.asarray(system.elements[0].D)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(probabilities[-1], weights / weights.sum(), atol=1e-6)


@pytest.mark.parametrize('backend', [NumpyBackend(), NumbaBackend()], ids=['numpy', 'numba'])
def test_growing_simplicial_complex_attaches_one_triangle_per_step(backend):
    """Test that 50 steps from one triangle give 51 triangles along edges, each with its age in steps."""
    trajectory = GrowingSimplicialComplexSystem(backend=backend, random_state=0).prepare().simulate(horizon=50)
    network = trajectory.get_network(-1)
    graph = network.get_graph()
    assert network.hyperedges.shape == (51, 3)
    assert (graph.number_of_nodes(), graph.number_of_edges()) == (53, 3 + 2 * 50)
    assert set(range(3, 53)) <= set(network.hyperedges.ravel().tolist())
    assert all(graph.has_edge(*pair) for row in network.hyperedges for pair in itertools.combinations(row, 2))
    ages = np.asarray(trajectory.get_values('triangles.age')[-1])
    assert sorted(ages[~np.isnan(ages)].tolist()) == list(range(51))


@pytest.mark.extra('analysis')
def test_growing_simplicial_complex_degrees_follow_preferential_attachment():
    """Test that gluing triangles along uniform edges gives a degree tail exponent near 3."""
    graph, _ = _final_graph(GrowingSimplicialComplexSystem(), 2000)
    assert graph.number_of_edges() == 3 + 2 * 2000
    degrees = np.array([degree for _, degree in graph.degree])
    fit = fit_law(degrees, kind_params={'minimum': 8, 'discrete': True, 'n_resamples': 0})
    assert abs(fit.exponent - 3) < 0.4


def test_growing_simplicial_complex_is_created_by_name():
    """Test that the system holds groups on the nodes, the edges, and the triangles of its network."""
    system = GrowingSimplicialComplexSystem().prepare().system_
    assert [element.on for element in system.elements] == [None, 'edges', 'hyperedges']
    assert all(element.space is system.space for element in system.elements)


def _edges(system: RandomUniformHypergraphSystem) -> list[list[int]]:
    """Return the hyperedges of a prepared random uniform hypergraph, each sorted, in their order."""
    hypergraph = system.system_.space.hyperedges
    return [sorted(members) for members in hypergraph.edges.members(dtype=list)]


@pytest.fixture(scope='module')
def minimal_example() -> RandomUniformHypergraphSystem:
    """Return the prepared minimal example of the issue, 6666 hyperedges of 3 of 20000 nodes."""
    return RandomUniformHypergraphSystem(n_nodes=20000, n_hyperedges=6666, size=3, random_state=0).prepare()


def test_hypergraph_node_element_holds_its_hyperdegree():
    """Test that the nodes of a hypergraph hold their hyperedge degree next to the states of network nodes."""
    nodes = HypergraphNodeElement('nodes', degree=[2.0, 2.0], hyperdegree=[1.0, 1.0], n_members=2)
    assert nodes.hyperdegree == [1.0, 1.0]
    assert nodes.degree == [2.0, 2.0]


def test_random_uniform_hypergraph_has_hyperedges_of_one_size():
    """Test that the hypergraph has every node and the given number of hyperedges of distinct nodes."""
    system = RandomUniformHypergraphSystem(n_nodes=50, n_hyperedges=20, size=4, random_state=0).prepare()
    hypergraph = system.system_.space.hyperedges
    assert hypergraph.num_nodes == 50
    assert hypergraph.num_edges == 20
    assert all(len(set(members)) == 4 for members in _edges(system))
    assert system.system_.space.graph.number_of_nodes() == 50


def test_random_uniform_hypergraph_draw_is_reproducible():
    """Test that the same seed draws the same hyperedges in the same order."""
    first = RandomUniformHypergraphSystem(n_nodes=30, n_hyperedges=15, random_state=7).prepare()
    second = RandomUniformHypergraphSystem(n_nodes=30, n_hyperedges=15, random_state=7).prepare()
    assert _edges(first) == _edges(second)


def test_random_uniform_hypergraph_nodes_hold_the_projection():
    """Test that the nodes hold the degree and clustering of the projection and their hyperedge degree."""
    system = RandomUniformHypergraphSystem(n_nodes=40, n_hyperedges=30, size=3, random_state=1).prepare()
    graph = system.system_.space.graph
    nodes = system.system_.elements[0]
    hyperdegree = np.zeros(40)
    for members in _edges(system):
        hyperdegree[members] += 1
        assert all(graph.has_edge(a, b) for a, b in itertools.combinations(members, 2))
    assert np.asarray(nodes.hyperdegree).tolist() == hyperdegree.tolist()
    assert np.asarray(nodes.degree).tolist() == [graph.degree(node) for node in range(40)]
    clustering = nx.clustering(graph)
    assert np.asarray(nodes.clustering).tolist() == [clustering[node] for node in range(40)]


@pytest.mark.parametrize(
    ('params', 'name'),
    [({'size': 1}, 'size'), ({'n_nodes': 5, 'size': 6}, 'size'), ({'n_hyperedges': -1}, 'n_hyperedges')],
)
def test_random_uniform_hypergraph_checks_its_size(params, name):
    """Test that a size below 2 or above the number of nodes and a negative count raise naming the parameter."""
    with pytest.raises(ValidationError, match=f'{name} of the system RandomUniformHypergraphSystem'):
        RandomUniformHypergraphSystem(**params).prepare()


def test_random_uniform_hypergraph_minimal_example_has_mean_degree_two(minimal_example):
    """Test that 6666 hyperedges of 3 of 20000 nodes give a projection of mean degree about 2."""
    graph = minimal_example.system_.space.graph
    assert 2 * graph.number_of_edges() / graph.number_of_nodes() == pytest.approx(2, abs=0.05)


def test_random_uniform_hypergraph_clustering_follows_the_hyperedge_degree(minimal_example):
    """Test the local clustering `1/(2h - 1)` of nodes in `h` hyperedges and the transitivity `1/(1 + 2c)`."""
    nodes = minimal_example.system_.elements[0]
    hyperdegree, clustering = np.asarray(nodes.hyperdegree), np.asarray(nodes.clustering)
    for h in (1, 2, 3):
        assert clustering[hyperdegree == h].mean() == pytest.approx(1 / (2 * h - 1), abs=0.02)
    c = 3 * 6666 / 20000
    assert nx.transitivity(minimal_example.system_.space.graph) == pytest.approx(1 / (1 + 2 * c), abs=0.02)


def test_random_uniform_hypergraph_giant_component_follows_the_branching_process(minimal_example):
    """Test that the giant component of the projection holds the share `1 - u`, `u = exp(-c (1 - u^2))`."""
    c = 3 * 6666 / 20000
    u = brentq(lambda u: u - np.exp(-c * (1 - u**2)), 0.0, 1 - 1e-9)
    graph = minimal_example.system_.space.graph
    giant = max(len(component) for component in nx.connected_components(graph)) / graph.number_of_nodes()
    assert giant == pytest.approx(1 - u, abs=0.02)


def test_random_uniform_hypergraph_feeds_the_random_walk():
    """Test that the drawn hypergraph prepares a random walk on the same nodes and hyperedges."""
    system = RandomUniformHypergraphSystem(n_nodes=20, n_hyperedges=12, size=3, random_state=2).prepare()
    hypergraph = system.system_.space.hyperedges
    walk = HypergraphRandomWalkSystem(hypergraph=hypergraph, random_state=0).prepare()
    space = walk.system_.elements[0].space.prepare()
    assert space.size_ == 20
    assert [sorted(edge) for edge in space.hyperedges_] == _edges(system)
