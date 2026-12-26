"""Test the `topology_kernel` module."""

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import JumpTerm, UpdateTerm
from skcomplex.components.spaces import NetworkSpace
from skcomplex.engine.problems._topology_kernel import TopologyKernel, _TopologyRequest
from skcomplex.errors import ValidationError
from skcomplex.systems import System


def test_topology_kernel_get_independent():
    """Test `TopologyKernel._get_independent` on a small case."""
    weights, allowed = np.array([1.0, 0.0, 2.0, 1.0]), np.array([True, True, True, False])
    assert TopologyKernel._get_independent(weights, allowed, np.random.default_rng(0)) == [0, 2]


def test_topology_kernel_changes_edges():
    """Test `TopologyKernel._changes_edges` on a small case."""
    rewire, removal = (
        _TopologyRequest._get_request_of(UpdateTerm(None, 1, request='rewire')),
        _TopologyRequest._get_request_of(UpdateTerm(None, 1, request='remove-node')),
    )
    assert (TopologyKernel._changes_edges(rewire), TopologyKernel._changes_edges(removal)) == (True, False)


def _grown_graph(closing: float, until: int = 30) -> nx.Graph:
    """Return the last graph of a complete seed on four nodes that grows by new nodes with further edges."""
    space = NetworkSpace(nx.complete_graph(4))
    nodes = Element('nodes', values={'age': 0.0}, space=space)
    links = Element('links', space=space, on='edges')
    request = {'further': 2, 'closing': closing}
    growth = Interaction('growth', laws=[UpdateTerm(None, 1, request='add-node', request_params=request)])
    system = System('system', elements=[nodes, links], interactions=[growth], space=space, random_state=0)
    return system.prepare().simulate(horizon=until).get_network(-1).get_graph()


@pytest.mark.parametrize('closing', [0.0, 1.0])
def test_topology_kernel_adds_further_edges_in_the_step_a_node_joins(closing):
    """Test that a new node holds its first and further edges in the frame after it joins."""
    graph = _grown_graph(closing)
    assert graph.number_of_nodes() == 34
    assert all(graph.degree(node) >= 3 for node in range(4, 34))


def test_topology_kernel_closes_triangles_with_the_neighbours_of_the_first_contact():
    """Test that further edges that always close triangles join neighbours of the first contact."""
    graph = _grown_graph(1.0)
    for node in range(4, 34):
        joined = [other for other in graph.neighbors(node) if other < node]
        assert any(all(graph.has_edge(first, other) for other in joined if other != first) for first in joined)


def _linked_system(keep: str = 'source', mark: str | None = 'added') -> System:
    """Return six nodes with one link from node 1 to node 4 that adds an edge from its kept end while unmarked."""
    graph = nx.empty_graph(6)
    graph.add_edge(1, 4)
    space = NetworkSpace(graph)
    nodes = Element('nodes', values={'age': 0.0}, space=space)
    links = Element('links', values={'added': 0.0}, space=space, on='edges')
    request = {'keep': keep, 'values': (('added', 1.0),), 'mark': mark}
    shortcut = Interaction(
        'shortcut',
        among='nodes',
        along='edges',
        laws=lambda s: [UpdateTerm(None, 1 - s.edge.added, request='add-edge', request_params=request)],
    )
    return System('system', elements=[nodes, links], interactions=[shortcut], space=space)


@pytest.mark.slow
@pytest.mark.parametrize(('keep', 'kept', 'other'), [('source', 1, 4), ('target', 4, 1)])
def test_topology_kernel_adds_an_edge_from_the_kept_end_of_an_edge(keep, kept, other):
    """Test that an edge request fired for an edge row starts its new edge at the kept end, not at the row number."""
    system = _linked_system(keep).prepare()
    for seed in range(8):
        graph = system.set_params(random_state=seed).prepare().simulate(horizon=1).get_network(-1).get_graph()
        new = [edge for edge in graph.edges if set(edge) != {1, 4}]
        assert len(new) == 1
        assert kept in new[0]
        assert other not in new[0]


def test_topology_kernel_marks_the_edge_a_request_fired_for():
    """Test that the fired edge is marked, so a request sure to fire while unmarked adds one edge only."""
    trajectory = _linked_system().set_params(random_state=0).prepare().simulate(horizon=4)
    added = np.asarray(trajectory.get_values('links.added'))
    assert trajectory.get_network(-1).get_graph().number_of_edges() == 2
    assert added[0, 0] == 0
    assert np.nansum(added[-1]) == 2


def test_topology_kernel_without_a_mark_fires_again():
    """Test that without a mark the edge keeps firing and adds an edge at every step."""
    trajectory = _linked_system(mark=None).set_params(random_state=0).prepare().simulate(horizon=3)
    assert trajectory.get_network(-1).get_graph().number_of_edges() == 4


def test_topology_kernel_marks_the_node_a_request_fired_for():
    """Test that a node request keeps its meaning, a new edge from the node itself, and marks the node."""
    space = NetworkSpace(nx.empty_graph(5))
    nodes = Element('nodes', values={'joined': 0.0}, space=space)
    links = Element('links', space=space, on='edges')
    request = {'mark': 'joined'}
    linking = Interaction(
        'linking',
        roles={'target': 'nodes'},
        laws=lambda s: [UpdateTerm(None, 1 - s.target.joined, request='add-edge', request_params=request)],
    )
    system = System('system', elements=[nodes, links], interactions=[linking], space=space, random_state=0)
    trajectory = system.prepare().simulate(horizon=1)
    graph = trajectory.get_network(-1).get_graph()
    assert graph.number_of_edges() >= 3
    assert np.all(np.asarray(trajectory.get_values('nodes.joined'))[-1] == 1)


def test_topology_kernel_rejects_a_mark_the_rows_do_not_hold():
    """Test that a mark that names no variable of the rows of the request raises an error naming it."""
    system = _linked_system(mark='visited')
    with pytest.raises(ValidationError, match="'visited'"):
        system.prepare().simulate(horizon=1)


def test_request_of_a_law_reads_the_kind_and_the_settings():
    """Test that the request of a law holds its kind, its settings, and the defaults of the others."""
    request = _TopologyRequest._get_request_of(
        UpdateTerm(None, 0.1, request='rewire', request_params={'keep': 'target'}),
    )
    assert (request.kind, request.keep, request.edges) == ('rewire', 'target', 1)
    assert _TopologyRequest._get_request_of(DynamicLaw(target=var('x'), update=0.1)) is None
    jump = JumpTerm(var('rate'), request='rewire', request_params={'keep': 'source'}, label='rewiring')
    assert (_TopologyRequest._get_request_of(jump).kind, _TopologyRequest._get_request_of(jump).keep) == (
        'rewire',
        'source',
    )
    assert (
        _TopologyRequest._get_request_of(
            DynamicLaw(jumps={'jump': {'frequency': var('rate'), 'change': {var('x'): 1}}}),
        )
        is None
    )
