"""Test the `_counts` module of `skcomplex.components.laws.utils`."""

from collections.abc import Callable
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import JumpTerm, UpdateTerm
from skcomplex.components.laws.utils import edge, hyperedge, node
from skcomplex.components.spaces import CellSpace, NetworkSpace
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember

BACKENDS = pytest.mark.parametrize('backend', ['numpy', 'numba'])
HORIZON = np.arange(5.0)


def _get_star(laws: Callable[[SimpleNamespace], list[object]], backend: str, on_edges: bool = False) -> System:
    """Return a star of six leaves whose centre alone has `a` 1, under one interaction of its nodes or edges."""
    values = {'a': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
    space = NetworkSpace(nx.star_graph(6))
    nodes = Element('nodes', states=values, space=space)
    binding = {'space': space.get_cells('edges')} if on_edges else {'constants': {'p': PerMember('nodes', 0.3)}}
    change = Interaction('change', laws=laws, **binding)
    return System(components=[nodes, change], backend=backend)


def _get_sizes(system: System) -> list[tuple[int, int]]:
    """Return the number of nodes and of edges of a network at every frame of a run."""
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=HORIZON)
    networks = [trajectory.get_network(frame) for frame in range(HORIZON.size)]
    return [(int(network.nodes.size), len(network.sources)) for network in networks]


def test_helpers_hold_the_kind_and_the_members():
    """Test that the helpers hold the kind of a count and the namespaces of its members."""
    first, second, third = SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    assert node(first).members[0] is first
    assert edge(first, second).kind == 'edge'
    assert hyperedge(first, second, third).members == (first, second, third)


@pytest.mark.parametrize(
    ('count', 'message'),
    [
        (lambda: node(1.0), 'takes the members a law reads by path'),
        (lambda: edge(SimpleNamespace(), 'b'), 'takes the members a law reads by path'),
        (hyperedge, 'joins two or more nodes, or names one hyperedge, not 0'),
        (lambda: hyperedge(SimpleNamespace(), size=3), 'not 1 members with the size 3'),
    ],
)
def test_helpers_reject_what_is_not_a_member(count, message):
    """Test that the helpers reject a value that is not the namespace of a role, and a hyperedge of one node."""
    with pytest.raises(ValidationError, match=message):
        count()


@BACKENDS
def test_removing_the_centre_removes_its_edges(backend):
    """Test that a jump that brings the count of the centre of a star to 0 leaves the six leaves and no edge."""

    def laws(s):
        return [
            DynamicLaw(
                jumps={'die': {'probability': s.get_value('nodes.a'), 'change': {node(s.get_value('nodes')): -1}}},
            ),
        ]

    assert _get_sizes(_get_star(laws, backend))[1] == (6, 0)


@BACKENDS
@pytest.mark.parametrize(
    ('clock', 'request_term'),
    [
        ('probability', lambda s: UpdateTerm(None, s.get_value('p'), request='remove-node')),
        ('frequency', lambda s: JumpTerm(s.get_value('p'), request='remove-node')),
    ],
)
def test_node_count_shrinks_a_network_as_a_removal(backend, clock, request_term):
    """Test that a node count brought to 0 at a clock removes the nodes as the removal of a node does."""

    def laws(s):
        return [DynamicLaw(jumps={'die': {clock: 0.3, 'change': {node(s.get_value('nodes')): -1}}})]

    sizes = _get_sizes(_get_star(laws, backend))
    assert sizes == _get_sizes(_get_star(lambda s: [request_term(s)], backend))
    assert sizes[-1][0] < sizes[0][0]


@BACKENDS
def test_edge_count_removes_edges_as_a_removal(backend):
    """Test that an edge count brought to 0 along edges removes the edges as the removal of an edge does."""

    def laws(s):
        return [
            DynamicLaw(
                jumps={
                    'cut': {
                        'probability': 0.3,
                        'change': {edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target')): -1},
                    },
                },
            ),
        ]

    sizes = _get_sizes(_get_star(laws, backend, on_edges=True))
    assert sizes == _get_sizes(
        _get_star(lambda s: [UpdateTerm(None, 0.3, request='remove-edge')], backend, on_edges=True),
    )
    assert sizes[-1] == (7, sizes[-1][1])
    assert sizes[-1][1] < 6


@pytest.mark.parametrize(
    ('jump', 'message'),
    [
        (
            lambda s: {'probability': 0.1, 'change': {node(s.get_value('nodes')): 1}},
            'changes a network in a way the engine cannot run',
        ),
        (
            lambda s: {'probability': 0.1, 'change': {node(s.get_value('nodes')): -1, s.get_value('nodes.a'): 1}},
            'a jump of its own',
        ),
        (
            lambda s: {'probability': 0.1, 'change': {node(s.get_value('nodes.other')): -1}},
            'no role of the interaction',
        ),
    ],
)
def test_count_jumps_are_checked(jump, message):
    """Test that a count changes by -1 alone, in a jump of its own, for the member of a role."""
    system = _get_star(lambda s: [DynamicLaw(jumps={'die': jump(s)})], 'numpy')
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@BACKENDS
def test_degree_counts_the_edges_left_at_every_step(backend):
    """Test that the degree of a node of a changing network counts the edges it still has at every step."""
    nodes = Element('nodes', states={'d': 0.0}, space=NetworkSpace(nx.star_graph(4)))
    degree = Interaction(
        'degree',
        laws=lambda s: [DynamicLaw(target=s.get_value('nodes.d'), update=s.get_value('nodes.degree'))],
    )
    cut = Interaction(
        'cut',
        space=CellSpace(kind='edges'),
        laws=lambda s: [
            DynamicLaw(
                jumps={
                    'cut': {
                        'probability': 0.5,
                        'change': {edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target')): -1},
                    },
                },
            ),
        ],
    )
    system = System(components=[nodes, degree, cut], backend=backend, random_state=0)
    trajectory = system.prepare().simulate(horizon=HORIZON)
    networks = [trajectory.get_network(frame) for frame in range(HORIZON.size - 1)]
    counts = [np.bincount(np.concatenate([n.sources, n.targets]).astype(int), minlength=5) for n in networks]
    assert trajectory.get_values('nodes.d')[1:].tolist() == [count.astype(float).tolist() for count in counts]
