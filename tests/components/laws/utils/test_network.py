"""Test the `_network` module of `skcomplex.components.laws.utils`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import copy_links, edge, move_links, neighbors, node, paths
from skcomplex.components.spaces import NetworkSpace
from skcomplex.errors import ValidationError
from skcomplex.systems import System

BACKENDS = pytest.mark.parametrize('backend', ['numpy', 'numba'])
HORIZON = np.arange(6.0) * 5
SPARSE = nx.barabasi_albert_graph(30, 2, seed=1)
FORMS = {
    'growth': (
        Interaction(
            'g',
            roles={'created': 'nodes'},
            along='pairs',
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'arrive': {
                            'probability': 1,
                            'change': {edge(s.created, s.j): 2},
                            'weight': s.j.degree,
                            'reset': {s.created.age: 0},
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'g',
            laws=[
                UpdateLaw(
                    None,
                    1,
                    request='add-node',
                    request_params={'edges': 2, 'toward': lambda node: neighbors(1)},
                ),
            ],
        ),
        None,
    ),
    'node without edges': (
        Interaction(
            'g',
            roles={'created': 'nodes'},
            laws=lambda s: [
                DynamicLaw(
                    jumps={'arrive': {'probability': 0.5, 'change': {node(s.created): 1}, 'reset': {s.created.age: 3}}},
                ),
            ],
        ),
        Interaction(
            'g',
            laws=[UpdateLaw(None, 0.5, request='add-node', request_params={'edges': 0, 'values': (('age', 3),)})],
        ),
        None,
    ),
    'edges from a node': (
        Interaction(
            'e',
            among='nodes',
            along='pairs',
            laws=lambda s: [
                DynamicLaw(jumps={'link': {'probability': 0.1, 'change': {edge(s.i, s.j): 1}, 'weight': s.j.degree}}),
            ],
        ),
        Interaction(
            'e',
            roles={'target': 'nodes'},
            laws=lambda s: [
                UpdateLaw(None, 0.1, request='add-edge', request_params={'toward': lambda node: neighbors(1)}),
            ],
        ),
        SPARSE,
    ),
    'duplication': (
        Interaction(
            'd',
            among='nodes',
            along='pairs',
            roles={'created': 'nodes'},
            laws=lambda s: [
                DynamicLaw(jumps={'copy': {'probability': 0.1, 'change': copy_links(s.i, s.created, keep=0.5)}}),
            ],
        ),
        Interaction(
            'd',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(None, 0.1, request='duplicate-node', request_params={'inherit': 0.5})],
        ),
        SPARSE,
    ),
    'holme-kim': (
        Interaction(
            'g',
            roles={'created': 'nodes'},
            along='pairs',
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'arrive': {'probability': 1, 'change': {edge(s.created, s.j): 1}, 'weight': s.j.degree},
                        'close': {
                            'probability': 0.7,
                            'change': {edge(s.created, s.j): 2},
                            'weight': paths(s.created, s.j),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'g',
            laws=[
                UpdateLaw(
                    None,
                    1,
                    request='add-node',
                    request_params={'edges': 1, 'further': 2, 'closing': 0.7, 'toward': lambda node: neighbors(1)},
                ),
            ],
        ),
        None,
    ),
    'contraction': (
        Interaction(
            'c',
            among='nodes',
            along='pairs',
            laws=lambda s: [
                DynamicLaw(jumps={'merge': {'probability': 0.05, 'change': {**move_links(s.j, s.i), node(s.j): -1}}}),
            ],
        ),
        Interaction(
            'c',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(None, 0.05, request='contract-edge')],
        ),
        SPARSE,
    ),
}


def _get_run(interaction: Interaction, backend: str, graph: nx.Graph | None = None) -> object:
    """Return the run of a network of nodes with an age under one interaction that changes it."""
    space = NetworkSpace(nx.complete_graph(3) if graph is None else graph)
    nodes = Element('nodes', values={'age': 0.0}, space=space)
    links = Element('links', space=space, on='edges')
    system = System(elements=[nodes, links], interactions=[interaction], space=space, random_state=1, backend=backend)
    return system.prepare().simulate(horizon=HORIZON)


def _get_sizes(interaction: Interaction, backend: str, graph: nx.Graph | None = None) -> list[tuple[int, int]]:
    """Return the number of nodes and of edges at every frame of a run."""
    trajectory = _get_run(interaction, backend, graph)
    networks = [trajectory.get_network(frame) for frame in range(HORIZON.size)]
    return [(int(network.nodes.size), len(network.sources)) for network in networks]


@BACKENDS
@pytest.mark.parametrize('form', sorted(FORMS))
def test_network_jump_runs_as_its_request(backend, form):
    """Test that a jump that changes a network gives the run of the request it stands for."""
    new, old, graph = FORMS[form]
    sizes = _get_sizes(new, backend, graph)
    assert sizes == _get_sizes(old, backend, graph)
    assert sizes[-1] != sizes[0]


@BACKENDS
def test_growing_network_joins_its_new_nodes_to_the_next_draws(backend):
    """Test that a network grows by a node and two edges a step, and later nodes join the nodes created before."""
    trajectory = _get_run(FORMS['growth'][0], backend)
    network = trajectory.get_network(-1)
    degrees = np.bincount(np.concatenate([network.sources, network.targets]).astype(int))
    assert (int(network.nodes.size), len(network.sources)) == (28, 53)
    assert degrees[3:].max() > 2


def test_created_node_starts_from_its_reset():
    """Test that a node a jump creates starts from the values its `reset` sets."""
    trajectory = _get_run(FORMS['node without edges'][0], 'numpy')
    ages = trajectory.get_values('nodes.age')[-1]
    assert set(ages[~np.isnan(ages)].tolist()) == {0.0, 3.0}


def test_weight_reads_the_start_of_the_edge():
    """Test that the weight of an edge from a node reads that node as `s.i` and the candidate end as `s.j`."""
    graph = nx.empty_graph(4)
    space = NetworkSpace(graph)
    nodes = Element('nodes', values={'age': [0.0, 1.0, 2.0, 3.0]}, space=space)
    links = Element('links', space=space, on='edges')

    def laws(s):
        weight = (s.j.age - s.i.age) ** 2
        return [DynamicLaw(jumps={'far': {'probability': 1.0, 'change': {edge(s.i, s.j): 1}, 'weight': weight}})]

    pairing = Interaction('far', among='nodes', along='pairs', laws=laws)
    system = System(elements=[nodes, links], interactions=[pairing], space=space, random_state=0)
    network = system.prepare().simulate(horizon=1).get_network(-1)
    assert {(0, 3), (3, 0)} & set(zip(network.sources.tolist(), network.targets.tolist(), strict=True))


@pytest.mark.parametrize(
    ('jump', 'message'),
    [
        (lambda s: {'probability': 1, 'change': {edge(s.i, s.i): 1}}, 'the other end of a new edge is drawn'),
        (lambda s: {'probability': 1, 'change': {edge(s.i, s.j): 1, s.i.age: 1}}, 'changes a network and other'),
        (lambda s: {'probability': 1, 'change': {edge(s.i, s.j): 1}, 'reset': {s.i.age: 0}}, 'has a `reset`'),
        (lambda s: {'probability': 1, 'change': move_links(s.j, s.i)}, 'changes links in a way'),
        (lambda s: {'probability': 1, 'change': {edge(s.i, s.j): 0.5}}, 'changes a network in a way'),
    ],
)
def test_network_jumps_are_checked(jump, message):
    """Test that a jump along pairs adds whole edges to a drawn end, alone, and moves links only to contract."""

    def laws(s):
        return [DynamicLaw(jumps={"bad": jump(s)})]

    system = System(
        elements=[Element('nodes', values={'age': 0.0}, space=NetworkSpace(SPARSE))],
        interactions=[Interaction('pairing', among='nodes', along='pairs', laws=laws)],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


def test_weight_needs_a_new_edge():
    """Test that a jump with a `weight` must add an edge, whose end the weight draws."""
    laws = [DynamicLaw(target=None, jumps={'grow': {'probability': 1, 'change': {}, 'weight': 1}})]
    system = System(
        elements=[Element('nodes', values={'age': 0.0}, space=NetworkSpace(SPARSE))],
        interactions=[Interaction('growth', roles={'target': 'nodes'}, laws=laws)],
    )
    with pytest.raises(ValidationError, match='has a `weight`'):
        system.prepare()


@pytest.mark.parametrize(
    ('reset', 'message'),
    [
        ({'age': 0}, 'sets its values, such as `s.created.x`'),
        ('expression', 'Give a number, or a function of the random generator'),
    ],
)
def test_start_values_are_checked(reset, message):
    """Test that the `reset` of a created node sets its values to numbers or functions of the random generator."""

    def laws(s):
        values = {s.created.age: s.created.age + 1} if reset == 'expression' else reset
        return [DynamicLaw(jumps={'arrive': {'probability': 1, 'change': {node(s.created): 1}, 'reset': values}})]

    system = System(
        elements=[Element('nodes', values={'age': 0.0}, space=NetworkSpace(SPARSE))],
        interactions=[Interaction('arrival', roles={'created': 'nodes'}, laws=laws)],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@pytest.mark.parametrize(
    ('interaction', 'message'),
    [
        (lambda: Interaction('p', along='pairs', laws=[]), 'Name their group with `among`'),
        (
            lambda: Interaction('p', among='nodes', along='pairs', laws=lambda s: [DynamicLaw(target=s.i.age, rate=1)]),
            'whose laws are jumps of a `DynamicLaw`',
        ),
    ],
)
def test_pairs_are_checked(interaction, message):
    """Test that an interaction along pairs names its group and holds jumps that change the network."""
    system = System(
        elements=[Element('nodes', values={'age': 0.0}, space=NetworkSpace(SPARSE))],
        interactions=[interaction()],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@BACKENDS
def test_weight_reads_the_start_values_of_a_created_node(backend):
    """Test that the weight of an edge of a created node reads the start values its `reset` sets."""
    space = NetworkSpace(nx.empty_graph(4))
    nodes = Element('nodes', values={'age': [0.0, 1.0, 2.0, 9.0]}, space=space)
    links = Element('links', space=space, on='edges')

    def laws(s):
        weight = 1 / (1 + (s.j.age - s.created.age) ** 2) ** 4
        jump = {'probability': 1, 'change': {edge(s.created, s.j): 1}, 'weight': weight, 'reset': {s.created.age: 9}}
        return [DynamicLaw(jumps={'arrive': jump})]

    arrival = Interaction('arrival', roles={'created': 'nodes'}, along='pairs', laws=laws)
    system = System(elements=[nodes, links], interactions=[arrival], space=space, random_state=0, backend=backend)
    network = system.prepare().simulate(horizon=1).get_network(-1)
    assert list(zip(network.sources.tolist(), network.targets.tolist(), strict=True)) == [(3, 4)]


def _get_edges(interaction: Interaction, backend: str, graph: nx.Graph, horizon: object) -> list[list[tuple[int, int]]]:
    """Return the edges of a network at every frame of a run."""
    space = NetworkSpace(graph)
    nodes = Element('nodes', values={'age': 0.0}, space=space)
    links = Element('links', space=space, on='edges')
    system = System(elements=[nodes, links], interactions=[interaction], space=space, random_state=1, backend=backend)
    trajectory = system.prepare().simulate(horizon=horizon)
    networks = [trajectory.get_network(frame) for frame in range(len(trajectory.times))]
    return [sorted(zip(network.sources.tolist(), network.targets.tolist(), strict=True)) for network in networks]


@BACKENDS
def test_rewiring_along_edges_runs_as_a_rewiring(backend):
    """Test that a jump that removes its edge and adds one from its source to `s.j` rewires as the request does."""

    def laws(s):
        change = {edge(s.source, s.target): -1, edge(s.source, s.j): 1}
        return [DynamicLaw(jumps={'rewire': {'probability': 0.2, 'change': change, 'weight': s.j.degree}})]

    old = Interaction(
        'r',
        among='nodes',
        along='edges',
        laws=lambda s: [UpdateLaw(None, 0.2, request='rewire', request_params={'toward': lambda node: neighbors(1)})],
    )
    new = Interaction('r', among='nodes', along='edges', laws=laws)
    edges = _get_edges(new, backend, SPARSE, HORIZON)
    assert edges == _get_edges(old, backend, SPARSE, HORIZON)
    assert edges[-1] != edges[0]


@BACKENDS
def test_paths_close_triangles(backend):
    """Test that a weight of `paths(s.i, s.j)` joins nodes two steps apart on a path, closing triangles."""

    def laws(s):
        jump = {'probability': 0.3, 'change': {edge(s.i, s.j): 1}, 'weight': paths(s.i, s.j)}
        return [DynamicLaw(jumps={'close': jump})]

    closing = Interaction('close', among='nodes', along='pairs', laws=laws)
    before, after = _get_edges(closing, backend, nx.path_graph(8), 1)
    added = set(after) - set(before)
    assert added
    assert all(abs(first - second) == 2 for first, second in added)


@pytest.mark.parametrize(
    ('jumps', 'message'),
    [
        (
            lambda s: {'close': {'probability': 1, 'change': {edge(s.i, s.j): 1}, 'weight': edge(s.i, s.j)}},
            'weighs its ends by a count of an edge, which draws over all pairs',
        ),
        (
            lambda s: {'close': {'probability': 1, 'change': {edge(s.i, s.j): 1}, 'weight': paths(s.i, s.j) + 1}},
            'reads `paths` in its weight other than as a factor',
        ),
        (
            lambda s: {'close': {'probability': 1, 'change': {edge(s.i, s.j): -1, edge(s.i, s.i): 1}}},
            'rewires an edge, so it removes the edge',
        ),
    ],
)
def test_weights_and_rewirings_are_checked(jumps, message):
    """Test that a weight reads no count of an edge, holds `paths` as a factor, and a rewiring keeps an end."""

    def laws(s):
        return [DynamicLaw(jumps=jumps(s))]

    system = System(
        elements=[Element('nodes', values={'age': 0.0}, space=NetworkSpace(SPARSE))],
        interactions=[Interaction('pairing', among='nodes', along='pairs', laws=laws)],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@pytest.mark.parametrize(
    ('jumps', 'message'),
    [
        (
            lambda s: {
                'close': {'probability': 0.5, 'change': {edge(s.created, s.j): 2}, 'weight': paths(s.created, s.j)},
            },
            'needs one more jump that creates the node',
        ),
        (
            lambda s: {
                'arrive': {'probability': 1, 'change': {edge(s.created, s.j): 1}},
                'close': {'probability': 2, 'change': {edge(s.created, s.j): 2}, 'weight': paths(s.created, s.j)},
            },
            'a number between 0 and 1, not 2',
        ),
    ],
)
def test_further_edges_are_checked(jumps, message):
    """Test that a jump closing triangles of a created node has a jump that creates it and a probability."""

    def laws(s):
        return [DynamicLaw(jumps=jumps(s))]

    system = System(
        elements=[Element('nodes', values={'age': 0.0}, space=NetworkSpace(SPARSE))],
        interactions=[Interaction('growth', roles={'created': 'nodes'}, along='pairs', laws=laws)],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()
