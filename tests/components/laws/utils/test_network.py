"""Test the `_network` module of `skcomplex.components.laws.utils`."""

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from skcomplex.analysis import fit_law
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.laws.utils import copy_links, draw, edge, hyperedge, move_links, neighbors, node, paths
from skcomplex.components.spaces import CellSpace, NetworkSpace
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System

BACKENDS = pytest.mark.parametrize('backend', ['numpy', 'numba'])
HORIZON = np.arange(6.0) * 5
SPARSE = nx.barabasi_albert_graph(30, 2, seed=1)
RANDOM = nx.gnm_random_graph(15, 15, seed=2)
MORE_FORMS = {
    'closure': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 1,
                            'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
                            'otherwise': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                            'fire': 'one',
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [UpdateTerm(None, 1, request='close-triangle', request_params={'one': True})],
        ),
        RANDOM,
    ),
    'closure alone': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.2,
                            'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [UpdateTerm(None, 0.2, request='close-triangle', request_params={'edges': 0})],
        ),
        RANDOM,
    ),
    'hyperedge': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.1,
                            'change': {
                                hyperedge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j'), size=3): 1,
                            },
                            'weight': s.get_value('nodes.degree', at='j'),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.1,
                    request='add-hyperedge',
                    request_params={'hyperedge': 3, 'toward': lambda n: neighbors(1)},
                ),
            ],
        ),
        nx.cycle_graph(10),
    ),
    'node in a hyperedge': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 1,
                            'change': {
                                hyperedge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j'), size=3): 1,
                            },
                            'reset': {s.get_value('nodes.age', at='created'): 2},
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            laws=lambda s: [
                UpdateTerm(
                    None,
                    1,
                    request='add-node',
                    request_params={'hyperedge': 3, 'edges': 0, 'values': (('age', 2.0),)},
                ),
            ],
        ),
        nx.cycle_graph(10),
    ),
    'parent': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.1,
                            'change': copy_links(
                                s.get_value('nodes', at='i'),
                                s.get_value('nodes', at='created'),
                                keep=0.5,
                                parent=0.4,
                            ),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.1,
                    request='duplicate-node',
                    request_params={'inherit': 0.5, 'parent': 0.4, 'edges': 0},
                ),
            ],
        ),
        nx.cycle_graph(10),
    ),
    'node glued to an edge': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 1,
                            'change': {
                                hyperedge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j'), size=3): 1,
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
                            },
                        },
                    },
                ),
            ],
        ),
        Interaction('a', laws=lambda s: [UpdateTerm(None, 1, request='add-node', request_params={'hyperedge': 3})]),
        nx.cycle_graph(10),
    ),
    'node in a hyperedge with edges': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 1,
                            'change': {
                                hyperedge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j'), size=3): 1,
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
                            },
                            'weight': 0.3,
                            'draw': 'each',
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            laws=lambda s: [
                UpdateTerm(
                    None,
                    1,
                    request='add-node',
                    request_params={'hyperedge': 3, 'edges': 1, 'independent': True, 'toward': lambda n: 0.3},
                ),
            ],
        ),
        nx.cycle_graph(10),
    ),
    'neighbour weight': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 1,
                            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
                            'weight': neighbors(s.get_value('nodes.other', at='j').age + 1),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            laws=lambda s: [
                UpdateTerm(
                    None,
                    1,
                    request='add-node',
                    request_params={'edges': 1, 'toward': lambda n: neighbors(n.other.age + 1)},
                ),
            ],
        ),
        SPARSE,
    ),
    'one copy joining each node': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 1,
                            'change': {
                                **copy_links(
                                    s.get_value('nodes', at='i'),
                                    s.get_value('nodes', at='created'),
                                    keep=0.5,
                                    parent=0.4,
                                ),
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
                            },
                            'weight': 0.2,
                            'fire': 'one',
                            'draw': 'each',
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    1,
                    request='duplicate-node',
                    request_params={
                        'one': True,
                        'inherit': 0.5,
                        'parent': 0.4,
                        'independent': True,
                        'toward': lambda n: 0.2,
                    },
                ),
            ],
        ),
        nx.cycle_graph(10),
    ),
    'mark': (
        Interaction(
            'a',
            space=CellSpace(kind='edges'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.3 * (1 - s.get_value('links.added', at='edge')),
                            'change': {edge(s.get_value('nodes', at='target'), s.get_value('nodes', at='j')): 1},
                            'reset': {
                                s.get_value('links.added', at='created'): 1,
                                s.get_value('links.added', at='edge'): 1,
                            },
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='edges'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.3 * (1 - s.get_value('links.added', at='edge')),
                    request='add-edge',
                    request_params={'keep': 'target', 'values': (('added', 1.0),), 'mark': 'added'},
                ),
            ],
        ),
        nx.cycle_graph(10),
    ),
}
FORMS = {
    'closure': (
        lambda s: {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
            'otherwise': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
            'fire': 'one',
        },
        ('close-triangle', {'one': True}),
        {'space': CellSpace(kind='pairs')},
        RANDOM,
    ),
    'closure alone': (
        lambda s: {'probability': 0.2, 'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1}},
        ('close-triangle', {'edges': 0}),
        {'space': CellSpace(kind='pairs')},
        RANDOM,
    ),
    'hyperedge': (
        lambda s: {
            'probability': 0.1,
            'change': {hyperedge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j'), size=3): 1},
            'weight': s.get_value('nodes', at='j').degree,
        },
        ('add-hyperedge', {'hyperedge': 3, 'toward': lambda n: neighbors(1)}),
        {'space': CellSpace(kind='pairs')},
        nx.cycle_graph(10),
    ),
    'node in a hyperedge': (
        lambda s: {
            'probability': 1,
            'change': {hyperedge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j'), size=3): 1},
            'reset': {s.get_value('nodes.age', at='created'): 2},
        },
        ('add-node', {'hyperedge': 3, 'values': (('age', 2.0),)}),
        {'space': CellSpace(kind='pairs')},
        nx.cycle_graph(10),
    ),
    'parent': (
        lambda s: {
            'probability': 0.1,
            'change': copy_links(
                s.get_value('nodes', at='i'),
                s.get_value('nodes', at='created'),
                keep=0.5,
                parent=0.4,
            ),
        },
        ('duplicate-node', {'inherit': 0.5, 'parent': 0.4, 'edges': 0}),
        {'space': CellSpace(kind='pairs')},
        nx.cycle_graph(10),
    ),
    'mark': (
        lambda s: {
            'probability': 0.3 * (1 - s.get_value('links.added', at='edge')),
            'change': {edge(s.get_value('nodes', at='target'), s.get_value('nodes', at='j')): 1},
            'reset': {s.get_value('links.added', at='created'): 1, s.get_value('links.added', at='edge'): 1},
        },
        ('add-edge', {'keep': 'target', 'values': (('added', 1.0),), 'mark': 'added'}),
        {'space': CellSpace(kind='edges')},
        nx.cycle_graph(10),
    ),
}
FORMS = {
    'growth': (
        Interaction(
            'g',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'arrive': {
                            'probability': 1,
                            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2},
                            'weight': s.get_value('nodes.degree', at='j'),
                            'reset': {s.get_value('nodes.age', at='created'): 0},
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'g',
            laws=lambda s: [
                UpdateTerm(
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
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'arrive': {
                            'probability': 0.5,
                            'change': {node(s.get_value('nodes', at='created')): 1},
                            'reset': {s.get_value('nodes.age', at='created'): 3},
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'g',
            laws=lambda s: [
                UpdateTerm(None, 0.5, request='add-node', request_params={'edges': 0, 'values': (('age', 3),)}),
            ],
        ),
        None,
    ),
    'edges from a node': (
        Interaction(
            'e',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'link': {
                            'probability': 0.1,
                            'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                            'weight': s.get_value('nodes.degree', at='j'),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'e',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(None, 0.1, request='add-edge', request_params={'toward': lambda node: neighbors(1)}),
            ],
        ),
        SPARSE,
    ),
    'duplication': (
        Interaction(
            'd',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'copy': {
                            'probability': 0.1,
                            'change': {
                                **copy_links(
                                    s.get_value('nodes', at='i'),
                                    s.get_value('nodes', at='created'),
                                    keep=0.5,
                                ),
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
                            },
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'd',
            space=CellSpace(kind='sites'),
            laws=lambda s: [UpdateTerm(None, 0.1, request='duplicate-node', request_params={'inherit': 0.5})],
        ),
        SPARSE,
    ),
    'holme-kim': (
        Interaction(
            'g',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'arrive': {
                            'probability': 1,
                            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
                            'weight': s.get_value('nodes.degree', at='j'),
                        },
                        'close': {
                            'probability': 0.7,
                            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2},
                            'weight': paths(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'g',
            laws=lambda s: [
                UpdateTerm(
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
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'merge': {
                            'probability': 0.05,
                            'change': {
                                **move_links(s.get_value('nodes', at='j'), s.get_value('nodes', at='i')),
                                node(s.get_value('nodes', at='j')): -1,
                            },
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'c',
            space=CellSpace(kind='sites'),
            laws=lambda s: [UpdateTerm(None, 0.05, request='contract-edge')],
        ),
        SPARSE,
    ),
    'each': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.3,
                            'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                            'weight': 0.1,
                            'draw': 'each',
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.3,
                    request='add-edge',
                    request_params={'independent': True, 'toward': lambda n: 0.1},
                ),
            ],
        ),
        nx.empty_graph(12),
    ),
    'one': (
        Interaction(
            'a',
            laws=lambda s: [
                DynamicLaw(jumps={'j': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'fire': 'one'}}),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [UpdateTerm(None, 1, request='remove-node', request_params={'one': True})],
        ),
        nx.cycle_graph(40),
    ),
    'in': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.3,
                            'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='i')): 1},
                            'weight': s.get_value('nodes.degree', at='j'),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.3,
                    request='add-edge',
                    request_params={'direction': 'in', 'toward': lambda n: neighbors(1)},
                ),
            ],
        ),
        nx.cycle_graph(12, create_using=nx.DiGraph),
    ),
    'both': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.3,
                            'change': {
                                edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1,
                                edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='i')): 1,
                            },
                            'weight': 0.2,
                            'draw': 'each',
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.3,
                    request='add-edge',
                    request_params={'direction': 'both', 'independent': True, 'toward': lambda n: 0.2},
                ),
            ],
        ),
        nx.cycle_graph(12, create_using=nx.DiGraph),
    ),
    'candidates': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.3,
                            'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                            'candidates': 3,
                            'score': s.get_value('nodes.age', at='j'),
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(None, 0.3, request='add-edge', request_params={'candidates': 3, 'score': lambda n: n.age}),
            ],
        ),
        nx.cycle_graph(12),
    ),
    'replacement': (
        Interaction(
            'a',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'j': {
                            'probability': 0.3,
                            'change': {
                                node(s.get_value('nodes', at='i')): -1,
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2,
                            },
                            'weight': s.get_value('nodes.degree', at='j'),
                            'reset': {s.get_value('nodes.age', at='created'): 5},
                        },
                    },
                ),
            ],
        ),
        Interaction(
            'a',
            space=CellSpace(kind='sites'),
            laws=lambda s: [
                UpdateTerm(
                    None,
                    0.3,
                    request='replace-node',
                    request_params={'edges': 2, 'toward': lambda n: neighbors(1), 'values': (('age', 5.0),)},
                ),
            ],
        ),
        nx.cycle_graph(12),
    ),
}


def _get_run(interaction: Interaction, backend: str, graph: nx.Graph | None = None) -> object:
    """Return the run of a network of nodes with an age under one interaction that changes it."""
    space = NetworkSpace(nx.complete_graph(3) if graph is None else graph)
    nodes = Element('nodes', states={'age': 0.0}, space=space)
    links = Element('links', space=space.get_cells('edges'))
    system = System(components=[nodes, links, interaction], space=space, random_state=1, backend=backend)
    return system.prepare().simulate(horizon=HORIZON)


def _get_sizes(interaction: Interaction, backend: str, graph: nx.Graph | None = None) -> list[tuple[int, int]]:
    """Return the number of nodes and of edges at every frame of a run."""
    trajectory = _get_run(interaction, backend, graph)
    networks = [trajectory.get_network(frame) for frame in range(HORIZON.size)]
    return [(int(network.nodes.size), len(network.sources)) for network in networks]


def _get_edges(interaction: Interaction, backend: str, graph: nx.Graph, horizon: object) -> list[list[tuple[int, int]]]:
    """Return the edges of a network at every frame of a run."""
    space = NetworkSpace(graph)
    nodes = Element('nodes', states={'age': 0.0}, space=space)
    links = Element('links', space=space.get_cells('edges'))
    system = System(components=[nodes, links, interaction], space=space, random_state=1, backend=backend)
    trajectory = system.prepare().simulate(horizon=horizon)
    networks = [trajectory.get_network(frame) for frame in range(len(trajectory.times))]
    return [sorted(zip(network.sources.tolist(), network.targets.tolist(), strict=True)) for network in networks]


def _get_frames(interaction: Interaction, backend: str, graph: nx.Graph) -> list[object]:
    """Return the nodes, edges, hyperedges, and marks of every frame of a run of a network with hyperedges."""
    space = NetworkSpace(graph, hyperedges=[(0, 1, 2)])
    elements = [
        Element('nodes', states={'age': 0.0}, space=space),
        Element('links', constants={'added': 0.0}, space=space.get_cells('edges')),
        Element('groups', space=space.get_cells('hyperedges')),
    ]
    system = System(components=[*elements, interaction], space=space, random_state=1, backend=backend)
    trajectory = system.prepare().simulate(horizon=np.arange(4.0) * 3)
    frames: list[object] = []
    for frame in range(4):
        network = trajectory.get_network(frame)
        hyperedges = None if network.hyperedges is None else np.asarray(network.hyperedges).tolist()
        frames.append((network.nodes.tolist(), network.sources.tolist(), network.targets.tolist(), hyperedges))
    frames.append(np.nan_to_num(trajectory.get_values('links.added')[-1]).tolist())
    return frames


def _get_trajectory(
    interactions: list[Interaction],
    graph: nx.Graph,
    horizon: object,
    values: dict[str, object] | None = None,
    random_state: int = 1,
) -> object:
    """Return the run of a network whose nodes hold an age and the given values."""
    space = NetworkSpace(graph)
    nodes = Element('nodes', states={'age': 0.0, **(values or {})}, space=space)
    links = Element('links', space=space.get_cells('edges'))
    system = System(components=[nodes, links, *interactions], space=space, random_state=random_state)
    return system.prepare().simulate(horizon=horizon)


def _get_network_edges(trajectory: object, frame: int) -> set[tuple[int, int]]:
    """Return the edges of a frame of a run as pairs of nodes in order."""
    network = trajectory.get_network(frame)
    return {tuple(sorted(pair)) for pair in zip(network.sources.tolist(), network.targets.tolist(), strict=True)}


def _get_prevalence(w: float, seed: int) -> float:
    """Return the mean prevalence of SIS late in a run on a random graph, with rewiring away from the infected."""

    def spread(s):
        jumps = {
            'infect': {
                'frequency': s.get_value('nodes.beta')
                * (1 - s.get_value('nodes.i'))
                * neighbors(s.get_value('nodes.other').i),
                'change': {s.get_value('nodes.i'): 1},
            },
            'recover': {
                'frequency': s.get_value('nodes.gamma') * s.get_value('nodes.i'),
                'change': {s.get_value('nodes.i'): -1},
            },
        }
        return [DynamicLaw(jumps=jumps)]

    def rewire(s):
        away = {
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target')): -1,
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='j')): 1,
        }
        back = {
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target')): -1,
            edge(s.get_value('nodes', at='target'), s.get_value('nodes', at='j')): 1,
        }
        jumps = {
            'away': {
                'frequency': w * (1 - s.get_value('nodes.i', at='source')) * s.get_value('nodes.i', at='target'),
                'change': away,
                'weight': 1 - s.get_value('nodes.i', at='j'),
            },
            'back': {
                'frequency': w * s.get_value('nodes.i', at='source') * (1 - s.get_value('nodes.i', at='target')),
                'change': back,
                'weight': 1 - s.get_value('nodes.i', at='j'),
            },
        }
        return [DynamicLaw(jumps=jumps)]

    infected = (np.random.default_rng(seed).random(200) < 0.2).astype(float)
    interactions = [
        Interaction('spread', laws=spread),
        Interaction('rewiring', space=CellSpace(kind='edges'), laws=rewire),
    ]
    graph = nx.gnp_random_graph(200, 0.04, seed=seed)
    values = {'i': infected, 'beta': 0.3, 'gamma': 1.0}
    trajectory = _get_trajectory(interactions, graph, np.arange(31.0), values, seed)
    return float(np.nanmean(trajectory.get_values('nodes.i')[15:]))


def _get_pair_laws(jumps):
    """Return the laws of an interaction along pairs from a function of the namespace to its jumps."""
    return lambda s: [DynamicLaw(jumps=jumps(s))]


def _get_traits(backend: str, scale: float, reset: object = None) -> list[float]:
    """Return the traits after one step of nodes that bear a child with the trait of its parent plus a draw."""

    def jumps(s):
        start = (
            s.get_value('nodes', at='i').trait + draw('mutation', 'norm', loc=0, scale=scale)
            if reset is None
            else reset(s)
        )
        change = {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1}
        return {
            'birth': {
                'probability': s.get_value('nodes', at='i').trait / 9,
                'change': change,
                'reset': {s.get_value('nodes.trait', at='created'): start},
            },
        }

    space = NetworkSpace(nx.empty_graph(3))
    nodes = Element('nodes', states={'trait': [1.0, 5.0, 9.0]}, space=space)
    links = Element('links', space=space.get_cells('edges'))
    birth = Interaction('birth', space=CellSpace(kind='pairs'), laws=_get_pair_laws(jumps))
    system = System(components=[nodes, links, birth], space=space, random_state=1, backend=backend)
    traits = system.prepare().simulate(horizon=1).get_values('nodes.trait')[-1]
    return traits[~np.isnan(traits)].tolist()


@BACKENDS
@pytest.mark.parametrize('form', sorted(FORMS))
def test_network_jump_runs_as_its_request(backend, form):
    """Test that a jump that changes a network gives the run of the request it stands for."""
    new, old, graph = FORMS[form]
    sizes = _get_sizes(new, backend, graph)
    assert sizes == _get_sizes(old, backend, graph)
    start = nx.complete_graph(3) if graph is None else graph
    edges = _get_edges(new, backend, start, HORIZON)
    assert edges == _get_edges(old, backend, start, HORIZON)
    assert (sizes[-1], edges[-1]) != (sizes[0], edges[0])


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
    """Test that the weight of an edge from a node reads that node at `i` and the candidate end at `j`."""
    graph = nx.empty_graph(4)
    space = NetworkSpace(graph)
    nodes = Element('nodes', constants={'age': [0.0, 1.0, 2.0, 3.0]}, space=space)
    links = Element('links', space=space.get_cells('edges'))

    def laws(s):
        weight = (s.get_value('nodes.age', at='j') - s.get_value('nodes.age', at='i')) ** 2
        return [
            DynamicLaw(
                jumps={
                    'far': {
                        'probability': 1.0,
                        'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                        'weight': weight,
                    },
                },
            ),
        ]

    pairing = Interaction('far', space=space.get_cells('pairs'), laws=laws)
    system = System(components=[nodes, links, pairing], space=space, random_state=0)
    network = system.prepare().simulate(horizon=1).get_network(-1)
    assert {(0, 3), (3, 0)} & set(zip(network.sources.tolist(), network.targets.tolist(), strict=True))


@pytest.mark.parametrize(
    ('jump', 'message'),
    [
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='i')): 1},
            },
            'the other end of a new edge is drawn',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {
                    edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1,
                    s.get_value('nodes', at='i').age: 1,
                },
            },
            'changes a network and other',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                'reset': {s.get_value('nodes', at='i').age: 0},
            },
            'marks a bound member with 1',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': move_links(s.get_value('nodes', at='j'), s.get_value('nodes', at='i')),
            },
            'changes links in a way',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 0.5},
            },
            'changes a network in a way',
        ),
    ],
)
def test_network_jumps_are_checked(jump, message):
    """Test that a jump along pairs adds whole edges to a drawn end, alone, and moves links only to contract."""

    def laws(s):
        return [DynamicLaw(jumps={"bad": jump(s)})]

    system = System(
        components=[
            Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)),
            Interaction('pairing', space=CellSpace(kind='pairs'), laws=laws),
        ],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


def test_weight_needs_a_new_edge():
    """Test that a jump with a `weight` must add an edge, whose end the weight draws."""

    def laws(s):
        return [DynamicLaw(target=None, jumps={'grow': {'probability': 1, 'change': {}, 'weight': 1}})]

    system = System(
        components=[
            Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)),
            Interaction('growth', space=CellSpace(kind='sites'), laws=laws),
        ],
    )
    with pytest.raises(ValidationError, match='has a `weight`'):
        system.prepare()


@pytest.mark.parametrize(
    ('reset', 'message'),
    [
        ({'age': 0}, 'sets the values of the member it creates, such as `s.created.x`'),
        ('expression', 'reads values the jump does not bind'),
    ],
)
def test_start_values_are_checked(reset, message):
    """Test that the `reset` of a created node sets its values to numbers or functions of the random generator."""

    def laws(s):
        values = (
            {s.get_value('nodes.age', at='created'): s.get_value('nodes.age', at='created') + 1}
            if reset == 'expression'
            else reset
        )
        return [
            DynamicLaw(
                jumps={
                    'arrive': {
                        'probability': 1,
                        'change': {node(s.get_value('nodes', at='created')): 1},
                        'reset': values,
                    },
                },
            ),
        ]

    system = System(
        components=[
            Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)),
            Interaction('arrival', laws=laws),
        ],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@pytest.mark.parametrize(
    ('interaction', 'message'),
    [
        (lambda: Interaction('p', space=CellSpace(kind='pairs'), laws=lambda s: []), 'its laws name no group'),
        (
            lambda: Interaction(
                'p',
                space=CellSpace(kind='pairs'),
                laws=lambda s: [DynamicLaw(target=s.get_value('nodes.age', at='i'), rate=1)],
            ),
            'whose laws are jumps of a `DynamicLaw`',
        ),
    ],
)
def test_pairs_are_checked(interaction, message):
    """Test that an interaction on pairs reads its group when the system has several and holds network jumps."""
    nodes = [Element(label, constants={'age': 0.0}, space=NetworkSpace(SPARSE)) for label in ('nodes', 'hubs')]
    system = System(components=[*nodes, interaction()])
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@BACKENDS
def test_weight_reads_the_start_values_of_a_created_node(backend):
    """Test that the weight of an edge of a created node reads the start values its `reset` sets."""
    space = NetworkSpace(nx.empty_graph(4))
    nodes = Element('nodes', states={'age': [0.0, 1.0, 2.0, 9.0]}, space=space)
    links = Element('links', space=space.get_cells('edges'))

    def laws(s):
        weight = 1 / (1 + (s.get_value('nodes.age', at='j') - s.get_value('nodes.age', at='created')) ** 2) ** 4
        jump = {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
            'weight': weight,
            'reset': {s.get_value('nodes.age', at='created'): 9},
        }
        return [DynamicLaw(jumps={'arrive': jump})]

    arrival = Interaction('arrival', space=space.get_cells('pairs'), laws=laws)
    system = System(components=[nodes, links, arrival], space=space, random_state=0, backend=backend)
    network = system.prepare().simulate(horizon=1).get_network(-1)
    assert list(zip(network.sources.tolist(), network.targets.tolist(), strict=True)) == [(3, 4)]


@BACKENDS
def test_rewiring_along_edges_runs_as_a_rewiring(backend):
    """Test that a jump that removes its edge and adds one from its source to the node at `j` rewires."""

    def laws(s):
        change = {
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target')): -1,
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='j')): 1,
        }
        return [
            DynamicLaw(
                jumps={'rewire': {'probability': 0.2, 'change': change, 'weight': s.get_value('nodes.degree', at='j')}},
            ),
        ]

    old = Interaction(
        'r',
        space=CellSpace(kind='edges'),
        laws=lambda s: [UpdateTerm(None, 0.2, request='rewire', request_params={'toward': lambda node: neighbors(1)})],
    )
    new = Interaction('r', space=CellSpace(kind='edges'), laws=laws)
    edges = _get_edges(new, backend, SPARSE, HORIZON)
    assert edges == _get_edges(old, backend, SPARSE, HORIZON)
    assert edges[-1] != edges[0]


@BACKENDS
def test_paths_close_triangles(backend):
    """Test that a weight of `paths` between the nodes at `i` and `j` joins nodes two steps apart, closing triangles."""

    def laws(s):
        jump = {
            'probability': 0.3,
            'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
            'weight': paths(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')),
        }
        return [DynamicLaw(jumps={'close': jump})]

    closing = Interaction('close', space=CellSpace(kind='pairs'), laws=laws)
    before, after = _get_edges(closing, backend, nx.path_graph(8), 1)
    added = set(after) - set(before)
    assert added
    assert all(abs(first - second) == 2 for first, second in added)


@pytest.mark.parametrize(
    ('jumps', 'message'),
    [
        (
            lambda s: {
                'close': {
                    'probability': 1,
                    'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                    'weight': edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')),
                },
            },
            'weighs its ends by a count of an edge, which draws over all pairs',
        ),
        (
            lambda s: {
                'close': {
                    'probability': 1,
                    'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                    'weight': paths(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')) + 1,
                },
            },
            'reads `paths` in its weight other than as a factor',
        ),
        (
            lambda s: {
                'close': {
                    'probability': 1,
                    'change': {
                        edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): -1,
                        edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='i')): 1,
                    },
                },
            },
            'rewires an edge, so it removes the edge',
        ),
    ],
)
def test_weights_and_rewirings_are_checked(jumps, message):
    """Test that a weight reads no count of an edge, holds `paths` as a factor, and a rewiring keeps an end."""

    def laws(s):
        return [DynamicLaw(jumps=jumps(s))]

    system = System(
        components=[
            Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)),
            Interaction('pairing', space=CellSpace(kind='pairs'), laws=laws),
        ],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@pytest.mark.parametrize(
    ('jumps', 'message'),
    [
        (
            lambda s: {
                'close': {
                    'probability': 0.5,
                    'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2},
                    'weight': paths(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')),
                },
            },
            'needs one more jump that creates the node',
        ),
        (
            lambda s: {
                'arrive': {
                    'probability': 1,
                    'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
                },
                'close': {
                    'probability': 2,
                    'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2},
                    'weight': paths(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')),
                },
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
        components=[
            Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)),
            Interaction('growth', space=CellSpace(kind='pairs'), laws=laws),
        ],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


@pytest.mark.extra('analysis')
@pytest.mark.slow
def test_preferential_attachment_gives_a_tail_exponent_near_three():
    """Test that growth to 10,000 nodes joining two nodes by degree gives a degree tail exponent near 3."""
    growth = Interaction(
        'growth',
        space=CellSpace(kind='pairs'),
        laws=_get_pair_laws(
            lambda s: {
                'arrive': {
                    'probability': 1,
                    'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2},
                    'weight': s.get_value('nodes', at='j').degree,
                },
            },
        ),
    )
    trajectory = _get_trajectory([growth], nx.complete_graph(3), np.linspace(0.0, 10000.0, 11), random_state=3)
    network = trajectory.get_network(-1)
    degrees = np.bincount(np.concatenate([network.sources, network.targets]))
    assert network.nodes.size == 10_003
    fit = fit_law(degrees[degrees > 0], kind_params={'minimum': 10, 'discrete': True, 'n_resamples': 0})
    assert abs(fit.exponent - 3) < 0.3


@pytest.mark.slow
def test_rewiring_raises_the_epidemic_threshold():
    """Test that susceptible nodes rewiring away from infected neighbours suppress an epidemic."""
    static, adaptive = _get_prevalence(0.0, 1), _get_prevalence(5.0, 1)
    assert static > 0.2
    assert adaptive < 0.5 * static


def test_closure_keeps_the_neighbours():
    """Test that a leaf of a star closing a triangle joins two leaves and the centre keeps its edges."""
    closing = Interaction(
        'closing',
        space=CellSpace(kind='pairs'),
        laws=_get_pair_laws(
            lambda s: {
                'close': {
                    'probability': s.get_value('nodes', at='i').a,
                    'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                    'weight': paths(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')),
                },
            },
        ),
    )
    trajectory = _get_trajectory([closing], nx.star_graph(5), 1, {'a': [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]})
    added = _get_network_edges(trajectory, -1) - _get_network_edges(trajectory, 0)
    assert len(added) == 1
    assert next(iter(added))[0] == 1
    assert 0 not in next(iter(added))
    assert {(0, leaf) for leaf in range(1, 6)} <= _get_network_edges(trajectory, -1)


def test_closed_neighbourhood_joins_through_a_second_jump():
    """Test that a node without open pairs closes no triangle and joins an isolated node through a second jump."""
    graph = nx.complete_graph(4)
    graph.add_node(4)
    values = {'a': [1.0, 0.0, 0.0, 0.0, 0.0], 'lonely': [0.0, 0.0, 0.0, 0.0, 1.0]}

    def jumps(s):
        return {
            'close': {
                'probability': s.get_value('nodes', at='i').a,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                'weight': paths(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')),
            },
            'reach': {
                'probability': s.get_value('nodes', at='i').a,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                'weight': s.get_value('nodes', at='j').lonely,
            },
        }

    closing = Interaction('closing', space=CellSpace(kind='pairs'), laws=_get_pair_laws(jumps))
    trajectory = _get_trajectory([closing], graph, 1, values)
    assert _get_network_edges(trajectory, -1) - _get_network_edges(trajectory, 0) == {(0, 4)}


def test_contraction_keeps_the_union_of_links():
    """Test that node 0 of the path 3-0-1-2 contracting node 1 leaves it joined to nodes 2 and 3."""
    graph = nx.empty_graph(4)
    graph.add_edges_from([(3, 0), (0, 1), (1, 2)])
    values = {'a': [1.0, 0.0, 0.0, 0.0], 'b': [0.0, 1.0, 0.0, 0.0]}

    def jumps(s):
        return {
            'merge': {
                'probability': s.get_value('nodes', at='i').a,
                'change': {
                    **move_links(s.get_value('nodes', at='j'), s.get_value('nodes', at='i')),
                    node(s.get_value('nodes', at='j')): -1,
                },
                'weight': s.get_value('nodes', at='j').b,
            },
        }

    contraction = Interaction('contraction', space=CellSpace(kind='pairs'), laws=_get_pair_laws(jumps))
    trajectory = _get_trajectory([contraction], graph, 1, values)
    network = trajectory.get_network(-1)
    assert sorted(network.nodes.tolist()) == [0, 2, 3]
    assert _get_network_edges(trajectory, -1) == {(0, 2), (0, 3)}


def test_duplication_copies_the_neighbours():
    """Test that a node of a cycle duplicating with every link gives a copy with its neighbours."""

    def jumps(s):
        return {
            'copy': {
                'probability': s.get_value('nodes', at='i').a,
                'change': copy_links(s.get_value('nodes', at='i'), s.get_value('nodes', at='created'), keep=1.0),
            },
        }

    values = {'a': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
    duplication = Interaction(
        'duplication',
        space=CellSpace(kind='pairs'),
        laws=_get_pair_laws(jumps),
    )
    trajectory = _get_trajectory([duplication], nx.cycle_graph(6), 1, values)
    added = _get_network_edges(trajectory, -1) - _get_network_edges(trajectory, 0)
    assert trajectory.get_network(-1).nodes.size == 7
    assert added == {(1, 6), (5, 6)}


def test_turnover_keeps_the_size():
    """Test that replacing every node of a network with probability 0.3 a step keeps 50 nodes."""

    def jumps(s):
        change = {
            node(s.get_value('nodes', at='i')): -1,
            edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 2,
        }
        return {'replace': {'probability': 0.3, 'change': change, 'weight': s.get_value('nodes', at='j').degree}}

    turnover = Interaction(
        'turnover',
        space=CellSpace(kind='pairs'),
        laws=_get_pair_laws(jumps),
    )
    trajectory = _get_trajectory([turnover], nx.barabasi_albert_graph(50, 2, seed=1), np.arange(21.0))
    assert [trajectory.get_network(frame).nodes.size for frame in range(21)] == [50] * 21
    assert _get_network_edges(trajectory, -1) != _get_network_edges(trajectory, 0)


def test_one_removal_per_step():
    """Test that removing one drawn node a step leaves `30 - t` nodes after `t` steps."""
    removal = Interaction(
        'removal',
        laws=lambda s: [
            DynamicLaw(jumps={'die': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'fire': 'one'}}),
        ],
    )
    trajectory = _get_trajectory([removal], nx.cycle_graph(30), np.arange(11.0))
    assert [trajectory.get_network(frame).nodes.size for frame in range(11)] == [30 - step for step in range(11)]


def test_one_member_draws_whole_pairs_among_candidates():
    """Test that a jump fired for one member a step with candidates adds one edge a step between random pairs."""
    linking = Interaction(
        'linking',
        space=CellSpace(kind='pairs'),
        laws=lambda s: [
            DynamicLaw(
                jumps={
                    'link': {
                        'probability': 1,
                        'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                        'fire': 'one',
                        'candidates': 3,
                        'score': s.get_value('nodes.age', at='i') + s.get_value('nodes.age', at='j'),
                    },
                },
            ),
        ],
    )
    trajectory = _get_trajectory([linking], nx.empty_graph(20), np.arange(11.0))
    network = trajectory.get_network(10)
    assert network.sources.size == 10
    assert len(set(network.sources.tolist()) | set(network.targets.tolist())) > 2


def test_jump_removes_the_hyperedge_it_binds():
    """Test that a jump of an interaction on the hyperedges removes the hyperedge it binds."""
    space = NetworkSpace(nx.cycle_graph(6), hyperedges=[(0, 1, 2), (3, 4, 5)])
    elements = [Element('nodes', space=space), Element('groups', space=space.get_cells('hyperedges'))]
    dissolve = Interaction(
        'dissolve',
        laws=lambda s: [
            DynamicLaw(jumps={'dissolve': {'probability': 1, 'change': {hyperedge(s.get_value('groups')): -1}}}),
        ],
    )
    system = System(components=[*elements, dissolve], space=space, random_state=1)
    trajectory = system.prepare().simulate(horizon=np.arange(3.0))
    assert np.asarray(trajectory.get_network(0).hyperedges).shape[0] == 2
    assert np.asarray(trajectory.get_network(2).hyperedges).size == 0


def test_independent_ends_join_both_ways():
    """Test that a node joining every earlier node with probability 0.5 each way joins half of the ordered pairs."""

    def jumps(s):
        change = {
            edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
            edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='created')): 1,
        }
        return {'arrive': {'probability': 1, 'change': change, 'weight': 0.5, 'draw': 'each'}}

    growth = Interaction(
        'growth',
        space=CellSpace(kind='pairs'),
        laws=_get_pair_laws(jumps),
    )
    trajectory = _get_trajectory([growth], nx.empty_graph(1, create_using=nx.DiGraph), np.arange(61.0))
    network = trajectory.get_network(-1)
    pairs = network.nodes.size * (network.nodes.size - 1)
    assert abs(network.sources.size / pairs - 0.5) < 0.05


@pytest.mark.parametrize(
    ('jump', 'message'),
    [
        (
            lambda s: {'die': {'frequency': 1, 'change': {node(s.get_value('nodes')): -1}, 'fire': 'one'}},
            'needs a `probability`, not a `frequency`',
        ),
        (
            lambda s: {'die': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'draw': 'all'}},
            "is 'each', not",
        ),
        (
            lambda s: {'die': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'draw': 'one'}},
            "`fire: 'one'`",
        ),
        (
            lambda s: {'die': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'fire': 'all'}},
            "is 'one', not",
        ),
        (
            lambda s: {'die': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'draw': 'each'}},
            'needs a `weight`, the probability of each new edge',
        ),
        (
            lambda s: {'die': {'probability': 1, 'change': {node(s.get_value('nodes')): -1}, 'candidates': 2}},
            'chooses among `candidates`',
        ),
        (
            lambda s: {'grow': {'probability': 1, 'change': {s.get_value('nodes.age'): 1}, 'fire': 'one'}},
            'but changes none',
        ),
    ],
)
def test_draws_are_checked(jump, message):
    """Test that `draw` and `candidates` take their values and need the changes that use them."""
    removal = Interaction('removal', space=CellSpace(kind='sites'), laws=_get_pair_laws(jump))
    system = System(
        components=[Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)), removal],
    )
    with pytest.raises(ValidationError, match=message):
        system.prepare()


def test_replacement_is_checked():
    """Test that a replacement removes the node it binds and joins the created node to new ends."""

    def jumps(s):
        return {
            'replace': {
                'probability': 0.3,
                'change': {
                    node(s.get_value('nodes', at='i')): -1,
                    edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): -1,
                },
            },
        }

    turnover = Interaction(
        'turnover',
        space=CellSpace(kind='pairs'),
        laws=_get_pair_laws(jumps),
    )
    system = System(
        components=[Element('nodes', constants={'age': 0.0}, space=NetworkSpace(SPARSE)), turnover],
    )
    with pytest.raises(ValidationError, match='replaces a node'):
        system.prepare()


@BACKENDS
@pytest.mark.parametrize('form', sorted(MORE_FORMS))
def test_more_network_jumps_run_as_their_requests(backend, form):
    """Test that closures, hyperedges, parents, and marks run as the requests they stand for."""
    new, old, graph = MORE_FORMS[form]
    frames = _get_frames(new, backend, graph)
    assert frames == _get_frames(old, backend, graph)
    assert frames[-2] != frames[0]


@pytest.mark.parametrize(
    ('jump', 'message'),
    [
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
                'otherwise': {s.get_value('nodes', at='i').age: 1},
            },
            'is the change that joins a node without two free neighbours',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
                'otherwise': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 0},
            },
            'adds a whole number of edges',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {
                    hyperedge(
                        s.get_value('nodes', at='i'),
                        s.get_value('nodes', at='j'),
                        s.get_value('nodes', at='k'),
                    ): 1,
                },
            },
            'forms a hyperedge of one node',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {hyperedge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                'weight': paths(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')),
            },
            'whose nodes `paths` does not weigh',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                'reset': {s.get_value('nodes', at='i').age: 2},
            },
            'marks a bound member',
        ),
        (
            lambda s: {
                'probability': 1,
                'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
                'reset': {s.get_value('nodes', at='i').age: 1, s.get_value('nodes', at='i').x: 1},
            },
            'a jump marks one value',
        ),
    ],
)
def test_closures_hyperedges_and_marks_are_checked(jump, message):
    """Test that a closure joins otherwise by edges, a hyperedge draws its last members, and a mark is 1."""
    pairing = Interaction('pairing', space=CellSpace(kind='pairs'), laws=_get_pair_laws(lambda s: {'bad': jump(s)}))
    element = Element('nodes', constants={'age': 0.0, 'x': 0.0}, space=NetworkSpace(SPARSE))
    with pytest.raises(ValidationError, match=message):
        System(components=[element, pairing]).prepare()


@pytest.mark.parametrize(
    ('call', 'message'),
    [
        (lambda a, b: hyperedge(a, b, size=1), 'whole number of at least its 2 members'),
        (lambda a, b: copy_links(a, b, parent=2), '`parent` of `copy_links` is a probability'),
    ],
)
def test_sizes_and_parents_are_checked(call, message):
    """Test that a hyperedge has at least its members and a parent is a probability."""
    with pytest.raises(ValidationError, match=message):
        call(SimpleNamespace(), SimpleNamespace())


@BACKENDS
def test_created_values_read_the_parent(backend):
    """Test that a child takes the trait of its parent plus a draw, the trait itself with a draw of zero spread."""
    traits = _get_traits(backend, 0.0)
    assert traits[:3] == [1.0, 5.0, 9.0]
    assert sorted(traits[3:]) == [5.0, 9.0]
    mutated = _get_traits(backend, 1.0)
    assert len(mutated) == len(traits)
    assert all(child not in {5.0, 9.0} for child in mutated[3:])
    assert mutated == _get_traits('numpy', 1.0)


def test_created_values_read_only_bound_members():
    """Test that a start value reads the members a jump binds and draws, not a drawn end."""
    with pytest.raises(ValidationError, match='reads values the jump does not bind'):
        _get_traits('numpy', 0.0, lambda s: s.get_value('nodes', at='j').trait + 1)
