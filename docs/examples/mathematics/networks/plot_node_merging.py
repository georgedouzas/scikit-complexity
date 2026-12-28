"""
# Node-merging network

In a network of fixed size, a random node merges with one of its neighbours into one node that keeps the links of both,
and a newcomer joins a random node. A node that absorbs a neighbour gains its links, so well-linked nodes grow faster,
and hubs appear without any growth of the network.
"""

# %%
# Five hundred nodes start as a random tree, and every step merges a node with a neighbour and adds a newcomer with
# one link, which keeps the network a tree of the same size.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, move_links, neighbors, node
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

DEGREE_VISUAL = ('sites', {'states': ['degree']})


class MergingNodeElement(Element):
    """Node of the node-merging network, with its degree.

    A map of the system reads the degree from the edges at the start of every step.

    Args:
        label:
            The label of the node group.

        degree:
            The number of edges of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = DEGREE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        degree: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.degree = degree


class NodeMergingSystem(BaseSystem):
    """The node-merging network of Kim and coauthors.

    Its merging of linked nodes builds hubs without growth.

    The network starts as a random tree of `n_nodes` nodes. Every step a node drawn uniformly merges with one of its
    neighbours drawn uniformly into one node that keeps the union of their links, and a new node joins `edges` nodes
    drawn uniformly, so the network keeps its size (Thurner et al. 2018, section 4.5.4.6). Merging adds the links of the
    neighbour to the node, so well-linked nodes absorb more links, and the degrees follow a fat-tailed, q-exponential
    distribution with hubs far above the degrees of a random graph. The system has the groups `nodes` and `links`, the
    merging `merging`, and the arrival `arrival`.

    Args:
        n_nodes:
            The number of nodes.

        edges:
            The number of links of every new node.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Kim, Trusina, Minnhagen, and Sneppen 2005
        - Thurner et al. 2018
    """

    _topics = ('network', 'merging', 'edge contraction', 'scale-free', 'non-growing network')

    def __init__(
        self,
        *,
        n_nodes: int = 500,
        edges: int = 1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_nodes = n_nodes
        self.edges = edges

    def _build_system(self) -> System:
        """Return the node-merging network of Kim and coauthors, whose merging builds hubs."""
        graph = nx.random_labeled_tree(self.n_nodes, seed=check_random_state(self.random_state))
        merging = Interaction(
            'merging',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'merge': {
                            'probability': 1,
                            'change': {
                                **move_links(s.get_value('nodes', at='j'), s.get_value('nodes', at='i')),
                                node(s.get_value('nodes', at='j')): -1,
                            },
                            'fire': 'one',
                        },
                    },
                ),
            ],
        )
        arrival = Interaction(
            'arrival',
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'arrive': {
                            'probability': 1,
                            'change': {
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): self.edges,
                            },
                        },
                    },
                ),
            ],
        )
        space = NetworkSpace(graph)
        nodes = MergingNodeElement('nodes', space=space)
        edges = Element('links', space=space.get_cells('edges'))
        degree = Interaction(
            'degree',
            laws=lambda s: [DynamicLaw(target=s.get_value('nodes.degree'), update=neighbors(1))],
        )
        return System(
            self.label,
            components=[nodes, edges, merging, arrival, degree],
            space=space,
        )


SYSTEM = 'node_merging'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = NodeMergingSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(101) * 100.0)

# %%
# Degree distribution
# -------------------
# The degrees after 20 steps per node should have a fat tail, with hubs far above the largest degree of a random
# graph of the same size and number of links, whose degrees are Poisson.

network = trajectory.get_network(-1)
degrees = np.bincount(np.concatenate([network.sources, network.targets]))[network.nodes]
random = nx.gnm_random_graph(len(network.nodes), len(network.sources), seed=0)
random_degrees = np.array([degree for _, degree in random.degree()])
fig, axis = plt.subplots(figsize=(6, 4))
for values, label in ((degrees, 'merging'), (random_degrees, 'random graph')):
    counts = np.bincount(values)
    support = np.flatnonzero(counts)
    axis.loglog(support, counts[support] / values.size, 'o', label=label)
axis.set_xlabel('degree k')
axis.set_ylabel('share of nodes')
axis.set_title('Merging linked nodes builds hubs')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and merging keeps the size of the network and builds hubs
# far above the mean degree.


def _graph(trajectory: TrajectoryResult, frame: int) -> nx.Graph:
    """Return the network present at a frame as a NetworkX graph."""
    network = trajectory.get_network(frame)
    graph = nx.Graph()
    graph.add_nodes_from(network.nodes.tolist())
    graph.add_edges_from(zip(network.sources.tolist(), network.targets.tolist(), strict=True))
    return graph


check_system(NodeMergingSystem(random_state=0))

# Check that merging keeps the size and lets the largest degree exceed ten times the mean and a random graph.
trajectory = NodeMergingSystem(n_nodes=500, random_state=0).prepare().simulate(horizon=10000)
graph = _graph(trajectory, -1)
degrees = np.array([degree for _, degree in graph.degree()])
random = nx.gnm_random_graph(500, graph.number_of_edges(), seed=0)
assert graph.number_of_nodes() == 500
assert degrees.max() > 10 * degrees.mean()
assert degrees.max() > 3 * max(degree for _, degree in random.degree())
