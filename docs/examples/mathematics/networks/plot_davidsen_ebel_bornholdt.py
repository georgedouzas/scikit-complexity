"""
# Davidsen-Ebel-Bornholdt network

In a network of fixed size, a random node introduces two of its friends to each other, closing a triangle, while nodes
leave at random and newcomers arrive with one friend. Closing triangles keeps the clustering high, and since a node is
the friend of many others in proportion to its degree, it gains links by preferential attachment.
"""

# %%
# Two hundred nodes start as a random graph. Every step a node drawn uniformly closes a triangle, and with probability
# `turnover = 0.1` a node drawn uniformly is replaced by a newcomer with one link.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, neighbors, node
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

DEGREE_VISUAL = ('sites', {'states': ['degree']})


class ClosingNodeElement(Element):
    """Node of the Davidsen-Ebel-Bornholdt network, with its degree.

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


def close(s: SimpleNamespace) -> dict:
    """Return the jump that joins two unjoined neighbours of a node drawn at random, or the node to a random node."""
    return {
        'probability': 1,
        'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
        'otherwise': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
        'fire': 'one',
    }


def replace(s: SimpleNamespace) -> dict:
    """Return the jump that replaces a node drawn at random by a new node with one random edge."""
    return {
        'probability': s.get_value('turnover'),
        'change': {
            node(s.get_value('nodes', at='i')): -1,
            edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
        },
        'fire': 'one',
    }


class DavidsenEbelBornholdtSystem(BaseSystem):
    """The Davidsen-Ebel-Bornholdt network.

    Its triadic closure and node turnover give high clustering.

    The network starts as an Erdős-Rényi graph of `n_nodes` nodes and `links` links, `n_nodes` by default. Every step a
    node drawn uniformly joins two of its neighbours that are not yet joined, or, without such a pair, joins a node
    drawn uniformly. Then, with probability `turnover`, a node drawn uniformly leaves with its links and a new node
    takes its place with one link to a node drawn uniformly (Thurner et al. 2018, section 4.5.4.6). A closure always
    adds one link, and a turnover removes a node of mean degree `k` and adds one link, so the steady state has the mean
    degree `k = 1 + 1 / turnover`. Closing triangles keeps the clustering high, and since a node lies near many others
    in proportion to its degree, closure attaches preferentially, so hubs emerge as the turnover falls. The system has
    the groups `nodes` and `links`, the closure `closure`, and the turnover `turnover`.

    Args:
        n_nodes:
            The number of nodes.

        turnover:
            The probability that a node is replaced at a step.

        links:
            The number of links of the initial Erdős-Rényi graph, or `None` for `n_nodes`.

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
        - Davidsen, Ebel, and Bornholdt 2002
        - Thurner et al. 2018
    """

    _topics = ('network', 'triadic closure', 'clustering', 'node turnover', 'non-growing network')

    def __init__(
        self,
        *,
        n_nodes: int = 200,
        turnover: float = 0.1,
        links: int | None = None,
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
        self.turnover = turnover
        self.links = links

    def _build_system(self) -> System:
        """Return the Davidsen-Ebel-Bornholdt network, whose closure and turnover give high clustering."""
        rng = check_random_state(self.random_state)
        graph = nx.gnm_random_graph(self.n_nodes, self.n_nodes if self.links is None else self.links, seed=rng)
        closure = Interaction(
            'closure',
            space=CellSpace(kind='pairs'),
            laws=lambda s: [DynamicLaw(jumps={'close': close(s)})],
        )
        replacement = Interaction(
            'turnover',
            space=CellSpace(kind='pairs'),
            roles={'created': 'nodes'},
            constants={'turnover': self.turnover},
            laws=lambda s: [DynamicLaw(jumps={'replace': replace(s)})],
        )
        space = NetworkSpace(graph)
        nodes = ClosingNodeElement('nodes', space=space)
        edges = Element('links', space=space.get_cells('edges'))
        degree = Interaction(
            'degree',
            laws=lambda s: [DynamicLaw(target=s.get_value('nodes.degree'), update=neighbors(1))],
        )
        return System(
            self.label,
            components=[nodes, edges, closure, replacement, degree],
            space=space,
        )


SYSTEM = 'davidsen_ebel_bornholdt'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    DavidsenEbelBornholdtSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(101) * 100.0)
)


def graphs(turnover, until=10000):
    """Return the networks of the steady state, every 200 steps after the first fifth of the run."""
    run = DavidsenEbelBornholdtSystem(turnover=turnover, random_state=0).prepare().simulate(horizon=until)
    found = []
    for frame in range(until // 5, until + 1, 200):
        network = run.get_network(frame)
        graph = nx.Graph(list(zip(network.sources.tolist(), network.targets.tolist(), strict=True)))
        graph.add_nodes_from(network.nodes.tolist())
        found.append(graph)
    return found


# %%
# Mean degree and clustering
# --------------------------
# A closure adds one link per step, and a turnover removes a node of mean degree `k` and adds one link, so the mean
# degree should settle at `1 + 1 / turnover`. The clustering should stay far above the `k / N` of a random graph.

turnovers = np.array([0.05, 0.1, 0.2, 0.4])
degrees, clustering = [], []
for turnover in turnovers:
    steady = graphs(turnover)
    degrees.append(np.mean([2 * graph.number_of_edges() / graph.number_of_nodes() for graph in steady]))
    clustering.append(np.mean([nx.average_clustering(graph) for graph in steady]))
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.plot(turnovers, degrees, 'o', label='simulated')
grid = np.linspace(0.04, 0.45, 100)
left.plot(grid, 1 + 1 / grid, 'k:', label='1 + 1 / turnover')
left.set_xlabel('turnover')
left.set_ylabel('mean degree')
left.legend()
right.plot(turnovers, clustering, 'o', label='simulated')
right.plot(turnovers, np.array(degrees) / 200, 'k:', label='random graph, k / N')
right.set_xlabel('turnover')
right.set_ylabel('mean clustering')
right.legend()
fig.suptitle('Turnover sets the degree, closure keeps the clustering')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the steady mean degree is `1 + 1 / gamma` with a high
# clustering, and the turnover is a nested constant.


def _graph(trajectory: TrajectoryResult, frame: int) -> nx.Graph:
    """Return the network present at a frame as a NetworkX graph."""
    network = trajectory.get_network(frame)
    graph = nx.Graph()
    graph.add_nodes_from(network.nodes.tolist())
    graph.add_edges_from(zip(network.sources.tolist(), network.targets.tolist(), strict=True))
    return graph


check_system(DavidsenEbelBornholdtSystem(random_state=0))

# Check that the steady mean degree is `1 + 1 / gamma` and that triadic closure keeps the clustering high.
trajectory = DavidsenEbelBornholdtSystem(n_nodes=200, turnover=0.2, random_state=0).prepare().simulate(horizon=8000)
graphs = [_graph(trajectory, frame) for frame in range(2000, 8001, 100)]
degrees = [2 * graph.number_of_edges() / graph.number_of_nodes() for graph in graphs]
assert {graph.number_of_nodes() for graph in graphs} == {200}
np.testing.assert_allclose(np.mean(degrees), 1 + 1 / 0.2, rtol=0.15, atol=0.0)
assert np.mean([nx.average_clustering(graph) for graph in graphs]) > 0.2

# Check that the turnover is a constant of the replacement, which the built system sets by nested name.
built = DavidsenEbelBornholdtSystem(turnover=0.02).prepare().system_
assert built.get_params()['turnover__turnover'] == 0.02
assert built.set_params(turnover__turnover=0.05).get_params()['turnover__turnover'] == 0.05
