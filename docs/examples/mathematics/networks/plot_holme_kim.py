"""
# Holme-Kim growth

Every step a node joins with one edge by preferential attachment and then adds two edges that close triangles with
the neighbours of its first contact. The network keeps the hubs of Barabási-Albert growth, bright by their degree,
and gains tight local clusters that preferential attachment alone does not make.
"""

# %%
# The network starts complete on four nodes and grows to 304 nodes, logged every second step, with triad formation
# probability 0.8. The graph view places the nodes with its force layout and colors them by degree.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.mathematics.growth import BarabasiAlbertSystem
from shared.mathematics.networks import VertexElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, paths
from skcomplex.components.spaces import CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable


class HolmeKimSystem(BaseSystem):
    """Holme-Kim growth.

    The network is scale-free like Barabási-Albert growth but with clustering that stays high.

    Every step a node joins with one edge by preferential attachment and, in the same step, adds `edges - 1` more, each
    to a neighbour of its first contact drawn uniformly with probability `triad`, closing a triangle, and by
    preferential attachment otherwise, so every node holds its `edges` edges from the frame after it joins. The triad
    formation follows Holme and Kim (2002). It differs from `nx.powerlaw_cluster_graph`, which closes triangles on the
    most recent target in place of the first contact and gives a lower clustering. After `t` steps the network holds
    `seed_nodes + t` nodes. The system has the groups `nodes` and `links` and the arrival `growth`.

    Args:
        edges:
            The number of edges of every new node.

        triad:
            The probability that an added edge closes a triangle.

        seed_nodes:
            The number of nodes of the complete seed network.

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
        - Holme and Kim 2002
        - Downey 2018
    """

    _topics = ('network', 'growth', 'preferential attachment', 'clustering', 'triad formation')

    def __init__(
        self,
        *,
        edges: int = 3,
        triad: float = 0.8,
        seed_nodes: int = 4,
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
        self.edges = edges
        self.triad = triad
        self.seed_nodes = seed_nodes

    def _get_arrival(self, s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the arrival of a node by degree, and its further edges that close triangles with `triad`."""
        arrive = {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
            'weight': s.get_value('nodes.degree', at='j'),
            'reset': {s.get_value('nodes.age', at='created'): 0},
        }
        close = {
            'probability': self.triad,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): self.edges - 1},
            'weight': paths(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')),
        }
        return [DynamicLaw(jumps={'arrive': arrive, 'close': close})]

    def _build_system(self) -> System:
        """Return Holme-Kim growth, scale-free like Barabási-Albert growth with clustering that stays high."""
        space = NetworkSpace(nx.complete_graph(self.seed_nodes))
        nodes = VertexElement('nodes', age=1.0, space=space)
        growth = Interaction(
            'growth',
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            laws=self._get_arrival,
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)


SYSTEM = 'holme_kim'

# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/nodes/degree',
        name='degree',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=40.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-60.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = HolmeKimSystem(random_state=0).prepare().simulate(horizon=np.arange(151) * 2.0, observers=[observer])

# %%
# Clustering against triad formation
# ----------------------------------
# The clustering coefficient should grow with the triad formation probability and stay far above the clustering of
# Barabási-Albert growth with the same three edges per node, which is near zero, while the number of edges stays the
# same.

triads = np.linspace(0.0, 1.0, 6)
clustering = []
for triad in triads:
    run = HolmeKimSystem(triad=triad, random_state=1).prepare().simulate(horizon=np.arange(3) * 500.0)
    clustering.append(nx.average_clustering(run.get_network(-1).get_graph()))
baseline = BarabasiAlbertSystem(edges=3, random_state=1).prepare().simulate(horizon=np.arange(3) * 500.0)
fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(triads, clustering, 'o-', label='Holme-Kim')
axis.axhline(
    nx.average_clustering(baseline.get_network(-1).get_graph()),
    color='k',
    ls='--',
    label='Barabási-Albert',
)
axis.set_xlabel('triad formation probability')
axis.set_ylabel('average clustering')
axis.set_title('Triad formation keeps the clustering of a scale-free network high')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and triad formation keeps the clustering that preferential
# attachment alone loses, set by the triad probability.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


def _final_graph(system, until, seed=0):
    """Return the graph of the last frame of a run of a network whose topology changes."""
    trajectory = _run(system, until, dt=max(1, until // 10), random_state=seed)
    return trajectory.get_network(-1).get_graph(), trajectory


def _holme_kim_graph(n_nodes: int, edges: int, triad: float, seed: int) -> nx.Graph:
    """Return a graph grown by the triad formation of Holme and Kim 2002.

    Every new node joins one node by preferential attachment, then each further edge joins a random neighbour of that
    first contact with probability `triad` and a node drawn by preferential attachment otherwise.
    """
    rng = np.random.default_rng(seed)
    graph = nx.complete_graph(edges + 1)
    for node in range(edges + 1, n_nodes):
        nodes = np.array(graph.nodes)
        degrees = np.array([graph.degree(other) for other in nodes], dtype=float)
        first = int(rng.choice(nodes, p=degrees / degrees.sum()))
        graph.add_edge(node, first)
        while graph.degree(node) < edges:
            free = [other for other in graph.neighbors(first) if other != node and not graph.has_edge(node, other)]
            if free and rng.random() < triad:
                graph.add_edge(node, int(rng.choice(free)))
                continue
            others = [other for other in nodes if not graph.has_edge(node, other)]
            weights = np.array([graph.degree(other) for other in others], dtype=float)
            graph.add_edge(node, int(rng.choice(others, p=weights / weights.sum())))
    return graph


check_system(HolmeKimSystem(random_state=0))

# Check that triad formation keeps the clustering high where preferential attachment alone lets it vanish.
clustered, _ = _final_graph(HolmeKimSystem(triad=0.9), 1000)
attached, _ = _final_graph(BarabasiAlbertSystem(edges=3, seed_nodes=3, random_state=0), 1000)
np.testing.assert_allclose(clustered.number_of_edges(), attached.number_of_edges(), rtol=0.02, atol=0.0)
assert nx.average_clustering(clustered) > 0.3
assert nx.average_clustering(attached) < 0.1

# Check that every node that joined holds its edges in the last frame, the newest included.
for until in [1, 7, 50]:
    system = HolmeKimSystem(random_state=4)
    graph = system.prepare().simulate(horizon=until).get_network(-1).get_graph()
    joined = [degree for node, degree in graph.degree if node >= system.seed_nodes]
    assert len(joined) == until
    assert min(joined) >= system.edges

# Check the transitivity at 1000 nodes against NetworkX without triads and against the paper's rule with them.
for triad in [0.0, 1.0]:
    seeds = range(3)
    grown = np.mean([nx.transitivity(_final_graph(HolmeKimSystem(triad=triad), 996, seed)[0]) for seed in seeds])
    if triad == 0:
        references = [nx.powerlaw_cluster_graph(1000, 3, 0.0, seed=seed) for seed in range(10)]
    else:
        references = [_holme_kim_graph(1000, 3, triad, seed) for seed in seeds]
    np.testing.assert_allclose(grown, np.mean([nx.transitivity(graph) for graph in references]), rtol=0.0, atol=0.02)

# Check that the growth system starts with its seed network.
system = HolmeKimSystem().prepare().system_
assert system.components[0].space is system.space
assert system.components[1].space.kind == 'edges'
