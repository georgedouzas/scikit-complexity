"""
# Graphlet arrival growth

Every step a graphlet of three nodes, a centre with two peripheral nodes, arrives and merges one of its nodes with an
existing node drawn in proportion to its degree. Merging by a peripheral node hangs a short branch, and merging by the
centre adds two leaves, so the tree grows hubs whose degree tail steepens as branches become more common.
"""

# %%
# The tree starts from one edge and grows to 602 nodes with `alpha = 0.3`, logged every second step. The graph view
# places the nodes with its force layout and colors them by degree.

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
from skcomplex.components.laws.utils import edge, neighbors, where
from skcomplex.components.spaces import CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable

JOINING_AGE = 0.5


def arrive(s: SimpleNamespace) -> dict:
    """Return the arrival of a node of age 0 that joins one node a weight draws."""
    return {
        'probability': 1,
        'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
        'reset': {s.get_value('nodes.age', at='created'): 0},
    }


class GraphletArrivalSystem(BaseSystem):
    """Growth by the arrival of three-node graphlets.

    The tree has a degree exponent that rises with `alpha`.

    The network starts from one edge, and every step a graphlet of a central node and two peripheral nodes joined to it
    arrives and merges one of its nodes with an existing node drawn with probability proportional to its degree: a
    peripheral node with probability `alpha`, so the existing node gains the central node, which carries the other
    peripheral node, and the central node otherwise, so the existing node gains both peripheral nodes (Filkov et al.
    2009, as Raman 2021, section 3.2.4.2, describes). Every step adds two nodes and two edges, and the shares of nodes
    of degree 1 and 2 are `2 (2 - alpha) / 5` and `alpha (7 - alpha) / 15`. After `t` steps the tree holds `2 + 2 t`
    nodes. The system has the groups `nodes` and `links` and the arrivals `growth` and `graphlet`.

    Args:
        alpha:
            The probability that the graphlet attaches by a peripheral node.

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
        - Filkov et al. 2009
        - Raman 2021
    """

    _topics = ('network', 'growth', 'graphlet', 'preferential attachment', 'tree')

    def __init__(
        self,
        *,
        alpha: float = 0.3,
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
        self.alpha = alpha

    @staticmethod
    def _get_graphlet(s: SimpleNamespace) -> dict[str, object]:
        """Return the arrival of a node of age 0 that joins a young node, or an old node with young neighbours."""
        old_with_young = where(s.get_value('nodes.age', at='j') > JOINING_AGE, 1, 0) * neighbors(
            where(s.get_value('nodes.other', at='j').age < JOINING_AGE, 1, 0),
        )
        weight = (
            s.get_value('alpha') * where(s.get_value('nodes.age', at='j') < JOINING_AGE, 1, 0)
            + (1 - s.get_value('alpha')) * old_with_young
        )
        return {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
            'weight': weight,
            'reset': {s.get_value('nodes.age', at='created'): 0},
        }

    def _build_system(self) -> System:
        """Return growth by the arrival of three-node graphlets, a tree of exponent rising with alpha."""
        nodes = VertexElement('nodes', age=1.0, space=NetworkSpace(nx.path_graph(2)))
        growth = Interaction(
            'growth',
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            laws=lambda s: [DynamicLaw(jumps={'arrive': {**arrive(s), 'weight': s.get_value('nodes.degree', at='j')}})],
        )
        graphlet = Interaction(
            'graphlet',
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            constants={'alpha': self.alpha},
            laws=lambda s: [DynamicLaw(jumps={'graphlet': self._get_graphlet(s)})],
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, [graphlet], label=self.label)


SYSTEM = 'graphlet_arrival'

# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/nodes/degree',
        name='degree',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=30.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-40.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = (
    GraphletArrivalSystem(random_state=0).prepare().simulate(horizon=np.arange(151) * 2.0, observers=[observer])
)

# %%
# Shares of small degrees
# -----------------------
# The shares of the nodes of degree 1 and 2 should follow `2 (2 - alpha) / 5` and `alpha (7 - alpha) / 15` of Filkov
# et al.: attaching by the centre makes more leaves, and attaching by a peripheral node more nodes of degree 2.

alphas = np.linspace(0.0, 1.0, 11)
ones, twos = [], []
for alpha in alphas:
    snapshot = GraphletArrivalSystem(alpha=alpha, random_state=0).prepare().simulate(horizon=1000).get_network(-1)
    degrees = np.bincount(np.concatenate([snapshot.sources, snapshot.targets]))
    ones.append(np.mean(degrees == 1))
    twos.append(np.mean(degrees == 2))
fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(alphas, ones, 'o', color='C0', label='degree 1')
axis.plot(alphas, 2 * (2 - alphas) / 5, color='C0')
axis.plot(alphas, twos, 's', color='C1', label='degree 2')
axis.plot(alphas, alphas * (7 - alphas) / 15, color='C1')
axis.set_xlabel('alpha, the share of peripheral attachments')
axis.set_ylabel('share of nodes')
axis.set_title('Simulated shares (marks) and theory (lines)')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and graphlets grow a tree with Filkov's degree shares, and
# the weight `alpha` moves with `set_params`.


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


check_system(GraphletArrivalSystem(random_state=0))

# Check that graphlets grow a tree with the degree shares `2 (2 - alpha) / 5` and `alpha (7 - alpha) / 15`.
for alpha in [0.0, 0.3, 1.0]:
    graph, _ = _final_graph(GraphletArrivalSystem(alpha=alpha), 1000)
    assert nx.is_tree(graph)
    assert graph.number_of_nodes() == 2002
    degrees = np.array([degree for _, degree in graph.degree])
    np.testing.assert_allclose(np.mean(degrees == 1), 2 * (2 - alpha) / 5, rtol=0.0, atol=0.03)
    np.testing.assert_allclose(np.mean(degrees == 2), alpha * (7 - alpha) / 15, rtol=0.0, atol=0.03)

# Check that the weight of the graphlet reads `alpha` of its interaction, which `set_params` moves.
built = GraphletArrivalSystem(alpha=0.0).prepare().system_
assert built.get_params()['graphlet__alpha'] == 0.0
trajectory = built.set_params(graphlet__alpha=1.0, random_state=0).prepare().simulate(horizon=_horizon(500, 500))
degrees = np.array([degree for _, degree in trajectory.get_network(-1).get_graph().degree])
np.testing.assert_allclose(np.mean(degrees == 2), 6 / 15, rtol=0.0, atol=0.05)
