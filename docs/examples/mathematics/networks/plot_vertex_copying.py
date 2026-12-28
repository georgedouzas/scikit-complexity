"""
# Vertex-copying growth

Every step a node joins with three edges, each copying an edge of a random prototype with probability 0.8 and joining
a random node otherwise. A node is copied in proportion to its number of neighbours, so hubs emerge, bright by their
degree, without any node reading degrees.
"""

# %%
# The network starts complete on four nodes and grows to 304 nodes, logged every second step. The graph view places
# the nodes with its force layout and colors them by degree.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.mathematics.growth import BarabasiAlbertSystem
from shared.mathematics.networks import VertexElement
from skcomplex.analysis import distribution
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, neighbors
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable

SMALLEST_DEGREE = 1e-9


class CopyingVertexElement(VertexElement):
    """Node of a vertex-copying network.

    The node holds the inverse of its degree for the copying of its edges.

    Args:
        label:
            The label of the node group.

        age:
            The number of steps since the node joined.

        degree:
            The number of edges of the node.

        inverse:
            The inverse of the degree, which only the neighbours of the node read.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    def __init__(
        self,
        label: str,
        *,
        age: float = 0.0,
        degree: float = 0.0,
        inverse: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, age=age, degree=degree, space=space)
        self.inverse = inverse


class VertexCopyingSystem(BaseSystem):
    """Vertex-copying growth.

    New nodes copy the edges of existing nodes and make a heavy-tailed degree.

    Every step a node joins with `edges` edges, each to a random node with probability `randomness` and otherwise to a
    random neighbour of a random prototype, which favours nodes of high degree without reading degrees. After `t` steps
    the network holds `seed_nodes + t` nodes. The system has the groups `nodes` and `links` and the arrival `growth`.

    Args:
        edges:
            The number of edges of every new node.

        randomness:
            The probability that an edge joins a random node instead of copying.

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
        - Kleinberg et al. 1999
        - Krapivsky and Redner 2005
        - Ramasco 2020
    """

    _topics = ('network', 'growth', 'copying', 'scale-free')

    def __init__(
        self,
        *,
        edges: int = 3,
        randomness: float = 0.2,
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
        self.randomness = randomness
        self.seed_nodes = seed_nodes

    def _get_arrival(self, s: SimpleNamespace) -> dict[str, object]:
        """Return the arrival of a node of age 0 that copies the edges of `edges` nodes drawn by their neighbours.

        A candidate is drawn with the weight `r + (1 - r) sum 1 / (k_j + 1)` over its neighbours `j`, so a node the
        newcomer reaches through a random neighbour is drawn more often the more neighbours of low degree it has.
        """
        weight = s.get_value('randomness') + (1 - s.get_value('randomness')) * neighbors(
            s.get_value('nodes.other', at='j').inverse,
        )
        return {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): self.edges},
            'weight': weight,
            'reset': {s.get_value('nodes.age', at='created'): 0},
        }

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        nodes = CopyingVertexElement('nodes', age=1.0, space=NetworkSpace(nx.complete_graph(self.seed_nodes)))
        growth = Interaction(
            'growth',
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            constants={'randomness': self.randomness},
            laws=lambda s: [DynamicLaw(jumps={'arrive': self._get_arrival(s)})],
        )
        inverse = Interaction(
            'inverse',
            laws=lambda s: [
                DynamicLaw(target=s.get_value('nodes.inverse'), update=1 / (neighbors(1) + SMALLEST_DEGREE)),
            ],
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, [inverse], label=self.label)


SYSTEM = 'vertex_copying'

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
trajectory = VertexCopyingSystem(random_state=0).prepare().simulate(horizon=np.arange(151) * 2.0, observers=[observer])

# %%
# Degree tails
# ------------
# Copying should give a heavy tail of degrees that widens as the copying share grows, while joining random nodes alone,
# `randomness = 1`, should give the thin, exponential tail of random attachment.

fig, axis = plt.subplots(figsize=(6, 4))
for randomness in (1.0, 0.5, 0.1):
    run = VertexCopyingSystem(randomness=randomness, random_state=0).prepare().simulate(horizon=np.arange(4) * 1000.0)
    snapshot = run.get_network(-1)
    ccdf = distribution(np.bincount(np.concatenate([snapshot.sources, snapshot.targets])), kind='ccdf')
    values, shares = ccdf.support, ccdf.survival
    axis.loglog(values, shares, 'o', markersize=3, label=f'randomness {randomness}')
axis.set_xlabel('degree k')
axis.set_ylabel('P(K >= k)')
axis.set_title('Copying edges grows hubs')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and copying edges makes hubs that random attachment lacks.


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


check_system(VertexCopyingSystem(random_state=0))

# Check that copying edges gives a much larger largest degree than joining random nodes.
copied, _ = _final_graph(VertexCopyingSystem(randomness=0.1), 1000)
uniform, _ = _final_graph(VertexCopyingSystem(randomness=1.0), 1000)
largest = max(degree for _, degree in copied.degree)
assert largest > 2 * max(degree for _, degree in uniform.degree)

# Check that the growth system starts with its seed network.
system = VertexCopyingSystem().prepare().system_
assert system.components[0].space is system.space
assert system.components[1].space.kind == 'edges'
