"""
# Cognitive consistency

Agents talk about two topics and settle what they hear inside their own belief network, which links the topics to an
attitude and seeks consistency between them. Conversation pulls the valences of the topics together, and each mind
turns the shared valences into an attitude, so the population converges on the attitude of its initial majority
when everyone talks to everyone, while talk among neighbours lets local camps survive with a smooth front between
them.
"""

# %%
# Forty thinkers sit on a ring, each talking to its two nearest neighbours on either side, and 70 percent of them start
# in the positive state. The nodes carry their position on a circle as their `pos` attribute, and the blueprint shows
# the attitudes after 100 steps on a grey background, moderate positive attitudes along most of the ring and a
# surviving negative arc, joined by a smooth gradient.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.social.opinion_dynamics import NeighborhoodsInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

TOPICS = (0, 2)
COHERENCE = np.array([[0.0, 0.05, 0.0], [0.05, 0.0, -0.05], [0.0, -0.05, 0.0]])
SETTLED = 0.01
MAX_SETTLING = 1000
POSITIVE = (1.0, 1.0, -1.0)


class ThinkerView(AgentViewProtocol, Protocol):
    """View of an agent of the cognitive consistency system, with its states as attributes."""

    valences: Array
    attitude: float


class ThinkerElement(Element):
    """Agent of the cognitive consistency system.

    It holds the valences of the concepts of its belief network.

    Args:
        label:
            The label of the agent or group.

        valences:
            The initial valences of the concepts F1, X, and F2, between -1 and 1.

        attitude:
            The attitude of the agent, the valence of the concept X once the belief network settles.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'attitude', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        valences: npt.ArrayLike = 0.0,
        attitude: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.valences = valences
        self.attitude = attitude


def _settle_once(valences: Array, decay: float) -> Array:
    """Return the valences after one synchronous update.

    The update is that of the parallel constraint satisfaction network.
    """
    net = COHERENCE @ valences
    growth = np.where(net > 0, net * (1.0 - valences), net * (valences + 1.0))
    return valences * (1.0 - decay) + growth


def settle(valences: npt.ArrayLike, decay: float = 0.05) -> Array:
    """Return the valences of a belief network updated until they settle.

    The updates stop when no valence changes by more than 0.01.

    The network links the first concept to the second with weight 0.05 and the second to the third with weight
    -0.05. Every update decays a valence by `decay` and moves it towards 1 or -1 by its net input.

    Args:
        valences:
            The valences of the three concepts, between -1 and 1.

        decay:
            The fraction of every valence lost per update.

    Returns:
        valences:
            The settled valences.
    """
    current = np.asarray(valences, dtype=float)
    for _ in range(MAX_SETTLING):
        following = _settle_once(current, decay)
        if np.abs(following - current).max() < SETTLED:
            return following
        current = following
    return current


class ConversationsInteraction(NeighborhoodsInteraction):
    """Conversations of the cognitive consistency system.

    There is one per agent and step, the agents speaking in random order. A speaker talks to a random neighbour about F1
    or F2. The hearer averages its valence of the topic with the speaker's and settles its belief network, and its
    attitude is its valence of X.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of thinkers.

        phase:
            The phase of the step the conversations run in, or `None` for the default phase.

        decay:
            The fraction of every valence lost per update of the belief network.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str | None = None,
        decay: Annotated[object, RealSet.closed_open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label, target=target, phase=phase)
        self.decay = decay

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Let the first member speak to a random neighbour.

        The neighbour averages the topic and settles its beliefs.

        Args:
            members:
                The speaker, followed by its neighbours.

            system:
                The system view of the rule.
        """
        speaker, *neighbors = cast(list[ThinkerView], members)
        if not neighbors:
            return
        hearer = neighbors[int(system.random_state.integers(len(neighbors)))]
        topic = TOPICS[int(system.random_state.integers(len(TOPICS)))]
        valences = np.array(hearer.valences, dtype=np.float64)
        valences[topic] = (valences[topic] + np.asarray(speaker.valences, dtype=np.float64)[topic]) / 2
        settled = settle(valences, system.get_parameter('decay'))
        hearer.valences, hearer.attitude = settled, float(settled[1])


class CognitiveConsistencySystem(BaseSystem):
    """Agents whose attitudes spread by conversation and settle in a belief network.

    The belief network seeks consistency. The system has the group `thinkers`.

    Args:
        graph:
            The NetworkX graph, or `None` for a complete graph of 40 agents.

        positive:
            The share of agents that start in the positive state, F1 = X = 1 and F2 = -1, the others starting in the
            negative state.

        decay:
            The fraction of every valence lost per update of the belief network.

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
        - Lakkaraju and Speed 2019
        - Carmichael et al. 2019
    """

    _topics = ('opinion', 'agents', 'network', 'cognition')

    def __init__(
        self,
        *,
        graph: object = None,
        positive: float = 0.7,
        decay: float = 0.05,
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
        self.graph = graph
        self.positive = positive
        self.decay = decay

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        graph = self.graph
        graph = nx.complete_graph(40) if graph is None else graph
        size = nx.number_of_nodes(graph)
        signs = np.where(check_random_state(self.random_state).random(size) < self.positive, 1.0, -1.0)
        valences = signs[:, None] * np.array(POSITIVE)
        thinkers = ThinkerElement(
            'thinkers',
            valences=valences,
            attitude=valences[:, 1],
            n_members=size,
        )
        return System(
            self.label,
            elements=[thinkers],
            interactions=[ConversationsInteraction('talks', target='thinkers', decay=self.decay)],
            space=NetworkSpace(graph),
        )


SYSTEM = 'cognitive_consistency'
N_THINKERS, STEPS = 40, 100

ring = nx.watts_strogatz_graph(N_THINKERS, 4, 0.0, seed=0)
angles = 2 * np.pi * np.arange(N_THINKERS) / N_THINKERS
nx.set_node_attributes(
    ring,
    {node: (10 * np.cos(angle), 10 * np.sin(angle)) for node, angle in enumerate(angles)},
    'pos',
)
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/thinkers',
        name='thinkers',
        background=rrb.archetypes.GraphBackground(color=[110, 110, 110]),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = CognitiveConsistencySystem(graph=ring, positive=0.7, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Convergence on the majority
# ---------------------------
# On the complete graph the share of thinkers with a positive attitude should move to 1 when 70 percent start positive
# and to 0 when 30 percent do, within a few dozen steps, and the spread of the attitudes should vanish. On the ring,
# where agreement has to travel from neighbour to neighbour, the minority camp can survive as an arc, and the spread
# should level off above zero when it does.


def attitudes(graph, positive, seed=0):
    """Return the attitudes of the thinkers at every step."""
    system = CognitiveConsistencySystem(graph=graph, positive=positive, random_state=seed)
    trajectory = system.prepare().simulate(horizon=STEPS)
    return np.array([trajectory.get_agents('thinkers', frame).values['attitude'] for frame in range(STEPS + 1)])


fig, (shares, spread) = plt.subplots(1, 2, figsize=(10, 4))
for graph, name, style in ((None, 'complete graph', '-'), (ring, 'ring', '--')):
    for positive, color in ((0.7, 'C1'), (0.3, 'C0')):
        history = attitudes(graph, positive)
        label = f'{name}, {positive:.0%} positive'
        shares.plot((history > 0).mean(axis=1), style, color=color, label=label)
        spread.plot(history.std(axis=1), style, color=color, label=label)
shares.set_xlabel('step')
shares.set_ylabel('share with a positive attitude')
shares.set_title('The initial majority wins')
shares.legend(fontsize=8)
spread.set_xlabel('step')
spread.set_ylabel('standard deviation of the attitudes')
spread.set_title('Attitudes converge')
spread.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the thinkers agree with the initial majority and settling
# never raises the energy.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(CognitiveConsistencySystem(graph=ring, positive=0.7, random_state=0))

# A complete graph agrees on an attitude whose sign is that of the initial majority.
for positive, sign in [(0.8, 1.0), (0.2, -1.0)]:
    trajectory = _run(CognitiveConsistencySystem(positive=positive, random_state=0), 60)
    valences = _values(trajectory, 'thinkers', 'valences')
    assert np.sign(valences[:, 1]).tolist() == [sign] * len(valences)
    assert valences.std(axis=0).max() < 0.05
    assert np.abs(valences).max() <= 1

# Settling the belief network does not raise its energy and keeps valences in range.
coherence = np.array([[0.0, 0.05, 0.0], [0.05, 0.0, -0.05], [0.0, -0.05, 0.0]])
start = np.array([0.0, 0.5, 0.5])
settled = settle(start)
assert -settled @ coherence @ settled <= -start @ coherence @ start
assert np.abs(settled).max() <= 1
