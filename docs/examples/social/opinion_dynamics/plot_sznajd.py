"""
# Sznajd system

Sznajd-Weron and Sznajd's "united we stand, divided we fall": a pair of neighbours who agree convinces all their
other neighbours. Agreeing pairs grow domains fast, and the population ends in consensus. Which opinion wins is
decided almost entirely by the initial majority, so the probability that opinion 1 wins jumps from 0 to 1 as its
initial share crosses one half.
"""

# %%
# The people sit on a 15 by 15 periodic lattice and half of them start with opinion 1. The nodes keep their lattice
# coordinates as their `pos` attribute, so the graph view draws them on the lattice, on a grey background. The
# blueprint shows the opinions after three steps, when growing domains of agreement compete for the lattice.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from shared.social.opinion_dynamics import NeighborhoodsInteraction, get_shares
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


@runtime_checkable
class PersuaderView(AgentViewProtocol, Protocol):
    """View of an agent of the Sznajd system.

    Its states and parameters are attributes.
    """

    opinion: float


class PersuaderElement(Element):
    """Agent of the Sznajd system, who convinces the neighbours of an agreeing pair.

    A step of an agent picks a random neighbour, and when both share an opinion every neighbour of either adopts it.
    On a ring this is the original one-dimensional rule, where the pair convinces the two agents beside it.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, 0 or 1.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class PersuasionInteraction(NeighborhoodsInteraction):
    """Persuasion of the Sznajd system.

    An agreeing pair of neighbours convinces the neighbours of both. Every step every agent, in random order, picks a
    random neighbour, and when both share an opinion every neighbour of either adopts it. On a ring this is the original
    one-dimensional rule, where the pair convinces the two agents beside it.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of persuaders.

        phase:
            The phase of the step the persuasion runs in, or `None` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str | None = None,
    ) -> None:
        super().__init__(label, target=target, phase=phase)

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Convince the neighbours of the first member and of a random neighbour of it.

        This happens when the two agree.

        Args:
            members:
                The persuader, followed by its neighbours.

            system:
                The system view of the rule.
        """
        agent, *neighbors = cast(list[PersuaderView], members)
        if not neighbors:
            return
        partner = neighbors[int(system.random_state.integers(len(neighbors)))]
        if partner.opinion != agent.opinion:
            return
        for other in [*neighbors, *partner.get_neighbors()]:
            if isinstance(other, PersuaderView):
                other.opinion = agent.opinion


class SznajdSystem(BaseSystem):
    """The Sznajd system, where agreeing pairs of agents convince their neighbours.

    The system has the group `people` and the persuasion `persuasion`.

    Args:
        graph:
            The NetworkX graph, or `None` for a ring of 50 agents.

        share:
            The probability that each agent starts with opinion 1, so the share that starts with it fluctuates
            around this value.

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
        - Sznajd-Weron and Sznajd 2000
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('opinion', 'agents', 'network', 'consensus')

    def __init__(
        self,
        *,
        graph: object = None,
        share: float = 0.5,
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
        self.share = share

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        graph = self.graph
        graph = nx.cycle_graph(50) if graph is None else graph
        size = nx.number_of_nodes(graph)
        people = PersuaderElement(
            'people',
            opinion=get_shares(size, self.share, self.random_state),
            n_members=size,
        )
        return System(
            self.label,
            elements=[people],
            interactions=[PersuasionInteraction('persuasion', target='people')],
            space=NetworkSpace(graph),
        )


SYSTEM = 'sznajd'
STEPS = 30

lattice = nx.convert_node_labels_to_integers(nx.grid_2d_graph(15, 15, periodic=True), label_attribute='pos')
blueprint = rrb.Blueprint(
    rrb.GraphView(origin='/people', name='people', background=rrb.archetypes.GraphBackground(color=[110, 110, 110])),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = SznajdSystem(graph=lattice, share=0.5, random_state=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=3)

# %%
# Consensus and the exit probability
# ----------------------------------
# Every run should reach consensus within a few dozen steps. Over ten runs at each initial share, the probability
# that the final consensus is opinion 1, the exit probability, should be close to a step function at one half, as
# Stauffer and co-authors found for the Sznajd system on the square lattice, rather than the straight line of the
# voter system.


def run(share, seed):
    """Return the share of opinion 1 after every step of a run."""
    trajectory = SznajdSystem(graph=lattice, share=share, random_state=seed).prepare().simulate(horizon=STEPS)
    return np.array([trajectory.get_agents('people', frame).values['opinion'].mean() for frame in range(STEPS + 1)])


shares = np.linspace(0.3, 0.7, 9)
fig, (series, exit_probability) = plt.subplots(1, 2, figsize=(10, 4))
for seed in range(5):
    series.plot(run(0.5, seed), color='C0', alpha=0.6)
series.set_xlabel('step')
series.set_ylabel('share of opinion 1')
series.set_title('Five runs from a balanced start')
wins = [np.mean([run(share, seed)[-1] > 0.5 for seed in range(10)]) for share in shares]
exit_probability.plot(shares, wins, 'o-', label='Sznajd, 10 runs each')
exit_probability.plot([0, 1], [0, 1], 'k:', label='voter system')
exit_probability.set_xlim(0.25, 0.75)
exit_probability.set_xlabel('initial share of opinion 1')
exit_probability.set_ylabel('probability that opinion 1 wins')
exit_probability.set_title('The initial majority wins')
exit_probability.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a small ring ends with one opinion.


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


check_system(SznajdSystem(graph=lattice, share=0.5, random_state=2))

# The Sznajd system on a small ring ends with one opinion.
trajectory = _run(SznajdSystem(graph=nx.cycle_graph(30), random_state=0), 300)
assert len(set(_values(trajectory, 'people', 'opinion').tolist())) == 1
