"""
# Influentials

A belief diffusion system with influentials: everyone on a grid weighs four levels of caring about an issue, from not
at all to passionately, and every step adds the influence of each neighbour to the weight of the level that neighbour
cares at. Beliefs lock in as the weights grow, so the grid freezes into patches of agreement. A handful of influentials
who care passionately and weigh more with their neighbours enlarge the passionate patches around them, and a news
report that nudges everyone towards passion sweeps almost the whole population.
"""

# %%
# Four hundred people fill a 20 by 20 torus with weights drawn uniformly on 0 to 4, and ten influentials weigh three
# times as much as the others. The blueprint shows how much everyone cares after 20 steps, from not at all (purple) to
# passionately (yellow), frozen into patches.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

N_LEVELS = 4
PASSIONATE = 3
LEARNING = 1.0


@runtime_checkable
class BelieverView(AgentViewProtocol, Protocol):
    """View of an agent of the influentials system, with its `belief` and `caring`."""

    belief: Array
    caring: float


class BelieverElement(Element):
    """Agent of the belief diffusion system.

    It holds the weights it gives to four levels of caring about an issue. The levels are not caring at all, caring
    less, caring a bit, and caring passionately. An agent cares at the level of its largest weight. In
    `InfluentialsSystem`, the interaction `learning` adds every step its increment `learning` times the influence of
    every neighbour, which it holds per agent, to the weight of the level the neighbour cares at, a tie broken at
    random, and the interaction `caring` sets the level of caring.

    Args:
        label:
            The label of the agent or group.

        belief:
            The initial weights of the four levels.

        caring:
            The initial level of caring, the index of the largest weight.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'caring', 'color_range': (0.0, 3.0)})

    def __init__(
        self,
        label: str,
        *,
        belief: npt.ArrayLike = 0.0,
        caring: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.belief = belief
        self.caring = caring


class BeliefLearningInteraction(Interaction):
    """Learning of beliefs from neighbours, each weighed by its influence.

    Every agent adds to the weight of the level every neighbour cares at, a tie broken at random, the increment
    `learning` times the influence of that neighbour, so an influential neighbour sways an agent more than an ordinary
    one. The agents learn one after the other, in a random order, each from the beliefs its neighbours hold then.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of believers.

        learning:
            The increment of a weight per unit of influence.

        influence:
            The influence of every agent on the beliefs of its neighbours.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        learning: Annotated[float, RealSet.closed_open(0, oo)] = LEARNING,
        influence: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.learning = learning
        self.influence = influence

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the learning of every agent as its rule.

        Args:
            context:
                The namespace of the believers.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._learn)]

    @staticmethod
    def _learn(agent: BelieverView, system: SystemViewProtocol) -> None:
        """Add to the weights of an agent the influence of every neighbour on the level the neighbour cares at."""
        belief = np.array(agent.belief, dtype=np.float64)
        for neighbor in (item for item in agent.get_neighbors() if isinstance(item, BelieverView)):
            weights = np.asarray(neighbor.belief, dtype=np.float64)
            levels = np.flatnonzero(weights == weights.max())
            belief[levels[int(system.random_state.integers(len(levels)))]] += system.get_parameter(
                'learning',
            ) * system.get_parameter('influence', neighbor)
        agent.belief = belief


class InfluentialsSystem(BaseSystem):
    """The belief diffusion system with influentials.

    The influentials care passionately and weigh more with their neighbours. Every cell of a torus holds one agent whose
    weights start uniform on 0 to 4. Every agent in turn, in a random order, learns from its neighbours and then sets
    its level of caring. The interaction `learning` holds the influence of every agent. The system has the group
    `people`.

    Args:
        shape:
            The number of columns and rows of the grid.

        n_influentials:
            The number of influentials, chosen at random.

        influence:
            The influence of an influential, the others having influence 1.

        news_report:
            Whether a news report adds one to every agent's weight of caring passionately at the start.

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
        - Chesney 2021
    """

    _topics = ('opinion', 'agents', 'grid', 'influentials')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        n_influentials: int = 10,
        influence: float = 3.0,
        news_report: bool = False,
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
        self.shape = shape
        self.n_influentials = n_influentials
        self.influence = influence
        self.news_report = news_report

    @staticmethod
    def _update_care(agent: BelieverView, system: SystemViewProtocol) -> None:
        """Set the level an agent cares at, the index of its largest weight."""
        del system
        agent.caring = float(np.argmax(agent.belief))

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        size = self.shape[0] * self.shape[1]
        belief = rng.integers(0, 5, (size, N_LEVELS)).astype(float)
        belief[:, PASSIONATE] += float(self.news_report)
        chosen = rng.choice(size, self.n_influentials, replace=False)
        belief[chosen, PASSIONATE] = belief[chosen].max(axis=1) + 1
        weights = np.ones(size)
        weights[chosen] = self.influence
        space = LatticeSpace((self.shape[0], self.shape[1]), boundary='periodic', capacity=1)
        x, y = np.array([(column, row) for column in range(self.shape[0]) for row in range(self.shape[1])]).T
        people = BelieverElement(
            'people',
            belief=belief,
            caring=belief.argmax(axis=1).astype(float),
            values={'x': x, 'y': y},
            n_members=size,
            space=space,
        )
        learning = BeliefLearningInteraction('learning', target='people', influence=weights)
        caring = Interaction(
            'caring',
            roles={'target': 'people'},
            laws=lambda s: [UpdateLaw(s.target, self._update_care)],
        )
        return System(self.label, elements=[people], interactions=[learning, caring], space=space)


SYSTEM = 'influentials'
STEPS = 20
LEVELS = ('not at all', 'less', 'a bit', 'passionately')

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = InfluentialsSystem(influence=3.0, random_state=0).prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Locking in, influence, and news
# -------------------------------
# The share of people at each level should change quickly at first and then freeze as the weights grow, with the
# passionate level gaining most because the influentials push it. Over three runs at each influence, the final share
# caring passionately should grow with the weight of the influentials, and a news report that adds one to everyone's
# passionate weight at the start should carry it close to the whole population.


def shares(trajectory, frame):
    """Return the share of people at each level of caring at a frame."""
    caring = trajectory.get_agents('people', frame).values['caring'].astype(int)
    return np.bincount(caring, minlength=len(LEVELS)) / len(caring)


def passionate(influence, news_report):
    """Return the mean final share of people caring passionately over three runs."""
    finals = []
    for seed in range(3):
        system = InfluentialsSystem(influence=influence, news_report=news_report, random_state=seed)
        run = system.prepare().simulate(horizon=STEPS)
        finals.append(shares(run, STEPS)[-1])
    return np.mean(finals)


history = np.array([shares(trajectory, frame) for frame in range(STEPS + 1)])
influences = np.array([1.0, 2.0, 3.0, 5.0, 10.0])
fig, (levels, sweep) = plt.subplots(1, 2, figsize=(10, 4))
for index, level in enumerate(LEVELS):
    levels.plot(trajectory.times, history[:, index], color=f'C{index}', label=level)
levels.set_xlabel('step')
levels.set_ylabel('share of people')
levels.set_title('Beliefs lock in within a few steps')
levels.legend(title='caring')
for news_report, color in ((False, 'C0'), (True, 'C1')):
    label = 'with a news report' if news_report else 'without a news report'
    sweep.plot(
        influences,
        [passionate(influence, news_report) for influence in influences],
        'o-',
        color=color,
        label=label,
    )
sweep.set_ylim(0, 1)
sweep.set_xscale('log')
sweep.set_xlabel('influence of the influentials')
sweep.set_ylabel('final share caring passionately')
sweep.set_title('Influentials and news spread passion')
sweep.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and beliefs grow by the neighbours of every agent and
# influentials raise the passionate share.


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


check_system(InfluentialsSystem(influence=3.0, random_state=0))

# Beliefs grow by eight neighbours per agent and influentials pull agents to caring passionately.
plain = _run(InfluentialsSystem(n_influentials=0, random_state=0), 20)
total = [_values(plain, 'people', 'belief', frame).sum() for frame in (0, 1)]
assert total[1] - total[0] == 8 * 400
swayed = _run(InfluentialsSystem(n_influentials=40, random_state=0), 20)
passionate = [(_values(trajectory, 'people', 'caring') == 3).mean() for trajectory in (plain, swayed)]
assert passionate[1] > passionate[0]

# The learning holds its increment, followed after `set_params`.
plain = InfluentialsSystem(n_influentials=0, random_state=0).prepare().system_
assert plain.get_params()['learning__learning'] == 1.0
trajectory = _run(plain.set_params(learning__learning=2.0), 1)
total = [_values(trajectory, 'people', 'belief', frame).sum() for frame in (0, 1)]
assert total[1] - total[0] == 2 * 8 * 400

# The learning holds the influence of every agent.
plain = InfluentialsSystem(n_influentials=0, random_state=0).prepare().system_
assert np.shape(plain.get_params()['learning__influence']) == (400,)
trajectory = _run(plain.set_params(learning__influence=np.full(400, 3.0)), 1)
total = [_values(trajectory, 'people', 'belief', frame).sum() for frame in (0, 1)]
assert total[1] - total[0] == 3 * 8 * 400
