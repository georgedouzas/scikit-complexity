"""
# Minority game

An odd number of agents repeatedly choose one of two sides, and those on the minority side win. Each agent holds two
fixed strategies, which map the last `m` winning sides to an action, and plays the one that would have won most
often. The attendance fluctuates around zero, and its volatility depends only on `alpha = 2^m / N`: herding makes it
larger than for random play when the agents remember little, and coordination makes it much smaller near
`alpha_c ~ 0.34`.
"""

# %%
# Fifty-one agents with memory `m = 4`, so `alpha ~ 0.31`, play 300 rounds. The blueprint shows the attendance
# `A = sum_i a_i`, the number of agents on the `+1` side minus those on the `-1` side.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, ZZ
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system, expect_error
from shared.economics.learning import PayoffLearningInteraction
from shared.general.agents import ChoiceInteraction, EvolutionInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import AgentView, BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import IntArray, Observable, Role, check_random_state

MAX_SEED = 2**31


@dataclass(frozen=True)
class _GameState:
    """History and strategy tables of a run.

    The game keeps them in the storage of the system.

    Args:
        history:
            The code of the last outcomes.

        tables:
            The table of every strategy code met so far.
    """

    history: int
    tables: Mapping[float, IntArray] = field(default_factory=dict)


class MinorityPlayerView(AgentViewProtocol, Protocol):
    """Player as the minority game sees it, with its strategies, action, and wealth.

    It reads its `first` and `second` strategies, their scores `first_score` and `second_score`, the `strategy` it
    plays, 0 for the first and 1 for the second, its last `action`, and its `wealth`.
    """

    first: float
    second: float
    first_score: float
    second_score: float
    strategy: float
    action: float
    wealth: float


class MinorityPlayerElement(Element):
    """Agent of the minority game, who holds two strategies and plays the one it chose.

    Args:
        label:
            The label of the agent or group.

        first:
            The code of the first strategy.

        second:
            The code of the second strategy.

        first_score:
            The virtual score of the first strategy, the number of times it would have been in the minority.

        second_score:
            The virtual score of the second strategy.

        strategy:
            The strategy played, 0 for the first and 1 for the second.

        action:
            The last action, `+1` or `-1`.

        wealth:
            The net number of times the agent was in the minority.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Annotated[object, NN] = 0.0,
        second: Annotated[object, NN] = 1.0,
        first_score: object = 0.0,
        second_score: object = 0.0,
        strategy: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        action: Annotated[object, ZZ] = 0.0,
        wealth: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.first = first
        self.second = second
        self.first_score = first_score
        self.second_score = second_score
        self.strategy = strategy
        self.action = action
        self.wealth = wealth


def strategy_table(code: float, memory: int) -> IntArray:
    """Return the table of a minority game strategy.

    It holds the bit the strategy plays after each of the `2^m` histories. A table has `2^m` bits, too many to store as
    one number beyond small memories, so a strategy is stored as the integer code that seeds a generator of its table.

    Args:
        code:
            The integer code of the strategy.

        memory:
            The memory `m`, the number of past outcomes the strategy reads.

    Returns:
        table:
            The bit of the strategy for every history, from 0 to `2^m - 1`.
    """
    return np.random.default_rng(int(code)).integers(0, 2, 2**memory)


class MinorityGameInteraction(Interaction):
    """Rounds of the minority game of Challet and Zhang.

    The agents on the minority side win. Every round each agent plays the action, `+1` or `-1`, that its chosen strategy
    assigns to the last `m` winning sides, the strategy of higher virtual score that a `ChoiceInteraction` of rule
    `'best'` chooses before. The side with fewer agents wins, and every agent on it gains one point and every other
    loses one. The game reports the attendance `A = sum_i a_i` and the code of the history the strategies read, so a
    cumulative `PayoffLearningInteraction` gives every strategy one virtual point when it would have played the winning
    side, by the payoff `payoff`. The volatility `sigma^2 / N` of the attendance has a minimum below the value of random
    play near `alpha = 2^m / N ~ 0.34`.

    Args:
        label:
            The label of the interaction.

        players:
            The path of the group of agents.

        memory:
            The memory `m`, the number of past winning sides the strategies read.

        phase:
            The phase the rounds run in, or `''` for the default phase.
    """

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('attendance', 'history')

    def __init__(
        self,
        label: str,
        *,
        players: Role,
        memory: int = 3,
        phase: str = '',
    ) -> None:
        super().__init__(label)
        self.players = players
        self.memory = memory
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rules of the system as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context, update=self._play, label=self.phase)]

    def _get_table(self, code: float, system: SystemView) -> IntArray:
        """Return the table of a strategy, cached for the run in the state of the game."""
        state = self._get_state(system)
        if code not in state.tables:
            state = replace(state, tables={**state.tables, code: strategy_table(code, self.memory)})
            system.storage['game'] = state
        return state.tables[code]

    def _get_state(self, system: SystemView) -> _GameState:
        """Return the state of the game in the storage of the system.

        The first round starts a random history.
        """
        state = system.storage.get('game')
        if not isinstance(state, _GameState):
            state = _GameState(int(system.random_state.integers(2**self.memory)))
            system.storage['game'] = state
        return state

    def _play(self, system: SystemView) -> None:
        """Play one round, pay the agents, and update and report the history.

        Args:
            system:
                The system.
        """
        agents = cast(list[MinorityPlayerView], system.get_agents('players'))
        history = self._get_state(system).history
        for agent in agents:
            code = agent.second if agent.strategy else agent.first
            agent.action = float(2 * int(self._get_table(code, system)[history]) - 1)
        attendance = sum(agent.action for agent in agents)
        winner = -1 if attendance > 0 else 1
        for agent in agents:
            agent.wealth += agent.action * winner
        state = self._get_state(system)
        system.storage['game'] = replace(state, history=(2 * history + (winner > 0)) % 2**self.memory)
        system.report('attendance', attendance)
        system.report('history', float(history))

    def _get_payoff(self, agent: MinorityPlayerView, system: SystemView, option: int) -> float:
        """Return the virtual payoff of a strategy of an agent in the last round.

        It is `+1` if it played the winning side.

        Args:
            agent:
                The agent.

            system:
                The system view of the rule that reads the payoff.

            option:
                The strategy, 0 for the first and 1 for the second.

        Returns:
            payoff:
                `+1` when the strategy would have played the winning side, or `-1`.
        """
        history = int(system.get_history(f'{self.label}.history', 1)[-1])
        winner = -1 if system.get_history(f'{self.label}.attendance', 1)[-1] > 0 else 1
        code = agent.second if option else agent.first
        return float((2 * int(strategy_table(code, self.memory)[history]) - 1) * winner)


class MinorityGameSystem(BaseSystem):
    """The minority game of an odd number of agents with two random strategies each.

    The system has the group `players`, the choice `choice` of the strategy of higher virtual score, the interaction
    `game`, which reports the attendance `game.attendance`, the cumulative reinforcement `scoring` of the virtual
    scores, and in the evolutionary version the truncation `evolution`, which gives the poorest agents new random
    strategies and no wealth every `period` rounds.

    Args:
        n_agents:
            The number of agents, odd so that there is always a minority.

        memory:
            The memory `m` of the strategies, so `alpha = 2^m / N`.

        evolutionary:
            Whether every `period` rounds the poorest agents take new random strategies.

        period:
            The number of rounds between two evolutions of the evolutionary version.

        fraction:
            The fraction of poorest agents that take new strategies at an evolution.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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

    Raises:
        ValueError:
            The number of agents is even.

    References:
        - Challet and Zhang 1997
        - Yakovenko and Rosser 2009
        - Carmichael and Hadzikadic 2019 ch. 9
    """

    _topics = ('minority game', 'agents', 'inductive reasoning', 'evolution')

    def __init__(
        self,
        *,
        n_agents: int = 101,
        memory: int = 3,
        evolutionary: bool = False,
        period: int = 50,
        fraction: float = 0.1,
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
        self.n_agents = n_agents
        self.memory = memory
        self.evolutionary = evolutionary
        self.period = period
        self.fraction = fraction

    def _check(self) -> None:
        """Raise an error for a number of agents the system cannot take.

        Raises:
            ValidationError:
                The number of agents is even, named in the message.
        """
        super()._check()
        if self.n_agents % 2 == 0:
            error_msg = f'The n_agents of the system {self.label!r} must be odd, not {self.n_agents!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        codes = check_random_state(self.random_state).integers(MAX_SEED, size=(2, self.n_agents)).astype(float)
        players = MinorityPlayerElement('players', first=codes[0], second=codes[1], n_members=self.n_agents)
        choice = ChoiceInteraction(
            'choice',
            target='players',
            state='strategy',
            options=(0.0, 1.0),
            utility=lambda agent, system, option: agent.second_score if option else agent.first_score,
            rule='best',
            schedule='synchronous',
            phase='choose',
        )
        game = MinorityGameInteraction('game', players='players', memory=self.memory, phase='play')
        scoring = PayoffLearningInteraction(
            'scoring',
            target='players',
            scores=('first_score', 'second_score'),
            payoff=game._get_payoff,
            rule='cumulative',
            schedule='synchronous',
            phase='score',
        )
        evolution = EvolutionInteraction(
            'evolution',
            target='players',
            strategy=('first', 'second'),
            fitness='wealth',
            replacement='truncation',
            fraction=self.fraction,
            mutation=1.0,
            change='any',
            alphabet=MAX_SEED,
            period=self.period,
            reset={'first_score': 0.0, 'second_score': 0.0, 'wealth': 0.0},
            phase='score',
        )
        return System(
            self.label,
            elements=[players],
            interactions=[choice, game, scoring, *([evolution] if self.evolutionary else [])],
            solver=MesaSolver(
                phases={'choose': {'laws': ['choose']}, 'play': {'laws': ['play']}, 'score': {'laws': ['score']}},
            ),
        )


SYSTEM = 'minority_game'
N, ROUNDS, TRANSIENT = 51, 300, 100

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters/game.attendance',
        name='attendance A',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
system = MinorityGameSystem(n_agents=N, memory=4, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=ROUNDS)

# %%
# Volatility against alpha
# ------------------------
# Random play gives `sigma^2 / N = 1`. The volatility of the attendance after a transient, for memories from 1 to 7,
# should lie above one for small `alpha`, dip to a minimum near `alpha_c ~ 0.34`, and approach one again for large
# `alpha`, the curve of Savit, Manuca, and Riolo. The evolutionary version, where every 50 rounds the poorest tenth of
# the agents take new strategies, keeps the volatility low.


def volatility(memory, **options):
    """Return `sigma^2 / N` of the attendance after the transient."""
    run = MinorityGameSystem(n_agents=N, memory=memory, **options, random_state=0).prepare().simulate(horizon=ROUNDS)
    attendance = run.get_values('game.attendance')
    return attendance[TRANSIENT:].var() / N


memories = np.arange(1, 8)
alphas = 2.0**memories / N
fig, (series, curve) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('game.attendance'), lw=0.8)
series.set_xlabel('round')
series.set_ylabel('attendance A')
series.set_title('Attendance for m = 4')
curve.loglog(alphas, [volatility(memory) for memory in memories], 'o-', label='minority game')
curve.loglog(alphas, [volatility(memory, evolutionary=True) for memory in memories], 's--', label='evolutionary')
curve.axhline(1, color='grey', linestyle=':', label='random play')
curve.axvline(0.34, color='black', linestyle='--', lw=0.8, label='alpha_c ~ 0.34')
curve.set_xlabel('alpha = 2^m / N')
curve.set_ylabel('sigma^2 / N')
curve.set_title('Volatility of the attendance')
curve.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. The volatility exceeds random play for small `alpha` and falls below it near
# `alpha_c`, and the payoff learning that the players use moves, accumulates, and reinforces scores as its rules say.


check_system(MinorityGameSystem(n_agents=N, memory=4, random_state=0))


def _volatility(memory, n_agents=51, **options):
    """Return `sigma^2 / N` of the attendance of a minority game after a transient."""
    built = MinorityGameSystem(n_agents=n_agents, memory=memory, random_state=0, **options).prepare().system_
    attendance = built.set_params(random_state=0).prepare().simulate(horizon=400).get_values('game.attendance')
    return attendance[100:].var() / n_agents


assert _volatility(1) > 1
assert _volatility(4) < 0.6
assert _volatility(4, evolutionary=True, period=50) < 1

# The payoff learning that the players use, on its own, on learners of two options.


class LearnerView(AgentView):
    """View of a learner, with its choice, the scores of its two options, and its value of option 1."""

    choice: float
    first: float
    second: float
    value: float


class LearnerElement(Element):
    """Member with a choice, the scores of two options, and a value of option 1."""

    def __init__(
        self,
        label: str,
        *,
        choice: float = 0.0,
        first: float = 0.0,
        second: float = 0.0,
        value: float = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.choice = choice
        self.first = first
        self.second = second
        self.value = value

    @classmethod
    def _get_view(cls) -> type[LearnerView]:
        """Return the view of a learner, which types its states."""
        return LearnerView


class PoolElement(Element):
    """Member whose scores of several options are the components of one vector state."""

    def __init__(self, label: str, *, scores: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.scores = scores


def _learn(interactions, values, size, until):
    """Return the trajectory of a group of learners bound to interactions."""
    group = LearnerElement('learners', n_members=size, **values)
    return System(elements=[group], interactions=interactions, random_state=0).prepare().simulate(horizon=until)


def _agent_payoff(agent, system, index):
    """Return the value of option 1 for option 1 and one for option 0."""
    return agent.value if index == 1 else 1.0


def _scarce_payoff(agent, system, index):
    """Return a payoff of option 1 while no learner has scored it yet, and zero otherwise."""
    scored = sum(learner.second for learner in system.get_agents('target', LearnerView))
    return float(index == 1 and scored == 0)


SCORES = ('first', 'second')

reinforcement = PayoffLearningInteraction(
    'reinforcement',
    target='learners',
    scores=SCORES,
    payoff=lambda s, index: s.target.value * index,
    rate=0.25,
)
learned = _learn([reinforcement], {'value': np.array([2.0, 4.0])}, 2, 5)
assert np.allclose(learned.get_values('learners.first'), 0.0)
assert np.allclose(learned.get_values('learners.second'), np.outer(1 - 0.75 ** np.arange(6), [2.0, 4.0]))

reinforcement = PayoffLearningInteraction(
    'reinforcement',
    target='learners',
    scores=SCORES,
    payoff=_agent_payoff,
    rate=0.5,
    schedule='synchronous',
)
choice = ChoiceInteraction(
    'choice',
    target='learners',
    state='choice',
    options=(0, 1),
    utility=lambda agent, system, option: agent.second if option == 1 else agent.first,
    rule='best',
    schedule='synchronous',
)
frame = _learn([reinforcement, choice], {'value': np.array([0.5, 3.0])}, 2, 4).get_agents('learners', 4).values
assert frame['choice'].tolist() == [0.0, 1.0]
assert np.allclose(frame['second'], [0.5 * (1 - 0.5**4), 3.0 * (1 - 0.5**4)], rtol=1e-6, atol=1e-12)

reinforcement = PayoffLearningInteraction(
    'reinforcement',
    target='learners',
    scores=SCORES,
    payoff=lambda s, index: s.target.value * (index + 1),
    rule='cumulative',
)
learned = _learn([reinforcement], {'value': np.array([2.0, 4.0])}, 2, 3)
assert np.allclose(learned.get_values('learners.second')[-1], [12.0, 24.0])

reinforcement = PayoffLearningInteraction(
    'reinforcement',
    target='pool',
    scores='scores',
    payoff=lambda agent, system, index: float(index),
    rate=0.5,
    schedule='synchronous',
)
pool = PoolElement('pool', scores=np.zeros((1, 4)), n_members=1)
pool = System(elements=[pool], interactions=[reinforcement], random_state=0)
scores = np.array(pool.prepare().simulate(horizon=2).get_agents('pool', 2).values['scores'].tolist(), dtype=float)
assert np.allclose(scores.ravel(), [0.0, 0.75, 1.5, 2.25], rtol=1e-6, atol=1e-12)

for arguments, message in (
    ({'rule': 'median'}, 'Unknown rule'),
    ({'scores': 'first'}, 'sequence of state names'),
    ({'scores': ()}, 'sequence of state names'),
    ({'payoff': 1.0}, 'must be callable'),
    ({'schedule': 'parallel'}, 'Unknown schedule'),
):
    values = {'target': 'learners', 'scores': SCORES, 'payoff': lambda s, k: k, **arguments}
    with expect_error(ValidationError, message):
        PayoffLearningInteraction('reinforcement', **values).prepare()

reinforcement = PayoffLearningInteraction(
    'reinforcement',
    target='learners',
    scores=SCORES,
    payoff=lambda s, index: s.target.value,
    rate=0.5,
    chosen='choice',
)
learned = _learn([reinforcement], {'value': 2.0, 'choice': np.array([0.0, 1.0])}, 2, 1)
assert learned.get_values('learners.first')[-1].tolist() == [1.0, 0.0]
assert learned.get_values('learners.second')[-1].tolist() == [0.0, 1.0]

for schedule, expected in (('synchronous', [1.0, 1.0]), ('sequential', [1.0, 0.0])):
    reinforcement = PayoffLearningInteraction(
        'reinforcement',
        target='learners',
        scores=SCORES,
        payoff=_scarce_payoff,
        rule='cumulative',
        schedule=schedule,
    )
    assert _learn([reinforcement], {}, 2, 1).get_agents('learners', 1).values['second'].tolist() == expected

choice = ChoiceInteraction(
    'choice',
    target='learners',
    state='choice',
    options=(0, 1),
    utility=lambda agent, system, option: float(option),
    rule='best',
    schedule='member',
)
reinforcement = PayoffLearningInteraction(
    'reinforcement',
    target='learners',
    scores=SCORES,
    payoff=_agent_payoff,
    rate=0.5,
    chosen='choice',
    schedule='member',
)
frame = _learn([choice, reinforcement], {'value': 4.0}, 3, 2).get_agents('learners', 2).values
assert frame['choice'].tolist() == [1.0, 1.0, 1.0]
assert frame['first'].tolist() == [0.0, 0.0, 0.0]
assert frame['second'].tolist() == [3.0, 3.0, 3.0]
