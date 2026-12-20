"""
# Prisoner's dilemma tournament

Agents play six-round prisoner's dilemmas against each other with strategies coded as genomes that answer the
opponent's last two moves. The fittest reproduce with rare mutations, and the population never settles: cooperative
eras, when reciprocating strategies dominate, alternate with eras of exploitation and mutual defection.
"""

# %%
# One hundred agents start from random genomes and evolve for 3000 steps. The default blueprint shows the mean score
# per round, which wanders between about 1.4, close to mutual defection at 1, and 2.7, close to mutual cooperation
# at 3.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import EvolutionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

PAIR = 2


PAYOFFS = {(1, 1): (3.0, 3.0), (1, 0): (0.0, 5.0), (0, 1): (5.0, 0.0), (0, 0): (1.0, 1.0)}


GENES = 7


class StrategistView(AgentViewProtocol, Protocol):
    """View of a strategist of the iterated prisoner's dilemma.

    Its states are attributes.
    """

    genome: Array
    fitness: float


class StrategistElement(Element):
    """Agent of the prisoner's dilemma tournament.

    It holds a genome of responses and the fitness of its last games.

    Args:
        label:
            The label of the agent or group.

        genome:
            The seven moves, 1 to cooperate and 0 to defect, for the opponent's last two moves: none, C, D, CC, CD,
            DC, and DD.

        fitness:
            The mean score per round of the last tournament.

        n_members:
            The number of agents, or `None` for one.
    """

    _visual = ('histograms', {'color_by': 'fitness'})

    def __init__(
        self,
        label: str,
        *,
        genome: npt.ArrayLike = 1.0,
        fitness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.genome = genome
        self.fitness = fitness


def _gene(history: list[int]) -> int:
    """Return the gene that answers the last two moves of the opponent.

    The moves are none, C, D, CC, CD, DC, or DD.
    """
    recent = history[-2:]
    if not recent:
        return 0
    if len(recent) == 1:
        return 1 if recent[0] else 2
    return 3 + 2 * (1 - recent[0]) + (1 - recent[1])


def play(first: npt.ArrayLike, second: npt.ArrayLike, rounds: int = 6) -> tuple[float, float]:
    """Return the scores of two genomes in an iterated prisoner's dilemma.

    A genome holds seven moves, 1 to cooperate and 0 to defect, for the opponent's last two moves: none, C, D, CC,
    CD, DC, and DD. A round pays 3 to both cooperators, 1 to both defectors, and 5 to a defector against a cooperator,
    who gets 0.

    Args:
        first:
            The genome of the first player.

        second:
            The genome of the second player.

        rounds:
            The number of rounds.

    Returns:
        scores:
            The total scores of the two players.
    """
    genomes = (np.asarray(first), np.asarray(second))
    moves: tuple[list[int], list[int]] = ([], [])
    scores = [0.0, 0.0]
    for _ in range(rounds):
        move = (int(genomes[0][_gene(moves[1])]), int(genomes[1][_gene(moves[0])]))
        payoff = PAYOFFS[move]
        scores = [scores[0] + payoff[0], scores[1] + payoff[1]]
        moves[0].append(move[0])
        moves[1].append(move[1])
    return scores[0], scores[1]


class TournamentInteraction(Interaction):
    """Tournament of strategies of the iterated prisoner's dilemma.

    Every step the agents stand in a random ring, and every agent forms a group with its two neighbours in the ring,
    whom it plays. Its fitness is its mean score per round.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of strategists.

        rounds:
            The number of rounds of every game.

        phase:
            The phase of the step the tournament runs in, or `None` for the default phase.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        rounds: int = 6,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.rounds = rounds
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the games of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._play, phase=self.phase)]

    def _play(self, system: SystemView) -> None:
        """Play the games of one step, the groups in random order."""
        groups = self._get_groups(system)
        for index in system.random_state.permutation(len(groups)):
            self._score(groups[int(index)])

    @staticmethod
    def _get_groups(system: SystemView) -> list[list[StrategistView]]:
        """Return every agent of a random ring followed by its two neighbours in the ring."""
        agents = [agent for agent in cast(list[StrategistView], system.get_agents('target')) if agent.alive]
        if len(agents) < PAIR:
            return []
        ring = [agents[int(index)] for index in system.random_state.permutation(len(agents))]
        return [[agent, ring[position - 1], ring[(position + 1) % len(ring)]] for position, agent in enumerate(ring)]

    def _score(self, members: list[StrategistView]) -> None:
        """Set the fitness of the first member to its mean score per round against the two others."""
        agent, *opponents = members
        total = sum(play(agent.genome, opponent.genome, self.rounds)[0] for opponent in opponents)
        agent.fitness = total / (PAIR * self.rounds)


class PrisonersDilemmaTournamentSystem(BaseSystem):
    """The evolution of strategies of the iterated prisoner's dilemma.

    The strategies start from random genomes. The system has the group `agents`, the tournament `tournament`, and the
    death-birth replacement `selection`.

    Args:
        n_agents:
            The number of agents.

        rounds:
            The number of rounds of every game.

        death:
            The probability that an agent dies every step.

        mutation:
            The probability that an offspring has one gene flipped.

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
        - Axelrod 1984
        - Downey 2018
    """

    _topics = ('agents', 'games', 'cooperation', 'evolution')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        rounds: int = 6,
        death: float = 0.1,
        mutation: float = 0.05,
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
        self.rounds = rounds
        self.death = death
        self.mutation = mutation

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        genomes = check_random_state(self.random_state).integers(0, 2, (self.n_agents, GENES)).astype(float)
        agents = StrategistElement('agents', genome=genomes, n_members=self.n_agents)
        return System(
            self.label,
            elements=[agents],
            interactions=[
                TournamentInteraction('tournament', target='agents', rounds=self.rounds),
                EvolutionInteraction(
                    'selection',
                    target='agents',
                    strategy='genome',
                    selection='proportional',
                    replacement='death-birth',
                    mutation=self.mutation,
                    death=self.death,
                    change='one',
                    parents='all',
                ),
            ],
        )


SYSTEM = 'prisoners_dilemma_tournament'

system = PrisonersDilemmaTournamentSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=12)
trajectory = system.prepare().simulate(observers=[observer], horizon=3000)

# %%
# Eras of strategies
# ------------------
# Each gene answers one history of the opponent's last moves. The share of agents that cooperate on each history
# should switch between eras in step with the mean score: the score is high when the answer to the opponent's
# cooperation (genes `C` and `CC`) is cooperation, and falls when exploiters that defect after `C` spread.

frames = range(0, len(trajectory.times), 10)
genes = np.array([np.asarray(trajectory.get_agents('agents', frame).values['genome']).mean(axis=0) for frame in frames])
scores = [np.mean(trajectory.get_agents('agents', frame).values['fitness']) for frame in frames]
times = np.asarray(trajectory.times)[list(frames)]
fig, (strategy, score) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, height_ratios=[2, 1])
strategy.imshow(genes.T, aspect='auto', cmap='viridis', extent=(times[0], times[-1], 6.5, -0.5), vmin=0, vmax=1)
strategy.set_yticks(range(7), ['start', 'C', 'D', 'CC', 'CD', 'DC', 'DD'])
strategy.set_ylabel("opponent's last moves")
strategy.set_title('Share of agents that cooperate after each history (yellow: all cooperate)')
score.plot(times, scores)
score.set_xlabel('step')
score.set_ylabel('mean score per round')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, two cooperators earn the reward in every round, and a
# population of cooperators without mutation keeps the fitness 3.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the run of a system with the seed 0, unless it holds a seed, until a time and every `dt` if given."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(PrisonersDilemmaTournamentSystem(random_state=0))
tit_for_tat = [1, 1, 0, 1, 0, 1, 0]
assert play(tit_for_tat, [0] * 7) == (5.0, 10.0)
assert play([1] * 7, [1] * 7) == (18.0, 18.0)
cooperators = PrisonersDilemmaTournamentSystem(n_agents=20, mutation=0.0, random_state=0).prepare().system_
cooperators.elements[0].genome = np.ones((20, 7))
assert set(_values(_run(cooperators, 5), 'agents', 'fitness').tolist()) == {3.0}
