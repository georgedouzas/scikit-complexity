"""Tournament systems: the evolution of strategies of the iterated dilemma.

The iterated dilemma is the prisoner's dilemma.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.agents import EvolutionInteraction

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

    Examples:
        >>> from skcomplex.systems.social.cooperation import StrategistElement
        >>> group = StrategistElement('agents', genome=[1.0] * 7, n_members=10)
        >>> group.label, group.n_members
        ('agents', 10)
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

    Examples:
        >>> from skcomplex.systems.social.cooperation import play
        >>> play([1] * 7, [0] * 7)
        (0.0, 30.0)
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

    Examples:
        >>> from skcomplex.systems.social.cooperation import TournamentInteraction
        >>> TournamentInteraction('tournament', target='agents').rounds
        6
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

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.social.cooperation import PrisonersDilemmaTournamentSystem
        >>> PrisonersDilemmaTournamentSystem(n_agents=10, random_state=0).prepare().system_.elements[0].n_members
        10
    """

    _horizon = 50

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
