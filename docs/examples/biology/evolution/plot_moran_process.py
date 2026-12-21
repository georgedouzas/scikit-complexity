"""
# Moran process

In a population of constant size, one individual reproduces and one dies at every step. A single mutant with a
selective advantage usually disappears by drift, but when it survives the first steps it sweeps through the
population and fixes, with the probability Moran computed.
"""

# %%
# Fifty individuals start with ten mutants that have a 20% advantage. The default blueprint shows the share of
# mutants, the mean of the trait, rising to fixation, with the spread of the trait peaking halfway.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.real_set import RealSet
from scipy.special import logsumexp

from shared.biology.evolution_finite_populations import IndividualElement
from shared.checks import check_system, expect_error
from shared.general.agents import EvolutionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.types import SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import AgentView, BaseSolver, MesaSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, Array, Observable, Role

MIN_PAYOFF_INDIVIDUALS = 2


def _count_mutants(traits: AnyArray) -> float:
    """Return the number of individuals of trait 1."""
    return float(np.sum(np.asarray(traits) == 1))


class MoranStepInteraction(EvolutionInteraction):
    """One generation of the Moran process.

    A generation is as many birth and death events as there are individuals.

    At every event an individual reproduces with probability proportional to its fitness `(1 + advantage)^trait`,
    its offspring mutates to the trait one above or one below with probability `mutation / 2` each, and it replaces an
    individual chosen uniformly at random, so the size of the population stays constant. It is the Moran replacement
    of `EvolutionInteraction` with proportional selection and steps of the trait.

    With a payoff matrix `[[a, b], [c, d]]` the fitness depends on the count `i` of individuals of trait 1 among `N`.
    An individual of trait 1 has the payoff `pi_A = (a (i - 1) + b (N - i)) / (N - 1)` and one of trait 0 the payoff
    `pi_B = (c i + d (N - i - 1)) / (N - 1)`, and the fitness of either is `1 - w + w pi`. The fitness of every
    individual is evaluated again after every birth and death.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of individuals.

        advantage:
            The selective advantage of one unit of the trait.

        mutation:
            The probability that an offspring mutates.

        payoff:
            The 2 by 2 payoff matrix, whose first row and column belong to trait 1 and second to trait 0, or `None`
            for the fitness `(1 + advantage)^trait`.

        w:
            The intensity of selection of the payoff matrix.

        phase:
            The phase of the step the generation runs in, or `None` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        advantage: float = 0.0,
        mutation: Annotated[float, RealSet.closed(0, 1)] = 0.0,
        payoff: Sequence[Sequence[float]] | None = None,
        w: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(
            label,
            target=target,
            strategy='trait',
            selection='proportional',
            replacement='moran',
            mutation=mutation,
            alphabet=None,
            change='step',
            evaluation='offspring' if payoff is None else 'population',
            phase=phase,
        )
        self.advantage = advantage
        self.payoff = payoff
        self.w = w

    @staticmethod
    def _get_type_fitness(
        payoff: Sequence[Sequence[float]],
        w: float,
        n_individuals: int,
        mutants: Array,
    ) -> tuple[Array, Array]:
        """Return the fitness of an individual of trait 1 and of trait 0 at every count of individuals of trait 1."""
        (a, b), (c, d) = np.asarray(payoff, dtype=float)
        others = n_individuals - 1
        mutant = (a * (mutants - 1) + b * (n_individuals - mutants)) / others
        resident = (c * mutants + d * (others - mutants)) / others
        return 1 - w + w * mutant, 1 - w + w * resident

    def _evaluate(self, strategies: Array, system: SystemViewProtocol) -> Array:
        """Return the fitness `(1 + advantage)^trait`, or the fitness of the payoff matrix, of every trait.

        Args:
            strategies:
                The traits.

            system:
                The system view of the interaction.

        Returns:
            fitness:
                The fitness of every trait.
        """
        traits = np.ravel(strategies)
        if self.payoff is None:
            return (1 + system.get_parameter('advantage')) ** traits
        mutant, resident = self._get_type_fitness(
            self.payoff,
            system.get_parameter('w'),
            len(traits),
            np.asarray(np.sum(traits == 1), dtype=float),
        )
        return np.where(traits == 1, mutant, resident)


class MoranProcessSystem(BaseSystem):
    """The Moran process, a population of constant size.

    Fitter traits fix by selection and drift.

    The population starts with `mutants` individuals of trait 1 among individuals of trait 0. Without mutation one trait
    eventually fixes, the mutant with probability `(1 - 1 / r^m) / (1 - 1 / r^N)` for the relative fitness `r = 1 +
    selection`. With mutation the traits diffuse along the trait axis, in clusters rather than as a spreading Gaussian,
    which distinguishes evolutionary diffusion from a random walk. The system has the group `population`.

    With a payoff matrix the fitness depends on the frequency of the types. The first row and column of the matrix
    belong to the mutants, of trait 1, and the second to the residents, of trait 0. With `i` mutants among `N`
    individuals a mutant has the payoff `pi_A = (a (i - 1) + b (N - i)) / (N - 1)` and a resident the payoff
    `pi_B = (c i + d (N - i - 1)) / (N - 1)` of the matrix `[[a, b], [c, d]]`, and the fitness of either is
    `1 - w + w pi`, evaluated again after every birth and death.

    The observable `mutants` records the number of individuals of trait 1 at every frame, so a run without mutation
    has fixed the mutant when it reaches `N` and lost it when it reaches 0. The method `get_fixation_probability`
    returns the exact probability that the initial mutants fix.

    Args:
        n_individuals:
            The number of individuals.

        mutants:
            The initial number of individuals of trait 1.

        selection:
            The selective advantage of one unit of the trait.

        mutation:
            The probability that an offspring's trait mutates by one unit.

        payoff:
            The 2 by 2 payoff matrix of the mutants and the residents, or `None` for the fitness
            `(1 + selection)^trait`.

        w:
            The intensity of selection of the payoff matrix, in `[0, 1]`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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

    Raises:
        ValidationError:
            The payoff matrix is not 2 by 2, gives a negative fitness, or comes with a nonzero `selection` or
            `mutation`, or `w` is outside `[0, 1]`, named in the message.

    References:
        - Moran 1958
        - Nowak 2004
        - Nowak 2006
        - Jensen 2023
    """

    _topics = ('population genetics', 'agents', 'fixation', 'genetic drift', 'mutation', 'evolutionary games')
    _observables = (Observable('mutants', group='population', variable='trait', kind=_count_mutants),)

    def __init__(
        self,
        *,
        n_individuals: int = 50,
        mutants: int = 1,
        selection: float = 0.0,
        mutation: float = 0.0,
        payoff: Sequence[Sequence[float]] | None = None,
        w: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.n_individuals = n_individuals
        self.mutants = mutants
        self.selection = selection
        self.mutation = mutation
        self.payoff = payoff
        self.w = w

    def _check_payoff(self, payoff: Sequence[Sequence[float]]) -> None:
        """Raise an error for a payoff matrix that is not 2 by 2, gives a negative fitness, or has other selection."""
        try:
            matrix = np.asarray(payoff, dtype=float)
        except (TypeError, ValueError) as error:
            error_msg = f'MoranProcessSystem {self.label!r}: the payoff {payoff!r} must be a 2 by 2 matrix of numbers.'
            raise ValidationError(error_msg) from error
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            error_msg = f'MoranProcessSystem {self.label!r}: the payoff must be a 2 by 2 matrix, not {payoff!r}.'
            raise ValidationError(error_msg)
        if self.selection or self.mutation:
            error_msg = (
                f'MoranProcessSystem {self.label!r}: a payoff matrix needs a selection and a mutation of 0, not '
                f'{self.selection!r} and {self.mutation!r}. Give the intensity of selection by `w`.'
            )
            raise ValidationError(error_msg)
        if self.n_individuals < MIN_PAYOFF_INDIVIDUALS:
            error_msg = (
                f'MoranProcessSystem {self.label!r}: a payoff matrix needs n_individuals of at least '
                f'{MIN_PAYOFF_INDIVIDUALS}, not {self.n_individuals!r}.'
            )
            raise ValidationError(error_msg)
        counts = np.arange(self.n_individuals + 1, dtype=float)
        mutant, resident = MoranStepInteraction._get_type_fitness(payoff, self.w, self.n_individuals, counts)
        if (mutant[1:] < 0).any() or (resident[:-1] < 0).any():
            error_msg = (
                f'MoranProcessSystem {self.label!r}: the payoff {payoff!r} with w {self.w!r} gives a negative fitness '
                '`1 - w + w pi`. Give a smaller w or larger payoffs.'
            )
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for an invalid payoff matrix or intensity of selection.

        Raises:
            ValidationError:
                The payoff matrix is not 2 by 2, gives a negative fitness, or comes with a nonzero `selection` or
                `mutation`, or `w` is outside `[0, 1]`, named in the message.
        """
        super()._check()
        if not 0 <= self.w <= 1:
            error_msg = f'MoranProcessSystem {self.label!r}: w is {self.w!r}. Give an intensity of selection in [0, 1].'
            raise ValidationError(error_msg)
        if self.payoff is not None:
            self._check_payoff(self.payoff)

    def _get_fitness_ratios(self) -> Array:
        """Return the ratio of the fitness of a resident to that of a mutant at 1 to `N - 1` mutants."""
        if self.payoff is None:
            return np.full(self.n_individuals - 1, 1 / (1 + self.selection))
        counts = np.arange(1, self.n_individuals, dtype=float)
        mutant, resident = MoranStepInteraction._get_type_fitness(self.payoff, self.w, self.n_individuals, counts)
        with np.errstate(divide='ignore'):
            return np.asarray(resident / mutant, dtype=float)

    def _build_system(self) -> System:
        """Return the system of the Moran process."""
        traits = np.zeros(self.n_individuals)
        traits[: self.mutants] = 1.0
        interaction = MoranStepInteraction(
            'moran',
            target='population',
            advantage=self.selection,
            mutation=self.mutation,
            payoff=self.payoff,
            w=self.w,
        )
        fitness = (1 + self.selection) ** traits
        if self.payoff is not None:
            mutant, resident = MoranStepInteraction._get_type_fitness(
                self.payoff,
                self.w,
                self.n_individuals,
                np.asarray(_count_mutants(traits)),
            )
            fitness = np.where(traits == 1, mutant, resident)
        return System(
            self.label,
            elements=[IndividualElement('population', trait=traits, fitness=fitness, n_members=self.n_individuals)],
            interactions=[interaction],
        )

    def get_fixation_probability(self) -> float:
        """Return the exact probability that the initial mutants fix.

        With the ratio `g_j / f_j` of the fitness of a resident to that of a mutant at `j` mutants, it is
        `(1 + sum_{k<m} prod_{j<=k} g_j / f_j) / (1 + sum_{k<N} prod_{j<=k} g_j / f_j)` for `m` initial mutants.

        Returns:
            probability:
                The probability that the mutants fix.

        Raises:
            ValidationError:
                The system has a nonzero mutation, so no trait fixes, or an invalid argument, named in the message.
        """
        self._check()
        if self.mutation:
            error_msg = (
                f'MoranProcessSystem {self.label!r}: the mutation is {self.mutation!r}, so no trait fixes. Give a '
                'mutation of 0 for a fixation probability.'
            )
            raise ValidationError(error_msg)
        with np.errstate(divide='ignore'):
            products = np.concatenate([[0.0], np.cumsum(np.log(self._get_fitness_ratios()))])
        return float(np.exp(logsumexp(products[: self.mutants]) - logsumexp(products)))


SYSTEM = 'moran_process'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    MoranProcessSystem(n_individuals=50, mutants=10, selection=0.2, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(41.0))
)

# %%
# Fixation probability
# --------------------
# A single mutant of relative fitness `r` fixes with probability `(1 - 1 / r) / (1 - 1 / r^N)`. Repeating the
# process from one mutant many times, the share of runs where it fixes should match that formula, well above the
# neutral `1 / N`.


def mutants_of(trajectory):
    """Return the number of mutants at every frame."""
    frames = range(len(trajectory.times))
    return np.array([np.sum(trajectory.get_agents('population', frame).values['trait'] > 0) for frame in frames])


rng = np.random.default_rng(1)
size, selection, runs = 20, 0.5, 60
fixed = 0
for _ in range(runs):
    trajectory = (
        MoranProcessSystem(n_individuals=size, selection=selection, random_state=rng)
        .prepare()
        .simulate(horizon=np.arange(151.0))
    )
    fixed += mutants_of(trajectory)[-1] == size
r = 1 + selection
fig, (sweep, probability) = plt.subplots(1, 2, figsize=(11, 4))
sweep.plot(trajectory.times, mutants_of(trajectory))
sweep.set_xlabel('step')
sweep.set_ylabel('mutants')
sweep.set_title('Ten mutants with a 20% advantage sweep')
probability.bar(['simulated', 'Moran', 'neutral 1/N'], [fixed / runs, (1 - 1 / r) / (1 - r**-size), 1 / size])
probability.set_ylabel('fixation probability of one mutant')
probability.set_title(f'{runs} runs, N = {size}, r = {r}')
fig.tight_layout()
plt.show()

# %%
# Frequency-dependent fixation
# ----------------------------
# With a payoff matrix the fitness of an individual depends on the composition of the population. The first row and
# column of the matrix belong to the mutants, here cooperators, and the second to the residents, here defectors. The
# fitness is `1 - w + w pi` for the payoff `pi` against the others and the intensity of selection `w`. In the
# prisoner's dilemma a cooperator fixes less often than a neutral mutant, and more rarely the stronger the selection.
# In the snowdrift game a cooperator does well among defectors, so it fixes more often than a neutral mutant. The lines
# give the exact fixation probability, and the points the share of fixed runs with three standard errors.

games = {"prisoner's dilemma": ((3, 0), (5, 1)), 'snowdrift': ((3, 2), (4, 0))}
size, runs, simulated = 10, 30, (0.3, 0.6, 1.0)
frames = np.arange(101.0)
intensities = np.linspace(0, 1, 21)
fig, ax = plt.subplots(figsize=(6, 4))
for name, payoff in games.items():
    system = MoranProcessSystem(n_individuals=size, payoff=payoff)
    exact = [system.set_params(w=w).get_fixation_probability() for w in intensities]
    color = ax.plot(intensities, exact, label=f'{name}, exact')[0].get_color()
    shares = []
    for w in simulated:
        ends = [
            system.set_params(w=w, random_state=seed).prepare().simulate(horizon=frames).get_values('mutants')[-1]
            for seed in range(runs)
        ]
        shares.append(np.mean(np.asarray(ends) == size))
    errors = [3 * np.sqrt(max(share * (1 - share), 1 / runs) / runs) for share in shares]
    ax.errorbar(simulated, shares, yerr=errors, fmt='o', color=color, label=f'{name}, simulated')
ax.axhline(1 / size, color='gray', linestyle='--', label='neutral 1/N')
ax.set_xlabel('intensity of selection w')
ax.set_ylabel('fixation probability of one cooperator')
ax.set_title(f'N = {size}, {runs} runs per point')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. A fitter mutant fixes with the probability of Moran, mutation
# spreads the traits, payoffs set the fitness after every event, invalid settings are rejected, and the general
# `EvolutionInteraction` behind the Moran step selects, mutates, and replaces as it must.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with a solver and a seed it does not hold, if given."""
    if solver is not None:
        system.set_params(solver=solver)
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


DILEMMA = ((3, 0), (5, 1))
FIXATION_RUNS = 50


class RecordingMoranStepInteraction(MoranStepInteraction):
    """Moran step that records the traits it evaluates and the fitness it returns."""

    records: ClassVar[list[tuple[np.ndarray, np.ndarray]]] = []

    def _evaluate(self, strategies, system):
        """Return the fitness of the traits, and record both."""
        fitness = super()._evaluate(strategies, system)
        RecordingMoranStepInteraction.records.append((np.ravel(strategies).copy(), fitness.copy()))
        return fitness


def _get_payoff_fitness(traits, payoff, w):
    """Return the fitness `1 - w + w pi` of every trait at the count of trait 1."""
    (a, b), (c, d) = payoff
    n, i = len(traits), np.sum(traits == 1)
    mutant = (a * (i - 1) + b * (n - i)) / (n - 1)
    resident = (c * i + d * (n - i - 1)) / (n - 1)
    return np.where(traits == 1, 1 - w + w * mutant, 1 - w + w * resident)


def _get_fixed_share(system, runs, until):
    """Return the share of seeded runs whose last frame holds only mutants."""
    ends = [
        system.set_params(random_state=seed).prepare().simulate(horizon=until).get_values('mutants')[-1]
        for seed in range(runs)
    ]
    return np.mean(np.asarray(ends) == system.n_individuals)


NEUTRAL_RUNS = 100


class TypeElement(Element):
    """Members with a strategy and a fitness that no rule of their own changes."""

    def __init__(
        self,
        label: str,
        *,
        strategy: object = 0.0,
        fitness: float = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.strategy = strategy
        self.fitness = fitness


class BitStringView(AgentView):
    """View of a member with a strategy and a fitness."""

    strategy: np.ndarray
    fitness: float


class BitStringElement(Element):
    """Members with a strategy of bits and a fitness."""

    def __init__(
        self,
        label: str,
        *,
        strategy: object = 0.0,
        fitness: float = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.strategy = strategy
        self.fitness = fitness

    @classmethod
    def _get_view(cls) -> type[BitStringView]:
        """Return the view of a member, which types its states."""
        return BitStringView


class ScoringInteraction(Interaction):
    """Scoring that sets the fitness of every member to the count of ones of its strategy."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the scoring of the strategy in its phase."""
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self.score, phase='scoring')]

    def score(self, agent: BitStringView, system: SystemView) -> None:
        """Set the fitness to the count of ones."""
        agent.fitness = float(np.sum(agent.strategy))


class AliasEvolutionInteraction(EvolutionInteraction):
    """Evolution that reads one of its probabilities under the parameter `alias`."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        renamed: str,
        alias: float,
        phase: str | None = None,
        replacement: str = 'generational',
        mutation: float = 0.01,
    ) -> None:
        super().__init__(label, target=target, phase=phase, replacement=replacement, mutation=mutation)
        self.renamed = renamed
        self.alias = alias

    def _get_parameter(self, name: str) -> str:
        """Return `alias` for the renamed probability."""
        return 'alias' if name == self.renamed else name


def _run_evolution(evolution: EvolutionInteraction, strategies: np.ndarray, until: int, seed: int) -> TrajectoryResult:
    """Return the trajectory of a group of bit strings that evolve after every scoring."""
    group = BitStringElement('agents', strategy=strategies, n_members=len(strategies))
    system = System(
        elements=[group],
        interactions=[ScoringInteraction('scoring', target='agents'), evolution],
        solver=MesaSolver(phases={'scoring': {}, 'evolution': {}}),
        random_state=seed,
    )
    return system.prepare().simulate(until)


def _strategies(trajectory: TrajectoryResult, frame: int) -> np.ndarray:
    """Return the strategies of the agents at a frame."""
    return np.array(trajectory.get_agents('agents', frame).values['strategy'].tolist(), dtype=float)


def test_evolution_interaction_raises_fitness_of_count_of_ones() -> None:
    """Test that bit strings evolving on the count of ones for 50 generations raise their mean fitness."""
    for selection in ['tournament', 'roulette', 'rank']:
        evolution = EvolutionInteraction('evolution', target='agents', selection=selection, phase='evolution')
        initial = np.random.default_rng(0).integers(0, 2, size=(40, 20)).astype(float)
        trajectory = _run_evolution(evolution, initial, 50, 0)
        assert _strategies(trajectory, 50).sum(axis=1).mean() > initial.sum(axis=1).mean() + 4


def test_evolution_interaction_overlapping_replacements_raise_fitness() -> None:
    """Test that bit strings under Moran or death-birth replacement raise their mean fitness."""
    for replacement in ['moran', 'death-birth']:
        evolution = EvolutionInteraction(
            'evolution',
            target='agents',
            selection='rank',
            replacement=replacement,
            death=0.5,
            phase='evolution',
        )
        initial = np.random.default_rng(0).integers(0, 2, size=(40, 20)).astype(float)
        trajectory = _run_evolution(evolution, initial, 50, 0)
        assert _strategies(trajectory, 50).sum(axis=1).mean() > initial.sum(axis=1).mean() + 4


def test_evolution_interaction_neutral_fixation_has_the_initial_fraction_as_probability() -> None:
    """Test that a neutral type fixes under Moran or death-birth replacement with the probability of its fraction."""
    for replacement in ['moran', 'death-birth']:
        evolution = EvolutionInteraction(
            'evolution',
            target='agents',
            selection='roulette',
            replacement=replacement,
            mutation=0.0,
            death=0.3,
        )
        initial = (np.arange(10) < 3).astype(float)[:, None]
        finals = []
        for seed in range(NEUTRAL_RUNS):
            group = TypeElement('agents', strategy=initial, n_members=10)
            system = System(elements=[group], interactions=[evolution], random_state=seed)
            trajectory = system.prepare().simulate(200)
            finals.append(_strategies(trajectory, 200).ravel())
        assert all(np.ptp(final) == 0.0 for final in finals)
        wins = np.mean([final[0] for final in finals])
        assert np.allclose(wins, 0.3, rtol=0, atol=3 * np.sqrt(0.3 * 0.7 / NEUTRAL_RUNS))


def test_evolution_interaction_mutates_by_a_function() -> None:
    """Test that a mutation function that sets one gene to one gives every child exactly one such gene."""

    def flip(strategy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return the strategy with one gene drawn at random set to one."""
        strategy[rng.integers(len(strategy))] = 1.0
        return strategy

    evolution = EvolutionInteraction('evolution', target='agents', phase='evolution', mutation=flip, crossover=0.0)
    children = _strategies(_run_evolution(evolution, np.zeros((30, 8)), 1, 0), 1)
    assert children.sum(axis=1).tolist() == [1.0] * 30


def test_evolution_interaction_repeats_with_one_seed() -> None:
    """Test that two runs with the same seed give the same strategies."""
    evolution = EvolutionInteraction('evolution', target='agents', phase='evolution', mutation=0.05)
    initial = np.random.default_rng(1).integers(0, 2, size=(10, 8)).astype(float)
    first, second = (_strategies(_run_evolution(evolution, initial, 20, 3), 20) for _ in range(2))
    assert np.array_equal(first, second)


def test_evolution_interaction_mutates_real_strategies_by_gaussian_noise() -> None:
    """Test that real strategies with full mutation change by Gaussian noise of the given scale."""
    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        phase='evolution',
        alphabet=None,
        mutation=1.0,
        crossover=0.0,
        scale=0.5,
    )
    trajectory = _run_evolution(evolution, np.zeros((200, 10)), 1, 0)
    assert abs(_strategies(trajectory, 1).std() - 0.5) < 0.05


def test_evolution_interaction_keeps_the_elite() -> None:
    """Test that the fittest strategy passes unchanged into the next generation."""
    evolution = EvolutionInteraction('evolution', target='agents', phase='evolution', mutation=1.0, elite=1)
    initial = np.zeros((6, 4))
    initial[3] = 1.0
    assert _strategies(_run_evolution(evolution, initial, 1, 0), 1)[0].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_evolution_interaction_truncation_redraws_the_least_fit_every_period_and_resets_states() -> None:
    """Test that truncation with redraw replaces the least fit only every period and resets their states."""
    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        replacement='truncation',
        fraction=0.25,
        mutation=1.0,
        change='any',
        alphabet=1000,
        period=2,
        reset={'fitness': -1.0},
    )
    group = TypeElement('agents', strategy=np.arange(8.0)[:, None] * 0 - 1, fitness=np.arange(8.0), n_members=8)
    system = System(elements=[group], interactions=[evolution], random_state=0)
    trajectory = system.prepare().simulate(2)
    assert np.all(_strategies(trajectory, 1) == -1.0)
    final = trajectory.get_agents('agents', 2).values
    changed = _strategies(trajectory, 2).ravel() != -1.0
    assert changed.tolist() == [True, True] + [False] * 6
    assert final['fitness'].tolist()[:3] == [-1.0, -1.0, 2.0]


def test_evolution_interaction_mutates_to_new_labels_and_by_steps() -> None:
    """Test that mutation to new labels exceeds every label held, and steps move a gene by one."""
    for change, check in (('new', lambda values: values.min() > 3.0), ('step', lambda values: set(values) <= {2, 4})):
        evolution = EvolutionInteraction(
            'evolution',
            target='agents',
            fitness=None,
            selection='proportional',
            alphabet=None,
            change=change,
            mutation=1.0,
            crossover=0.0,
        )
        group = TypeElement('agents', strategy=np.full((6, 1), 3.0), n_members=6)
        system = System(elements=[group], interactions=[evolution], random_state=0)
        trajectory = system.prepare().simulate(1)
        assert check(_strategies(trajectory, 1).ravel())


def test_evolution_interaction_best_mutant_climbs_an_evaluated_landscape() -> None:
    """Test that the best-mutant replacement never lowers the evaluated fitness of a common strategy."""
    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        replacement='best-mutant',
        evaluate=lambda strategies, system: strategies.sum(axis=1),
        mutation=0.02,
    )
    group = TypeElement('agents', strategy=np.zeros((5, 10)), n_members=5)
    system = System(elements=[group], interactions=[evolution], random_state=0)
    trajectory = system.prepare().simulate(60)
    fitness = [trajectory.get_agents('agents', frame).values['fitness'][0] for frame in range(1, 61)]
    assert np.all(np.diff(fitness) >= 0)
    assert fitness[-1] > 2
    assert np.ptp(_strategies(trajectory, 60), axis=0).max() == 0.0


def test_evolution_interaction_one_gene_changes_and_parents_include_the_dead() -> None:
    """Test that the change of one gene alters exactly one gene of every offspring in death-birth among all."""
    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        selection='proportional',
        replacement='death-birth',
        death=1.0,
        parents='all',
        change='one',
        mutation=1.0,
    )
    group = TypeElement('agents', strategy=np.zeros((10, 7)), n_members=10)
    system = System(elements=[group], interactions=[evolution], random_state=0)
    trajectory = system.prepare().simulate(1)
    assert _strategies(trajectory, 1).sum(axis=1).tolist() == [1.0] * 10


def test_check_rejects_invalid_arguments_of_evolution() -> None:
    """Test that an unknown selection, a probability outside `[0, 1]`, or an invalid count is rejected."""
    for arguments, message in [
        ({'selection': 'lottery'}, 'Unknown selection'),
        ({'replacement': 'steady'}, 'Unknown replacement'),
        ({'mutation': 1.5}, 'mutation probability'),
        ({'mutation': 'flip'}, 'mutation probability'),
        ({'death': 2.0}, 'death probability'),
        ({'crossover': -0.1}, 'crossover probability'),
        ({'elite': -1}, 'elite'),
        ({'tournament': 0}, 'tournament'),
        ({'alphabet': 1}, 'alphabet'),
        ({'change': 'swap'}, 'Unknown change'),
        ({'parents': 'elders'}, 'Unknown parents'),
        ({'fraction': 1.5}, 'fraction probability'),
        ({'period': 0}, 'period'),
        ({'evaluate': 'sum'}, 'evaluation'),
        ({'evaluation': 'everyone'}, 'Unknown evaluation'),
    ]:
        with expect_error(ValidationError, message):
            EvolutionInteraction('evolution', target='agents', **arguments).prepare()


def test_value_reads_a_renamed_probability() -> None:
    """Test that an evolution that reads a probability under the parameter `alias` evolves as the plain evolution."""
    for replacement, name in [('generational', 'crossover'), ('death-birth', 'death'), ('truncation', 'fraction')]:
        initial = np.random.default_rng(1).integers(0, 2, size=(10, 8)).astype(float)
        arguments = {'phase': 'evolution', 'replacement': replacement, 'mutation': 0.05}
        plain = EvolutionInteraction('evolution', target='agents', **{name: 0.5}, **arguments)
        renamed = AliasEvolutionInteraction('evolution', target='agents', renamed=name, alias=0.5, **arguments)
        first, second = (_strategies(_run_evolution(item, initial, 10, 3), 10) for item in (plain, renamed))
        np.testing.assert_array_equal(second, first)


def _weighted_ones(strategies, system):
    """Return the count of ones of every strategy times the weight of the evolution."""
    return system.get_parameter('weight') * strategies.sum(axis=1)


def test_evolution_interaction_evaluate_reads_the_parameters_of_the_interaction() -> None:
    """Test that the evaluated fitness reads the weight of the evolution, after `set_params` too."""
    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        replacement='best-mutant',
        evaluate=_weighted_ones,
        mutation=0.0,
        params={'weight': 1.0},
    )
    group = TypeElement('agents', strategy=np.ones((3, 4)), n_members=3)
    system = System(elements=[group], interactions=[evolution], random_state=0)
    assert system.prepare().simulate(1).get_agents('agents', 1).values['fitness'].tolist() == [4.0] * 3
    system.set_params(evolution__weight=2.0)
    assert system.prepare().simulate(1).get_agents('agents', 1).values['fitness'].tolist() == [8.0] * 3


def _count_ones(strategies, system):
    """Return the count of ones of every strategy."""
    return strategies.sum(axis=1)


def test_evolution_interaction_moran_offspring_evaluation_keeps_its_trajectory() -> None:
    """Test that a seeded Moran run with the default evaluation ends on the strategies and fitness it reached before."""
    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        selection='roulette',
        replacement='moran',
        mutation=0.1,
        evaluate=_count_ones,
    )
    initial = np.random.default_rng(1).integers(0, 2, size=(8, 4)).astype(float)
    group = TypeElement('agents', strategy=initial, n_members=8)
    values = (
        System(elements=[group], interactions=[evolution], random_state=3)
        .prepare()
        .simulate(5)
        .get_agents('agents', 5)
        .values
    )
    assert np.array(values['strategy'].tolist()).sum(axis=1).tolist() == [4.0, 3.0, 3.0, 4.0, 2.0, 3.0, 4.0, 4.0]
    assert values['fitness'].tolist() == [4.0, 3.0, 3.0, 4.0, 2.0, 3.0, 4.0, 4.0]


def test_evolution_interaction_moran_population_evaluation_follows_the_composition() -> None:
    """Test that the population evaluation gives every member the current share of its strategy after every event."""
    calls = []

    def share(strategies: np.ndarray, system: SystemView) -> np.ndarray:
        """Return the share of the members with the strategy of every member, and record the strategies."""
        calls.append(strategies.ravel().copy())
        types = strategies.ravel()
        return np.array([np.mean(types == value) for value in types])

    evolution = EvolutionInteraction(
        'evolution',
        target='agents',
        selection='roulette',
        replacement='moran',
        mutation=0.0,
        evaluate=share,
        evaluation='population',
    )
    group = TypeElement('agents', strategy=(np.arange(10) < 4).astype(float)[:, None], n_members=10)
    values = (
        System(elements=[group], interactions=[evolution], random_state=0)
        .prepare()
        .simulate(1)
        .get_agents('agents', 1)
        .values
    )
    assert all(len(strategies) == 10 for strategies in calls)
    assert len(calls) >= 10 + 2
    assert all(np.sum(before != after) <= 1 for before, after in itertools.pairwise(calls))
    strategies = np.asarray(values['strategy'].tolist(), dtype=float).ravel()
    np.testing.assert_allclose(values['fitness'], [np.mean(strategies == value) for value in strategies])


check_system(MoranProcessSystem(n_individuals=50, mutants=10, selection=0.2, random_state=0))
assert '\nReferences:\n' in str(MoranProcessSystem.__doc__)
fixed = []
for seed in range(60):
    run = _run_until(MoranProcessSystem(n_individuals=10, selection=0.5), 60, random_state=seed)
    traits = run.get_agents('population', 60).values['trait']
    assert len(np.unique(traits)) == 1
    fixed.append(traits[0] == 1)
assert abs(np.mean(fixed) - (1 - 1 / 1.5) / (1 - 1 / 1.5**10)) <= 0.15

run = _run_until(MoranProcessSystem(n_individuals=30, mutants=0, mutation=0.5), 50, random_state=0)
assert np.ptp(run.get_agents('population', 50).values['trait']) > 0

RecordingMoranStepInteraction.records.clear()
interaction = RecordingMoranStepInteraction('moran', target='population', payoff=DILEMMA, w=0.5)
population = IndividualElement('population', trait=(np.arange(10) < 5).astype(float), n_members=10)
System(elements=[population], interactions=[interaction], random_state=0).prepare().simulate(2)
records = RecordingMoranStepInteraction.records
assert len(records) >= 2 * 10
assert all(len(traits) == 10 for traits, _ in records)
for traits, fitness in records:
    np.testing.assert_allclose(fitness, _get_payoff_fitness(traits, DILEMMA, 0.5))
assert all(np.sum(before != after) <= 1 for (before, _), (after, _) in itertools.pairwise(records))

for arguments, message in [
    ({'payoff': ((1, 2, 3), (4, 5, 6))}, 'payoff'),
    ({'payoff': ((1, 2), (3,))}, 'payoff'),
    ({'w': 1.5}, 'w is 1.5'),
    ({'w': -0.1, 'payoff': DILEMMA}, 'w is -0.1'),
    ({'payoff': DILEMMA, 'selection': 0.1}, 'selection'),
    ({'payoff': DILEMMA, 'mutation': 0.1}, 'mutation'),
    ({'payoff': ((-5, 0), (0, 0)), 'w': 1.0}, 'negative fitness'),
    ({'payoff': DILEMMA, 'n_individuals': 1}, 'n_individuals'),
]:
    with expect_error(ValidationError, f'MoranProcessSystem.*{message}'):
        MoranProcessSystem(**arguments).prepare()

run = MoranProcessSystem(n_individuals=10, mutants=3, random_state=0).prepare().simulate(horizon=5)
counts = run.get_values('mutants')
assert len(counts) == len(run.times)
assert counts[0] == 3
assert np.all((counts >= 0) & (counts <= 10) & (counts == np.round(counts)))
traits = [run.get_agents('population', frame).values['trait'] for frame in range(len(counts))]
assert counts.tolist() == [float(np.sum(frame == 1)) for frame in traits]

counts = MoranProcessSystem(n_individuals=10, mutants=3, selection=0.5, random_state=3).prepare()
counts = counts.simulate(horizon=20).get_values('mutants')
assert counts[-1] in {0.0, 10.0}
assert np.all(counts[int(np.argmax(np.isin(counts, [0.0, 10.0]))) :] == counts[-1])

probability = MoranProcessSystem(n_individuals=10, mutants=1, payoff=DILEMMA, w=0.1).get_fixation_probability()
assert abs(probability - 0.04315) <= 1e-5
for arguments in [{'selection': 0.0}, {'payoff': ((2, 2), (2, 2))}, {'payoff': ((2, 2), (2, 2)), 'w': 0.3}]:
    assert abs(MoranProcessSystem(n_individuals=10, mutants=3, **arguments).get_fixation_probability() - 0.3) <= 1e-6
probability = MoranProcessSystem(n_individuals=10, mutants=1, selection=0.5).get_fixation_probability()
assert abs(probability - (1 - 1 / 1.5) / (1 - 1 / 1.5**10)) <= 1e-6
with expect_error(ValidationError, 'mutation'):
    MoranProcessSystem(mutation=0.1).get_fixation_probability()

for payoff, w in [(DILEMMA, 0.1), (((1, 1), (1, 1)), 1.0)]:
    system = MoranProcessSystem(n_individuals=10, mutants=1, payoff=payoff, w=w)
    probability = system.get_fixation_probability()
    error = np.sqrt(probability * (1 - probability) / FIXATION_RUNS)
    assert abs(_get_fixed_share(system, FIXATION_RUNS, 200) - probability) <= 3 * error

run = MoranProcessSystem(n_individuals=10, mutants=3, selection=0.5, random_state=1).prepare().simulate(horizon=5)
assert run.get_values('mutants').tolist() == [3.0, 6.0, 6.0, 6.0, 5.0, 8.0]
last = run.get_agents('population', 5).values
assert last['trait'].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
assert last['fitness'].tolist() == [1.5, 1.5, 1.5, 1.5, 1.0, 1.5, 1.5, 1.0, 1.5, 1.5]

test_evolution_interaction_raises_fitness_of_count_of_ones()
test_evolution_interaction_overlapping_replacements_raise_fitness()
test_evolution_interaction_neutral_fixation_has_the_initial_fraction_as_probability()
test_evolution_interaction_mutates_by_a_function()
test_evolution_interaction_repeats_with_one_seed()
test_evolution_interaction_mutates_real_strategies_by_gaussian_noise()
test_evolution_interaction_keeps_the_elite()
test_evolution_interaction_truncation_redraws_the_least_fit_every_period_and_resets_states()
test_evolution_interaction_mutates_to_new_labels_and_by_steps()
test_evolution_interaction_best_mutant_climbs_an_evaluated_landscape()
test_evolution_interaction_one_gene_changes_and_parents_include_the_dead()
test_check_rejects_invalid_arguments_of_evolution()
test_value_reads_a_renamed_probability()
test_evolution_interaction_evaluate_reads_the_parameters_of_the_interaction()
test_evolution_interaction_moran_offspring_evaluation_keeps_its_trajectory()
test_evolution_interaction_moran_population_evaluation_follows_the_composition()
