"""Evolution systems: finite populations of individuals.

The individuals reproduce, mutate, and climb fitness landscapes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Protocol

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, ZZ, oo
from sage.sets.real_set import RealSet
from scipy.special import expit, logsumexp

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import AnyArray, Array, Indices, Observable, Role, check_random_state
from ...general.agents import BirthDeathInteraction, EvolutionInteraction

MAX_LANDSCAPE_BITS = 20
ORGANISMS = 'organisms'
MIN_PAYOFF_INDIVIDUALS = 2


def _count_mutants(traits: AnyArray) -> float:
    """Return the number of individuals of trait 1."""
    return float(np.sum(np.asarray(traits) == 1))


class ClimberView(AgentViewProtocol, Protocol):
    """View of a climber, with its states as attributes.

    The rules of `ClimberElement` read them with checked types.
    """

    genome: float
    fitness: float


class ClimberElement(Element):
    """Agent that walks an NK fitness landscape.

    It flips one random bit of its genome when that raises its fitness, by `ClimbingInteraction`.

    The fitness of a genome of `n` bits is the mean of the contributions of its bits, each a random function of the bit
    and the next `k` bits, fixed by `seed`, the parameters of the climbing.

    Args:
        label:
            The label of the agent or group.

        genome:
            The bits of the genome.

        fitness:
            The fitness of the genome.

        values:
            Further values by name, or `None` for none.

        n_members:
            The number of climbers, or `None` for one.

        space:
            The space of the climbers, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.evolution import ClimberElement
        >>> ClimberElement('climbers', n_members=10).n_members
        10
    """

    _visual = ('agents', {'color_by': 'fitness', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        genome: Annotated[float | npt.ArrayLike, NN] = 0.0,
        fitness: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.genome = genome
        self.fitness = fitness


class IndividualView(AgentViewProtocol, Protocol):
    """View of an individual, with its states as attributes.

    The rules of `IndividualElement` read them with checked types.
    """

    trait: float
    fitness: float


class IndividualElement(Element):
    """Individual of a finite population, with an integer trait or genome.

    Args:
        label:
            The label of the agent or group.

        trait:
            The trait, a type index or the bits of a genome.

        fitness:
            The fitness of the trait.

        values:
            Further values by name, or `None` for none.

        n_members:
            The number of individuals, or `None` for one.

        space:
            The space of the individuals, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.evolution import IndividualElement
        >>> IndividualElement('population', trait=0.0, n_members=10).n_members
        10
    """

    _visual = ('agents', {'color_by': 'trait'})

    def __init__(
        self,
        label: str,
        *,
        trait: Annotated[float | npt.ArrayLike, ZZ] = 0.0,
        fitness: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 1.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.trait = trait
        self.fitness = fitness


class ClimbingIndividualElement(IndividualElement):
    """Individual of a climbing population, drawn by its fitness."""

    _visual = ('agents', {'color_by': 'fitness'})


class TangledOrganismElement(IndividualElement):
    """Organism of the Tangled Nature system, drawn by its distinct genomes."""

    _visual = ('histograms', {'color_by': 'trait', 'shown': ('distinct',)})


class ClimbingInteraction(Interaction):
    """Hill climbing of agents on an NK fitness landscape.

    At every step each climber flips one random bit of its genome and keeps the flip when it raises its fitness.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of climbers.

        n:
            The number of bits of a genome.

        k:
            The number of other bits each bit interacts with.

        seed:
            The seed of the landscape.

    Examples:
        >>> from skcomplex.systems.biology.evolution import ClimbingInteraction
        >>> ClimbingInteraction('climbing', target='climbers').target
        'climbers'
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        n: Annotated[float, RealSet.open(0, oo)] = 10.0,
        k: Annotated[float, NN] = 2.0,
        seed: Annotated[float, NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.n = n
        self.k = k
        self.seed = seed

    @staticmethod
    @lru_cache(maxsize=16)
    def _get_nk_tables(seed: int, n: int, k: int) -> Array:
        """Return the fitness contributions of every locus.

        There is one contribution for every configuration of the locus and its `k` neighbours.
        """
        return np.random.default_rng(seed).random((n, 2 ** (k + 1)))

    @staticmethod
    def _get_nk_fitness(genome: int, n: int, k: int, seed: int) -> float:
        """Return the NK fitness of a genome.

        It is the mean contribution of its loci, each read with the next `k` loci.
        """
        tables = ClimbingInteraction._get_nk_tables(seed, n, k)
        bits = [(genome >> locus) & 1 for locus in range(n)]
        total = 0.0
        for locus in range(n):
            index = sum(bits[(locus + offset) % n] << offset for offset in range(k + 1))
            total += tables[locus, index]
        return total / n

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the climbing rule of every climber.

        Args:
            context:
                The namespace of the climbers.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._climb)]

    def _climb(self, agent: ClimberView, system: SystemView) -> None:
        """Flip a random bit, and keep the flip when it raises the fitness.

        Args:
            agent:
                The climber.

            system:
                The system.
        """
        n, k, seed = (int(system.get_parameter(name)) for name in ('n', 'k', 'seed'))
        mutant = int(agent.genome) ^ (1 << int(system.random_state.integers(n)))
        fitness = ClimbingInteraction._get_nk_fitness(mutant, n, k, seed)
        if fitness > agent.fitness:
            agent.genome = float(mutant)
            agent.fitness = fitness


class AdaptiveClimbingInteraction(EvolutionInteraction):
    """One generation of a population that climbs a random fitness landscape.

    The population climbs as a whole, under strong selection.

    All individuals share one genome. Each mutates one random locus with probability `u`, to a genome of random fitness
    in [0, 1], with probability `mutation`. If a mutant is fitter, the whole population takes the fittest mutant. If
    every individual mutated to a less fit genome, the population escapes to the fittest of them. Otherwise it stays.
    It is the best-mutant
    replacement of `EvolutionInteraction` on genomes stored as the integers their bits spell.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of individuals.

        mutation:
            The probability that an individual mutates in a generation.

        length:
            The number of loci of a genome.

        seed:
            The seed of the fitness landscape.

    Examples:
        >>> from skcomplex.systems.biology.evolution import AdaptiveClimbingInteraction
        >>> AdaptiveClimbingInteraction('climbing', target='population', mutation=0.1).replacement
        'best-mutant'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mutation: Annotated[float, RealSet.closed(0, 1)] = 0.1,
        length: int = 20,
        seed: int = 0,
    ) -> None:
        super().__init__(label, target=target, strategy='trait', replacement='best-mutant', mutation=mutation)
        self.length = length
        self.seed = seed

    def _evaluate(self, strategies: Array, system: SystemViewProtocol) -> Array:
        """Return the random fitness of every genome.

        Args:
            strategies:
                The genomes.

            system:
                The system view of the interaction.

        Returns:
            fitness:
                The fitness of every genome.
        """
        return np.array(
            [
                AdaptiveClimbingInteraction._get_random_fitness(int(genome), self.seed)
                for genome in np.ravel(strategies)
            ],
        )

    def _mutate(self, children: Array, probability: float, rng: np.random.Generator, population: Array) -> Array:
        """Return the genomes, each with one random locus flipped.

        Each locus flips with the probability of mutation.

        Args:
            children:
                The genomes, one row per individual.

            probability:
                The probability that a genome mutates.

            rng:
                The random number generator.

            population:
                The genomes of the population.

        Returns:
            children:
                The mutated genomes.
        """
        flips = (rng.random(len(children)) < probability).astype(np.int64)
        loci = rng.integers(self.length, size=len(children))
        return (children.astype(np.int64) ^ (flips << loci)[:, None]).astype(float)

    @staticmethod
    def _get_random_fitness(genome: int, seed: int) -> float:
        """Return the fitness of a genome in the random energy system.

        The fitness is uniform in [0, 1] and fixed by the seed.
        """
        return float(np.random.default_rng([seed, genome]).random())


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

    Examples:
        >>> from skcomplex.systems.biology.evolution import MoranStepInteraction
        >>> MoranStepInteraction('moran', target='population', advantage=0.1).replacement
        'moran'
        >>> MoranStepInteraction('moran', target='population', payoff=((3, 0), (5, 1)), w=0.1).evaluation
        'population'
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


class TangledNatureLifeCycleInteraction(BirthDeathInteraction):
    """Life cycle of the organisms of the Tangled Nature system.

    The cycle is run by the visits of a phase drawn with replacement.

    A visited organism of type `S` reproduces with probability `1 / (1 + exp(-H(S)))`, where
    `H(S) = k / N sum_S' J(S, S') n(S') - mu N` reads the composition `n` of the population of `N` organisms, and is
    replaced by two offspring, whose genome bits flip with probability `p_mut` each. Then a random organism dies with
    probability `p_kill`. The couplings `J` are uniform in [-1, 1] between different types, 0 within a type, and fixed
    by `seed`.

    Args:
        label:
            The label of the life cycle.

        target:
            The path of the variable group of organisms.

        k:
            The strength of the couplings.

        mu:
            The limit of resources, which lowers reproduction in large populations.

        p_mut:
            The probability that a bit of an offspring's genome flips.

        p_kill:
            The probability that a visit kills a random organism.

        length:
            The number of bits of a genome.

        seed:
            The seed of the couplings.

        phase:
            The phase whose visits run the life cycle.

    Examples:
        >>> from skcomplex.systems.biology.evolution import TangledNatureLifeCycleInteraction
        >>> TangledNatureLifeCycleInteraction('evolution', target='organisms').offspring
        2
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        mu: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        p_mut: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        p_kill: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        length: int = 8,
        seed: int = 0,
        phase: str | None = 'generation',
    ) -> None:
        super().__init__(
            label,
            target=target,
            birth=self._compute_birth,
            offspring=2,
            inherit=('trait',),
            mutate=self._mutate_genome,
            schedule='member',
            phase=phase,
            replace=True,
            cull=self._compute_kill,
            pick='random',
        )
        self.k = k
        self.mu = mu
        self.p_mut = p_mut
        self.p_kill = p_kill
        self.length = length
        self.seed = seed

    @staticmethod
    @lru_cache(maxsize=16)
    def _get_couplings(seed: int, length: int) -> Array:
        """Return the random couplings `J(S, S')`, uniform in [-1, 1] and 0 within a type."""
        size = 2**length
        couplings = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(size, size))
        np.fill_diagonal(couplings, 0.0)
        return couplings

    def _compute_birth(self, agent: IndividualView, system: SystemView) -> float:
        """Return the probability that an organism of type `S` reproduces.

        The probability is `1 / (1 + exp(-H(S)))`.

        Args:
            agent:
                The organism.

            system:
                The system view of the life cycle.

        Returns:
            probability:
                The probability of reproduction.
        """
        composition = system.get_composition('target', 'trait')
        size = sum(composition.values())
        row = self._get_couplings(self.seed, self.length)[int(agent.trait)]
        coupling = sum(row[int(np.asarray(genome))] * count for genome, count in composition.items())
        return float(expit(system.get_parameter('k') / size * coupling - system.get_parameter('mu') * size))

    def _compute_kill(self, agent: IndividualView, system: SystemView) -> float:
        """Return the probability `p_kill` that a visit kills a random organism.

        Args:
            agent:
                The visited organism.

            system:
                The system view of the life cycle.

        Returns:
            probability:
                The probability of a death.
        """
        return system.get_parameter('p_kill')

    def _mutate_genome(self, values: dict[str, object], system: SystemViewProtocol) -> dict[str, object]:
        """Return the values of an offspring with mutated genome bits.

        Every genome bit flips with probability `p_mut`.

        Args:
            values:
                The values of the offspring, with the genome of its parent as `trait`.

            system:
                The system view of the life cycle.

        Returns:
            values:
                The values with the mutated genome.
        """
        genome = int(np.asarray(values['trait'], dtype=float))
        flips = np.flatnonzero(system.random_state.random(self.length) < system.get_parameter('p_mut'))
        return {**values, 'trait': float(genome ^ sum(1 << int(locus) for locus in flips))}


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

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.biology.evolution import MoranProcessSystem
        >>> float(MoranProcessSystem(n_individuals=10, mutants=3).prepare().system_.elements[0].trait.sum())
        3.0
        >>> dilemma = MoranProcessSystem(n_individuals=10, payoff=((3, 0), (5, 1)), w=0.1)
        >>> round(dilemma.get_fixation_probability(), 5)
        0.04315
    """

    _horizon = 100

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

        Examples:
            >>> from skcomplex.systems.biology.evolution import MoranProcessSystem
            >>> round(MoranProcessSystem(n_individuals=10, mutants=2).get_fixation_probability(), 6)
            0.2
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


class TangledNatureSystem(BaseSystem):
    """The Tangled Nature system of coevolving organisms.

    The types of the organisms interact through random couplings.

    Organisms of one random type start the run. Mutants spread through the space of genomes, and the population settles
    into quasi-stable configurations of a few dominant types, the q-ESS, that end in abrupt transitions, a punctuated
    equilibrium. The trait of an organism holds the bits of its genome. A generation is `N / p_kill` visits to organisms
    drawn with replacement, where `N` is the population at its start. The system has the group `organisms`.

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

    Args:
        organisms:
            The initial number of organisms.

        k:
            The strength of the couplings.

        mu:
            The limit of resources, which lowers reproduction in large populations.

        p_mut:
            The probability that a bit of an offspring's genome flips.

        p_kill:
            The probability that a chosen organism dies.

        length:
            The number of bits of a genome.

        landscape_seed:
            The seed of the couplings.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial type.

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
        - Christensen et al. 2002
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.biology.evolution import TangledNatureSystem
        >>> TangledNatureSystem(organisms=20, random_state=0).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 50

    _topics = ('coevolution', 'agents', 'punctuated equilibrium', 'ecosystems')

    def __init__(
        self,
        *,
        organisms: int = 100,
        k: float = 5.0,
        mu: float = 0.01,
        p_mut: float = 0.01,
        p_kill: float = 0.2,
        length: int = 8,
        landscape_seed: int = 0,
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
        self.organisms = organisms
        self.k = k
        self.mu = mu
        self.p_mut = p_mut
        self.p_kill = p_kill
        self.length = length
        self.landscape_seed = landscape_seed

    def _build_system(self) -> System:
        """Return the system of the Tangled Nature system."""
        genome = float(check_random_state(self.random_state).integers(2**self.length))
        life_cycle = TangledNatureLifeCycleInteraction(
            'evolution',
            target=ORGANISMS,
            k=self.k,
            mu=self.mu,
            p_mut=self.p_mut,
            p_kill=self.p_kill,
            length=self.length,
            seed=self.landscape_seed,
        )
        return System(
            self.label,
            elements=[TangledOrganismElement(ORGANISMS, trait=genome, n_members=self.organisms)],
            interactions=[life_cycle],
            solver=MesaSolver(phases={'generation': {'activation': 'visits', 'visits': 1 / self.p_kill}}),
        )


class AdaptiveClimbingSystem(BaseSystem):
    """A finite population that climbs a random fitness landscape.

    It climbs by mutation and strong selection.

    The population climbs to a local optimum in an adaptive walk, ever slower near the top. When every individual
    mutates in the same generation, which is likely only in small populations with a large `u`, it escapes to a lower
    genome and starts a new walk, the wandering regime. The system has the group `population`.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        n_individuals:
            The number of individuals.

        u:
            The probability that an individual mutates in a generation.

        length:
            The number of loci of a genome.

        landscape_seed:
            The seed of the fitness landscape.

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

    References:
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.evolution import AdaptiveClimbingSystem
        >>> AdaptiveClimbingSystem(n_individuals=5).prepare().system_.elements[0].n_members
        5
    """

    _horizon = 200

    _topics = ('fitness landscape', 'agents', 'random energy system', 'stochastic escape')

    def __init__(
        self,
        *,
        n_individuals: int = 10,
        u: float = 0.1,
        length: int = 20,
        landscape_seed: int = 0,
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
        self.n_individuals = n_individuals
        self.u = u
        self.length = length
        self.landscape_seed = landscape_seed

    def _build_system(self) -> System:
        """Return the system of a finite population."""
        fitness = AdaptiveClimbingInteraction._get_random_fitness(0, self.landscape_seed)
        return System(
            self.label,
            elements=[
                ClimbingIndividualElement('population', trait=0.0, fitness=fitness, n_members=self.n_individuals),
            ],
            interactions=[
                AdaptiveClimbingInteraction(
                    'climbing',
                    target='population',
                    mutation=self.u,
                    length=self.length,
                    seed=self.landscape_seed,
                ),
            ],
        )


class NKLandscapeSystem(BaseSystem):
    """Agents that climb Kauffman's NK fitness landscape until they reach local peaks.

    The agents start from random genomes.

    The landscape grows more rugged with `k`, from a single peak at `k = 0` to a random landscape at `k = n - 1`, so the
    climbers end on more peaks of lower fitness. The system has the group `climbers`. The landscape the climbers walk
    is fixed by `n_bits`, `k`, and `landscape_seed`, and needs no `prepare`. A genome is an integer whose bit `l` is
    locus `l`, or a sequence of `n_bits` bits with locus 0 first. `get_fitness` returns the fitness of one genome for
    any `n_bits`, `get_landscape` the fitnesses of all `2^n_bits` genomes indexed by their integers, and
    `get_local_maxima` the sorted genomes whose fitness exceeds that of every genome one bit away, about `2^n / (n + 1)`
    of them at `k = n - 1`. The last two hold the full landscape and take at most 20 bits.

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

    Args:
        climbers:
            The number of agents.

        n_bits:
            The number of bits of a genome.

        k:
            The number of other bits each bit interacts with.

        landscape_seed:
            The seed of the landscape.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial genomes.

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
        - Kauffman and Levin 1987
        - Downey 2018
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.biology.evolution import NKLandscapeSystem
        >>> NKLandscapeSystem(climbers=5, random_state=0).prepare().system_.elements[0].n_members
        5
        >>> len(NKLandscapeSystem(n_bits=6, k=0).get_local_maxima())
        1
    """

    _horizon = 50

    _topics = ('fitness landscape', 'agents', 'NK system', 'hill climbing', 'ruggedness')

    def __init__(
        self,
        *,
        climbers: int = 50,
        n_bits: int = 10,
        k: int = 2,
        landscape_seed: int = 0,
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
        self.climbers = climbers
        self.n_bits = n_bits
        self.k = k
        self.landscape_seed = landscape_seed

    def _check_landscape_size(self) -> None:
        """Raise an error when the landscape is too large to hold in full.

        Raises:
            ValidationError:
                The genome has more than 20 bits.
        """
        if self.n_bits > MAX_LANDSCAPE_BITS:
            error_msg = (
                f'NKLandscapeSystem holds the full landscape only up to {MAX_LANDSCAPE_BITS} bits, not n_bits='
                f'{self.n_bits}; call `get_fitness` for single genomes instead.'
            )
            raise ValidationError(error_msg)

    def _get_genome_code(self, genome: int | Sequence[int] | npt.ArrayLike) -> int:
        """Return the integer of a genome given as an integer or as bits.

        Args:
            genome:
                An integer whose bit `l` is locus `l`, or a sequence of `n_bits` bits with locus 0 first.

        Returns:
            code:
                The integer of the genome.

        Raises:
            ValidationError:
                The genome is out of range, or a sequence of another length or with an entry other than 0 or 1.
        """
        if isinstance(genome, (int, np.integer)) and not isinstance(genome, bool):
            if not 0 <= int(genome) < 2**self.n_bits:
                error_msg = f'The genome of NKLandscapeSystem must be an integer in [0, 2^{self.n_bits}), not {genome}.'
                raise ValidationError(error_msg)
            return int(genome)
        bits = np.asarray(genome)
        if bits.shape != (self.n_bits,) or not np.isin(bits, (0, 1)).all():
            error_msg = (
                f'The genome of NKLandscapeSystem must be an integer or a sequence of {self.n_bits} bits of 0 or 1, '
                f'not {genome!r}.'
            )
            raise ValidationError(error_msg)
        return int(np.sum(bits.astype(np.int64) << np.arange(self.n_bits)))

    def _build_system(self) -> System:
        """Return the system of agents on an NK landscape."""
        genomes = check_random_state(self.random_state).integers(0, 2**self.n_bits, size=self.climbers)
        fitness = [self.get_fitness(int(genome)) for genome in genomes]
        climbers = ClimberElement(
            'climbers',
            genome=genomes.astype(float),
            fitness=np.asarray(fitness),
            n_members=self.climbers,
        )
        climbing = ClimbingInteraction(
            'climbing',
            target='climbers',
            n=float(self.n_bits),
            k=float(self.k),
            seed=float(self.landscape_seed),
        )
        return System(self.label, elements=[climbers], interactions=[climbing])

    def get_fitness(self, genome: int | Sequence[int] | npt.ArrayLike) -> float:
        """Return the fitness of a genome on the landscape the climbers walk.

        Args:
            genome:
                An integer whose bit `l` is locus `l`, or a sequence of `n_bits` bits with locus 0 first.

        Returns:
            fitness:
                The mean contribution of the loci, in `[0, 1]`.

        Raises:
            ValidationError:
                The genome is out of range, or a sequence of another length or with an entry other than 0 or 1.
        """
        code = self._get_genome_code(genome)
        return ClimbingInteraction._get_nk_fitness(code, self.n_bits, self.k, self.landscape_seed)

    def get_landscape(self) -> Array:
        """Return the fitness of every genome, indexed by the integer of the genome.

        Returns:
            landscape:
                The array of the `2^n_bits` fitnesses.

        Raises:
            ValidationError:
                The genome has more than 20 bits.
        """
        self._check_landscape_size()
        n, k = self.n_bits, self.k
        tables = ClimbingInteraction._get_nk_tables(self.landscape_seed, n, k)
        bits = (np.arange(2**n)[:, np.newaxis] >> np.arange(n)) & 1
        total = np.zeros(2**n)
        for locus in range(n):
            index = sum(bits[:, (locus + offset) % n] << offset for offset in range(k + 1))
            total += tables[locus, index]
        return total / n

    def get_local_maxima(self) -> Indices:
        """Return the genomes whose fitness exceeds that of every genome one bit away.

        Returns:
            maxima:
                The sorted integers of the genomes.

        Raises:
            ValidationError:
                The genome has more than 20 bits.
        """
        landscape = self.get_landscape()
        genomes = np.arange(len(landscape))
        peaks = np.ones(len(landscape), dtype=bool)
        for locus in range(self.n_bits):
            peaks &= landscape > landscape[genomes ^ (1 << locus)]
        return np.flatnonzero(peaks)
