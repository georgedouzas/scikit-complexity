"""Evolutionary computation systems: bit strings evolving on a fitness landscape."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.types import SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.agents import EvolutionInteraction


class BitStringElement(Element):
    """Agent whose genome is a string of bits, with the fitness of that genome.

    The genome is stored as the integer it spells.

    Args:
        label:
            The label of the agent or group.

        genome:
            The initial genome, an integer whose binary digits are the bits.

        fitness:
            The initial fitness.

        n_members:
            The number of agents, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.evolutionary_computation import BitStringElement
        >>> group = BitStringElement('genomes', genome=[0, 1, 2, 3], n_members=4)
        >>> group.label, group.n_members
        ('genomes', 4)
    """

    _visual = ('agents', {'color_by': 'fitness'})

    def __init__(
        self,
        label: str,
        *,
        genome: Annotated[object, NN] = 0.0,
        fitness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.genome = genome
        self.fitness = fitness


class ReproductionInteraction(EvolutionInteraction):
    """Death at a constant rate and replacement by mutated copies of fit parents.

    The parents are chosen in proportion to their fitness. It is the death-birth replacement of `EvolutionInteraction`,
    with parents drawn among all agents, on genomes stored as the integers their bits spell. A newborn has one random
    bit flipped with probability `mutation`. The fitness of a genome is the mean over its loci of a value given to each
    allele of each locus, an additive landscape with one value for a 0 and one for a 1 at every locus.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of bit strings.

        death:
            The probability that an agent dies in a step.

        mutation:
            The probability that a newborn has one random bit flipped.

        zero_values:
            The value of a 0 at every locus.

        one_values:
            The value of a 1 at every locus.

    Examples:
        >>> from skcomplex.systems.computer_science.evolutionary_computation import ReproductionInteraction
        >>> ReproductionInteraction(
        ...     'reproduction', target='genomes', zero_values=(0.1, 0.2), one_values=(0.9, 0.3)
        ... ).mutation
        0.05
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        death: Annotated[float, RealSet.closed(0, 1)] = 0.1,
        mutation: Annotated[float, RealSet.closed(0, 1)] = 0.05,
        zero_values: tuple[float, ...] = (),
        one_values: tuple[float, ...] = (),
    ) -> None:
        super().__init__(
            label,
            target=target,
            strategy='genome',
            selection='proportional',
            replacement='death-birth',
            mutation=mutation,
            death=death,
            parents='all',
        )
        self.zero_values = zero_values
        self.one_values = one_values

    def _evaluate(self, strategies: Array, system: SystemViewProtocol) -> Array:
        """Return the fitness of every genome on the additive landscape.

        Args:
            strategies:
                The genomes.

            system:
                The system view of the interaction.

        Returns:
            fitness:
                The fitness of every genome.
        """
        return ReproductionInteraction._get_fitness_of(
            np.ravel(strategies),
            np.asarray(self.zero_values),
            np.asarray(self.one_values),
        )

    def _mutate(self, children: Array, probability: float, rng: np.random.Generator, population: Array) -> Array:
        """Return the genomes of the newborns, each with one random bit flipped.

        The bit is flipped with the probability of mutation.

        Args:
            children:
                The genomes, one row per newborn.

            probability:
                The probability that a newborn mutates.

            rng:
                The random number generator.

            population:
                The genomes of the population.

        Returns:
            children:
                The mutated genomes.
        """
        flips = (rng.random(len(children)) < probability).astype(np.int64)
        loci = rng.integers(0, len(self.zero_values), size=len(children))
        return (children.astype(np.int64) ^ (flips << loci)[:, None]).astype(float)

    @staticmethod
    def _get_bits(genomes: Array, n_bits: int) -> npt.NDArray[np.int64]:
        """Return the bits of integer genomes, one row per genome."""
        return (genomes.astype(np.int64)[:, None] >> np.arange(n_bits)) & 1

    @staticmethod
    def _get_fitness_of(genomes: Array, zero_values: Array, one_values: Array) -> Array:
        """Return the mean over the loci of the value of each genome's allele."""
        bits = ReproductionInteraction._get_bits(genomes, zero_values.size)
        return np.where(bits == 1, one_values, zero_values).mean(axis=1)


class BitStringEvolutionSystem(BaseSystem):
    """A population of bit strings that evolves on a random additive fitness landscape.

    Every step each agent dies with a constant probability, and the dead are replaced by copies of parents chosen in
    proportion to their fitness, with one bit flipped with a small probability, so the mean fitness climbs. The system
    has the group `genomes` of states `genome` and `fitness`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The size of the population, which stays constant.

        n_bits:
            The number of bits of a genome.

        death:
            The probability that an agent dies in a step.

        mutation:
            The probability that a newborn has one random bit flipped.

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
        - Downey 2018

    Examples:
        >>> from skcomplex.systems.computer_science.evolutionary_computation import BitStringEvolutionSystem
        >>> BitStringEvolutionSystem(n_agents=10, n_bits=4, random_state=0).prepare().system_.interactions[0].target
        'genomes'
    """

    _horizon = 100

    _topics = ('evolution', 'agents', 'fitness landscape', 'genetic algorithm')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        n_bits: int = 8,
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
        self.n_bits = n_bits
        self.death = death
        self.mutation = mutation

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        zero_values, one_values = rng.random(self.n_bits), rng.random(self.n_bits)
        genomes = rng.integers(0, 2**self.n_bits, size=self.n_agents).astype(float)
        fitness = ReproductionInteraction._get_fitness_of(genomes, zero_values, one_values)
        reproduction = ReproductionInteraction(
            'reproduction',
            target='genomes',
            death=self.death,
            mutation=self.mutation,
            zero_values=tuple(zero_values.tolist()),
            one_values=tuple(one_values.tolist()),
        )
        return System(
            self.label,
            elements=[BitStringElement('genomes', genome=genomes, fitness=fitness, n_members=self.n_agents)],
            interactions=[reproduction],
        )
