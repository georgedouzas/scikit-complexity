"""
# Evolution of bit strings

A population of random 8-bit genomes evolves by fitness-proportional reproduction and rare mutation on an additive
landscape, where every bit contributes on its own. Where the two alleles differ much the better one spreads, where
they differ little drift can fix the worse one, and the mean fitness climbs while the population loses its diversity.
"""

# %%
# The population has 100 genomes. Every step a tenth of them die and are replaced by copies of parents chosen in
# proportion to their fitness, with one bit flipped in one copy in twenty. The system only logs the size of the
# population, which stays 100. After the run, the share of genomes carrying the better allele at each of the 8 loci
# (rows, sorted by the gap between the two alleles, largest first) at every step (columns) is logged once as an
# image, dark for none and yellow for all, and the blueprint puts it first, as the primary view.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import EvolutionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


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
    """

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


SYSTEM = 'bit_string_evolution'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(origin='/alleles', name='share of the better allele, locus by step'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = BitStringEvolutionSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201.0))
landscape = np.random.default_rng(0)
zero_values, one_values = landscape.random(8), landscape.random(8)
snapshots = [trajectory.get_agents('genomes', frame) for frame in range(len(trajectory.times))]
bits = np.array([(snapshot.values['genome'].astype(int)[:, None] >> np.arange(8)) & 1 for snapshot in snapshots])
better = np.where(one_values > zero_values, bits.mean(axis=1), 1 - bits.mean(axis=1)).T
order = np.argsort(np.abs(one_values - zero_values))[::-1]
image = plt.get_cmap('viridis')(better[order])[:, :, :3].repeat(12, axis=0)
observer.recording_.log('alleles', rr.Image((255 * image).astype(np.uint8)), static=True)
observer.recording_.flush()

# %%
# Climbing the landscape
# ----------------------
# The fitness of a genome is the mean over its loci of the value of its allele, so the best genome takes the better
# allele everywhere. The mean fitness should rise from the random start towards that optimum, though drift in a
# population of 100 can lose the best genome for a while, and the number of distinct genomes should fall from about 80
# as selection fixes the better alleles.

optimum = np.maximum(zero_values, one_values).mean()
fitness = np.array([snapshot.values['fitness'] for snapshot in snapshots])
distinct = [len(np.unique(snapshot.values['genome'])) for snapshot in snapshots]
fig, (climb, diversity) = plt.subplots(1, 2, figsize=(11, 4))
climb.plot(trajectory.times, fitness.mean(axis=1), label='mean fitness')
climb.plot(trajectory.times, fitness.max(axis=1), label='best in the population')
climb.axhline(optimum, color='black', linestyle=':', label='optimum')
climb.set_xlabel('step')
climb.set_ylabel('fitness')
climb.set_title('Selection climbs the additive landscape')
climb.legend()
diversity.plot(trajectory.times, distinct)
diversity.set_xlabel('step')
diversity.set_ylabel('distinct genomes')
diversity.set_title('Diversity falls as the better alleles spread')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and selection raises the mean fitness of the population while
# its size stays at 100.


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted and value is not None and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a prepared system simulated with a frame duration and a random state."""
    return _configured(system, random_state=random_state).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(BitStringEvolutionSystem(random_state=0))

# Selection raises the mean fitness of the population while its size stays constant.
trajectory = _run(BitStringEvolutionSystem(random_state=0), 100)
fitness = [trajectory.get_agents('genomes', frame).values['fitness'].mean() for frame in (0, 100)]
assert fitness[1] > fitness[0] + 0.05
assert trajectory.get_values('genomes.count')[-1] == 100
