"""
# NKCS

Species climb their own NK fitness landscapes, but every gene also depends on genes of other species, so each
adaptation reshapes the landscapes of the species that depend on it. Smooth landscapes keep the ecosystem adapting
forever, rugged ones freeze it once every species sits on a peak at the same time.
"""

# %%
# The example builds `NKCSSystem` with ten species coupled to two partners each. The observer saves every frame
# with the default blueprint, whose primary view is the count of species.

from collections.abc import Mapping, Sequence
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


class CoevolvingSpeciesView(AgentViewProtocol, Protocol):
    """View of a coevolving species, with its states as attributes.

    The rules of `CoevolvingSpeciesElement` read them with checked types.
    """

    genome: float
    fitness: float
    moves: float


class CoevolvingSpeciesElement(Element):
    """Species of an NKCS ecosystem, a genome with a fitness.

    The fitness depends on its own genes and on genes of other species.

    A `CoevolutionaryClimbingInteraction` mutates the genome and sets the fitness and the number of accepted moves of
    the last step.

    Args:
        label:
            The label of the species or of the group of species.

        genome:
            The bits of the genome, as an integer.

        fitness:
            The fitness of the genome against the current genomes of the other species.

        moves:
            Whether the species accepted a mutation in the last step.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        genome: Annotated[float | Array, NN] = 0.0,
        fitness: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        moves: Annotated[float | Array, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.genome = genome
        self.fitness = fitness
        self.moves = moves


class CoevolutionaryClimbingInteraction(Interaction):
    """Hill climbing of species on coupled NK landscapes, the NKCS model.

    Each species takes one point mutation per step.

    Every gene of a species contributes to its fitness through a random table of its own state, the states of the next
    `k` genes of the species, and the states of `c` random genes in each of `s` other species. The fitness of a species
    is the mean contribution of its `n` genes. At every step the species are picked in turn, and each flips one random
    bit and keeps the flip when it raises its fitness against the current genomes of the others. The tables, the
    partner species, and the coupled genes are fixed by `seed`.

    Args:
        label:
            The label of the interaction.

        species:
            The path of the group of species.

        n:
            The number of genes of every species.

        k:
            The number of genes of its own species each gene depends on.

        c:
            The number of genes of every partner species each gene depends on.

        s:
            The number of partner species of every species.

        seed:
            The seed of the landscapes and the couplings.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        species: Role,
        n: int = 12,
        k: int = 2,
        c: int = 1,
        s: int = 2,
        seed: int = 0,
    ) -> None:
        super().__init__(label)
        self.species = species
        self.n = n
        self.k = k
        self.c = c
        self.s = s
        self.seed = seed

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the climbing rule.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._climb)]

    def _climb(self, system: SystemView) -> None:
        """Let every species in turn try one point mutation, and update the fitness of all.

        Args:
            system:
                The system.
        """
        species = cast(list[CoevolvingSpeciesView], system.get_agents(self.species))
        genomes = [int(item.genome) for item in species]
        for index, item in enumerate(species):
            mutant = genomes[index] ^ (1 << int(system.random_state.integers(self.n)))
            trial = [*genomes[:index], mutant, *genomes[index + 1 :]]
            accepted = self._get_fitness(index, trial) > self._get_fitness(index, genomes)
            if accepted:
                genomes[index] = mutant
            item.moves = float(accepted)
        for index, item in enumerate(species):
            item.genome = float(genomes[index])
            item.fitness = self._get_fitness(index, genomes)

    def _get_fitness(self, index: int, genomes: list[int]) -> float:
        """Return the fitness of a species.

        It is the mean contribution of its genes at the current genomes.
        """
        partners, genes, tables = self._get_landscape(len(genomes), (self.n, self.k, self.c, self.s, self.seed))
        own = genomes[index]
        total = 0.0
        for locus in range(self.n):
            bits = [(own >> ((locus + offset) % self.n)) & 1 for offset in range(self.k + 1)]
            for slot, partner in enumerate(partners[index]):
                bits.extend((genomes[int(partner)] >> int(gene)) & 1 for gene in genes[index, locus, slot])
            key = sum(bit << position for position, bit in enumerate(bits))
            total += tables[index, locus, key]
        return total / self.n

    @staticmethod
    @lru_cache(maxsize=8)
    def _get_landscape(size: int, settings: tuple[int, int, int, int, int]) -> tuple[Array, Array, Array]:
        """Return the partner species, the coupled genes, and the tables.

        The coupled genes are those of every gene, and everything derives from `(n, k, c, s, seed)`.
        """
        n, k, c, s, seed = settings
        rng = np.random.default_rng(seed)
        others = [np.delete(np.arange(size), index) for index in range(size)]
        partners = np.array([rng.choice(choices, size=s, replace=False) for choices in others]).reshape(size, s)
        genes = rng.integers(0, n, size=(size, n, s, c))
        tables = rng.random((size, n, 2 ** (1 + k + c * s)))
        return partners.astype(float), genes.astype(float), tables


class NKCSSystem(BaseSystem):
    """The NKCS model of Kauffman and Johnsen.

    Species climb NK landscapes coupled to each other's genes.

    Every gene of a species depends on `k` genes of its own species and on `c` genes in each of `s` partner species. A
    species keeps a point mutation when it raises its fitness, which changes the landscapes of the species that depend
    on it, so adaptations trigger coevolutionary avalanches. Rugged landscapes, `k` above about `c s`, freeze the
    ecosystem once every species sits on a peak, and smoother ones keep it in a chaotic regime of endless adaptation.
    The system has the genomes `species.genome`, fitnesses `species.fitness`, and accepted mutations `species.moves` of
    the group `species`.

    Args:
        n_species:
            The number of species.

        n_genes:
            The number of genes of every species.

        k:
            The number of genes of its own species each gene depends on.

        c:
            The number of genes of every partner species each gene depends on.

        s:
            The number of partner species of every species.

        landscape_seed:
            The seed of the landscapes and the couplings.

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
        - Kauffman and Johnsen 1991
        - Thurner et al. 2018
    """

    _topics = ('coevolution', 'fitness landscape', 'avalanches', 'criticality', 'agents')

    def __init__(
        self,
        *,
        n_species: int = 10,
        n_genes: int = 12,
        k: int = 2,
        c: int = 1,
        s: int = 2,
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
        self.n_species = n_species
        self.n_genes = n_genes
        self.k = k
        self.c = c
        self.s = s
        self.landscape_seed = landscape_seed

    def _build_system(self) -> System:
        """Return the system of the NKCS model of Kauffman and Johnsen."""
        genomes = check_random_state(self.random_state).integers(0, 2**self.n_genes, size=self.n_species).astype(float)
        species = CoevolvingSpeciesElement('species', genome=genomes, n_members=self.n_species)
        climbing = CoevolutionaryClimbingInteraction(
            'climbing',
            species='species',
            n=self.n_genes,
            k=self.k,
            c=self.c,
            s=self.s,
            seed=self.landscape_seed,
        )
        return System(self.label, elements=[species], interactions=[climbing])


SYSTEM = 'nkcs'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = NKCSSystem(random_state=0).prepare().simulate(horizon=200, observers=[observer])

# %%
# Frozen and chaotic regimes
# --------------------------
# The accepted mutations per step should die out for `k` well above `c s = 2` and keep going for smaller `k`.

fig, ax = plt.subplots(figsize=(8, 4.5))
for k in (0, 2, 8):
    run = NKCSSystem(k=k, random_state=0).prepare().simulate(horizon=200)
    moves = [run.get_agents('species', frame).values['moves'].sum() for frame in range(201)]
    ax.plot(np.convolve(moves, np.ones(10) / 10, mode='same'), label=f'k = {k}')
ax.set_xlabel('step')
ax.set_ylabel('accepted mutations per step')
ax.set_title('Coevolutionary activity against ruggedness')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and for `k` far above `c s` the species freeze while for `k = 0`
# they keep adapting.


def _late_moves(k, seed):
    """Return the accepted mutations of the last 100 of 300 steps of an NKCS ecosystem."""
    run = (
        NKCSSystem(k=k, landscape_seed=seed, random_state=seed)
        .prepare()
        .system_.set_params(random_state=seed)
        .prepare()
        .simulate(horizon=300)
    )
    return float(sum(run.get_agents('species', frame).values['moves'].sum() for frame in range(200, 301)))


check_system(NKCSSystem(random_state=0))
assert sum(_late_moves(8, seed) for seed in range(4)) == 0
assert sum(_late_moves(0, seed) for seed in range(4)) > 0
