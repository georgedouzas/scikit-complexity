"""
# NK landscape

Fifty climbers start from random genomes on Kauffman's NK landscape and accept every single mutation that raises their
fitness. They climb quickly and stop on local peaks. The more the genes interact, the more rugged the landscape, and
the more different peaks trap the climbers.
"""

# %%
# Fifty climbers have genomes of ten genes, each interacting with two others. The default blueprint shows their
# mean fitness rising quickly and levelling off as they stop on local peaks.

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Indices, Observable, Role, check_random_state

MAX_LANDSCAPE_BITS = 20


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
    """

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


SYSTEM = 'nk_landscape'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NKLandscapeSystem(climbers=50, n_bits=10, k=2, landscape_seed=0, random_state=0)
    .prepare()
    .simulate(horizon=50, observers=[observer])
)

# %%
# Ruggedness
# ----------
# With `k = 0` the landscape has a single peak and every climber should reach it, while with larger `k` the climbers
# should end on ever more distinct peaks, nearly one per climber on the random landscape `k = n - 1`.


def final_climbers(k):
    """Return the final genomes and fitnesses of a run with `k` interactions."""
    trajectory = (
        NKLandscapeSystem(climbers=50, n_bits=10, k=k, landscape_seed=0, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(151.0))
    )
    climbers = trajectory.get_agents('climbers', len(trajectory.times) - 1)
    return climbers.values['genome'], climbers.values['fitness']


ks = [0, 2, 4, 6, 9]
peaks = [len({str(genome) for genome in final_climbers(k)[0]}) for k in ks]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, peaks, 'o-')
ax.set_xlabel('interactions k')
ax.set_ylabel('distinct final genomes of 50 climbers')
ax.set_title(f'One peak at k = 0, {peaks[-1]} peaks at k = 9')
plt.show()

# %%
# Local maxima of the landscape
# -----------------------------
# The landscape the climbers walk is public: `get_local_maxima` returns the genomes that beat every one-bit mutant.
# Their number should grow with `k`, from the single peak at `k = 0` to about `2^n / (n + 1) ≈ 93` on the random
# landscape `k = n - 1`, dashed. Each count is the mean over ten landscapes.

counts = [
    np.mean([len(NKLandscapeSystem(n_bits=10, k=k, landscape_seed=seed).get_local_maxima()) for seed in range(10)])
    for k in range(10)
]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(10), counts, 'o-', label='mean over ten landscapes')
ax.axhline(2**10 / 11, color='grey', linestyle='--', label='2^n / (n + 1)')
ax.set_xlabel('interactions k')
ax.set_ylabel('local maxima of 1024 genomes')
ax.set_title(f'{counts[-1]:.1f} local maxima at k = 9')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; climbers never lose fitness and end on local maxima, all find
# the single peak without epistasis, and the landscape, its peaks, and the fitness of a genome agree.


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


check_system(NKLandscapeSystem(climbers=50, n_bits=10, k=2, landscape_seed=0, random_state=0))
assert '\nReferences:\n' in str(NKLandscapeSystem.__doc__)
rugged = _run_until(NKLandscapeSystem(climbers=20, k=4, random_state=0), 30, random_state=0)
start, end = (rugged.get_agents('climbers', frame).values['fitness'] for frame in (0, 30))
assert np.all(end >= start)
smooth = _run_until(NKLandscapeSystem(climbers=20, k=0, random_state=0), 150, random_state=0)
assert len(np.unique(smooth.get_agents('climbers', 150).values['fitness'])) == 1

system = NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0)
run = system.prepare().simulate(horizon=30)
climbers = run.get_agents('climbers', len(run.times) - 1).values
assert climbers['genome'].tolist() == [932.0, 924.0, 796.0, 796.0, 932.0]
np.testing.assert_allclose(climbers['fitness'], [0.70849087, 0.70972109, 0.73279096, 0.73279096, 0.70849087], rtol=1e-6)

system = NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0).prepare()
climbers = system.simulate(horizon=1).get_agents('climbers', 0).values
assert climbers['fitness'].tolist() == [system.get_fitness(int(genome)) for genome in climbers['genome']]

system = NKLandscapeSystem(n_bits=10)
fitness = system.get_fitness(5)
assert fitness == system.get_fitness([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
assert 0 <= fitness <= 1
for genome in [-1, 1024, [1, 0, 1], [2, 0, 0, 0, 0, 0, 0, 0, 0, 0]]:
    with expect_error(ValidationError, 'genome of NKLandscapeSystem'):
        NKLandscapeSystem(n_bits=10).get_fitness(genome)

system = NKLandscapeSystem(n_bits=10, k=2)
landscape = system.get_landscape()
assert landscape.shape == (1024,)
assert landscape.tolist() == [system.get_fitness(genome) for genome in range(1024)]

system = NKLandscapeSystem(n_bits=21)
for method in (system.get_landscape, system.get_local_maxima):
    with expect_error(ValidationError, 'n_bits'):
        method()

smooth = NKLandscapeSystem(n_bits=10, k=0)
assert smooth.get_local_maxima().tolist() == [int(np.argmax(smooth.get_landscape()))]
counts = [len(NKLandscapeSystem(n_bits=10, k=9, landscape_seed=seed).get_local_maxima()) for seed in range(20)]
assert abs(np.mean(counts) - 2**10 / 11) <= 0.1 * 2**10 / 11

system = NKLandscapeSystem(climbers=20, n_bits=8, k=3, random_state=0)
run = system.prepare().simulate(horizon=300)
genomes = run.get_agents('climbers', len(run.times) - 1).values['genome']
assert set(genomes.astype(int).tolist()) <= set(system.get_local_maxima().tolist())
