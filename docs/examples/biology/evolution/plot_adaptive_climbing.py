"""
# Adaptive climbing

A population under strong selection climbs a random fitness landscape one beneficial mutation at a time. Each step up
is harder to find than the last, so the walk slows near the top and stops on a local optimum.
"""

# %%
# Ten individuals with genomes of twenty sites mutate with probability 0.1. The default blueprint shows the mean
# fitness of the population climbing in steps.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.real_set import RealSet

from shared.biology.evolution_finite_populations import IndividualElement
from shared.checks import check_system
from shared.general.agents import EvolutionInteraction
from skcomplex.core.components.types import SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role


class ClimbingIndividualElement(IndividualElement):
    """Individual of a climbing population, drawn by its fitness."""

    _visual = ('agents', {'color_by': 'fitness'})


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


class AdaptiveClimbingSystem(BaseSystem):
    """A finite population that climbs a random fitness landscape.

    It climbs by mutation and strong selection.

    The population climbs to a local optimum in an adaptive walk, ever slower near the top. When every individual
    mutates in the same generation, which is likely only in small populations with a large `u`, it escapes to a lower
    genome and starts a new walk, the wandering regime. The system has the group `population`.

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
    """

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


SYSTEM = 'adaptive_climbing'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    AdaptiveClimbingSystem(n_individuals=10, u=0.1, length=20, landscape_seed=0, random_state=0)
    .prepare()
    .simulate(horizon=200, observers=[observer])
)

# %%
# An adaptive walk
# ----------------
# The best fitness in the population should rise in steps that grow ever rarer, the signature of an adaptive walk
# towards a local optimum. Averaging over several landscapes smooths the steps into a decelerating curve.

best = []
for seed in range(8):
    trajectory = (
        AdaptiveClimbingSystem(
            n_individuals=10,
            u=0.1,
            length=20,
            landscape_seed=seed,
            random_state=seed,
        )
        .prepare()
        .simulate(horizon=np.arange(201.0))
    )
    best.append(
        [trajectory.get_agents('population', frame).values['fitness'].max() for frame in range(len(trajectory.times))],
    )
best = np.array(best)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(trajectory.times, best.T, color='tab:blue', linewidth=0.6, alpha=0.6)
ax.plot(trajectory.times, best.mean(axis=0), color='black', label='mean of eight landscapes')
ax.set_xlabel('generation')
ax.set_ylabel('best fitness')
ax.set_title('Fitness rises in ever rarer steps')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; large populations only climb, and a single always mutating
# individual escapes to lower fitness.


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


check_system(AdaptiveClimbingSystem(n_individuals=10, u=0.1, length=20, landscape_seed=0, random_state=0))
assert '\nReferences:\n' in str(AdaptiveClimbingSystem.__doc__)
large = _run_until(AdaptiveClimbingSystem(n_individuals=10, u=0.1), 100, random_state=0)
fitness = [large.get_agents('population', frame).values['fitness'][0] for frame in range(101)]
assert np.all(np.diff(fitness) >= 0)
assert fitness[-1] > fitness[0]
single = _run_until(AdaptiveClimbingSystem(n_individuals=1, u=1.0), 100, random_state=0)
wandering = [single.get_agents('population', frame).values['fitness'][0] for frame in range(101)]
assert np.any(np.diff(wandering) < 0)
