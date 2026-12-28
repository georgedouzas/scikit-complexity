"""
# Tangled Nature

Organisms of many genome types help or harm each other through random couplings. Mutants explore the genome space,
and the ecosystem settles into quasi-stable configurations of a few dominant types that last for a while and then
collapse abruptly into new ones, a punctuated equilibrium.
"""

# %%
# One hundred organisms of a single random type start the run, with genomes of eight bits. The system's blueprint shows
# the number of distinct genome types alive, which jumps from one to about forty as mutants spread and then fluctuates
# around thirty. The abrupt transitions between quasi-stable configurations take thousands of generations, longer than
# this run.

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.special import expit

from shared.biology.evolution_finite_populations import IndividualElement
from shared.checks import check_system
from shared.general.agents import BirthDeathInteraction
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

ORGANISMS = 'organisms'


class IndividualView(AgentViewProtocol, Protocol):
    """View of an individual, with its states as attributes.

    The rules of `IndividualElement` read them with checked types.
    """

    trait: float
    fitness: float


class TangledOrganismElement(IndividualElement):
    """Organism of the Tangled Nature system, drawn by its distinct genomes."""

    _visual = ('histograms', {'color_by': 'trait', 'shown': ('distinct',)})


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
        phase: str = 'generation',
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
        return float(expit(system.get_constant('k') / size * coupling - system.get_constant('mu') * size))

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
        return system.get_constant('p_kill')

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
        flips = np.flatnonzero(system.random_state.random(self.length) < system.get_constant('p_mut'))
        return {**values, 'trait': float(genome ^ sum(1 << int(locus) for locus in flips))}


class TangledNatureSystem(BaseSystem):
    """The Tangled Nature system of coevolving organisms.

    The types of the organisms interact through random couplings.

    Organisms of one random type start the run. Mutants spread through the space of genomes, and the population settles
    into quasi-stable configurations of a few dominant types, the q-ESS, that end in abrupt transitions, a punctuated
    equilibrium. The trait of an organism holds the bits of its genome. A generation is `N / p_kill` visits to organisms
    drawn with replacement, where `N` is the population at its start. The system has the group `organisms`.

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
    """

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
            solver=MesaSolver(
                phases={'generation': {'laws': ['generation'], 'activation': 'visits', 'visits': 1 / self.p_kill}},
            ),
        )


SYSTEM = 'tangled_nature'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = TangledNatureSystem(random_state=0).prepare().simulate(observers=[observer], horizon=300)

# %%
# Population and dominant types
# -----------------------------
# The population should grow from 100 until the couplings and the limit of resources hold it near 340, and the
# single type of the start should give way to a coexisting set in which the most common type holds about a third.

frames = range(len(trajectory.times))
genomes = [trajectory.get_agents('organisms', frame).values['trait'] for frame in frames]
sizes = np.array([len(genome) for genome in genomes])
dominant = np.array([np.unique(genome, return_counts=True)[1].max() / len(genome) for genome in genomes])
fig, (population, share) = plt.subplots(1, 2, figsize=(11, 4))
population.plot(trajectory.times, sizes)
population.set_xlabel('step')
population.set_ylabel('organisms')
population.set_title('The population levels off')
share.plot(trajectory.times, dominant)
share.set_ylim(0, 1)
share.set_xlabel('step')
share.set_ylabel('share of the most common type')
share.set_title('A coexisting set of types replaces the founder')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the population persists while mutants spread over several
# types.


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


check_system(TangledNatureSystem(random_state=0))
assert '\nReferences:\n' in str(TangledNatureSystem.__doc__)
run = _run_until(TangledNatureSystem(random_state=1), 20, random_state=0)
assert run.get_values('organisms.n_members').min() > 0
assert len(np.unique(run.get_agents('organisms', 20).values['trait'])) > 3
