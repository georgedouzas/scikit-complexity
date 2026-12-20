"""
# Evolutionary optimisers

Differential evolution, particle swarm optimisation, and simulated annealing search the Rastrigin function, whose many
local minima surround the global minimum 0. Each is a process on a population of candidates, moved one generation per
step, and the best value it has seen falls with time.
"""

# %%
# The default system runs differential evolution with 40 candidates.

from collections.abc import Callable, Mapping, Sequence
from types import ModuleType, SimpleNamespace
from typing import Annotated, Any, ClassVar, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, cos, oo, pi
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, ObjectiveLaw, UpdateLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.core.components.types import SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MetropolisSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

SEEDS = 2**31
ANNEALING = 'annealing'
COOLED = 1e-3
N_DIM = 2
ALGORITHMS: dict[str, dict[str, object]] = {
    'differential-evolution': {'variant': 'DE/best/1/bin', 'weight': 0.5, 'crossover': 0.2},
    'particle-swarm': {'inertia': 0.9, 'cognitive': 2.0, 'social': 2.0},
    'evolution-strategy': {'offspring': None},
    'covariance-adaptation': {'sigma': 0.1},
}


class OptimizationInteraction(Interaction):
    """Move a group of candidates on an objective.

    It runs one generation of a pymoo algorithm, of the extra `optimization`, per step of discrete time. Every candidate
    holds a vector state in a box, from which the first generation starts. Every step asks the algorithm for candidates,
    evaluates the objective on their array, tells the algorithm the values, and writes the candidates of the generation
    into the members. The interaction reports `best`, the lowest value so far, and `mean`, the mean value of the
    generation, every step.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of candidates.

        state:
            The name of the vector state of the candidates.

        objective:
            The function of the array of candidates, one row per candidate, that returns their values.

        bounds:
            The lower and the upper bounds of the box, each a number or one number per component.

        algorithm:
            The pymoo algorithm, `'differential-evolution'`, `'particle-swarm'`, `'evolution-strategy'`, or
            `'covariance-adaptation'`.

        algorithm_params:
            The settings of the algorithm, or `None` for the defaults of `ALGORITHMS`. Differential evolution takes
            `variant`, the scheme of pymoo such as `'DE/best/1/bin'`, `weight`, the differential weight, and
            `crossover`, the crossover probability. Particle swarm takes `inertia`, the weight of the previous
            velocity, and `cognitive` and `social`, the attractions to the best positions of a particle and of the
            swarm. An evolution strategy takes `offspring`, the number of offspring per generation or `None` for the
            default of pymoo. Covariance matrix adaptation takes `sigma`, the initial step size relative to the box.

        phase:
            The name of the phase of the step the rule runs in, or `None` for the default phase.

    Raises:
        ValidationError:
            The algorithm is unknown, `algorithm_params` holds a key the algorithm does not take, or the objective is
            not callable, raised by `prepare`.
    """

    _reports: ClassVar[tuple[str, ...]] = ('best', 'mean')

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (UpdateLaw,)

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str,
        objective: Callable[[Array], npt.ArrayLike],
        bounds: tuple[npt.ArrayLike, npt.ArrayLike],
        algorithm: str = 'differential-evolution',
        algorithm_params: Mapping[str, object] | None = None,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.objective = objective
        self.bounds = bounds
        self.algorithm = algorithm
        self.algorithm_params = algorithm_params
        self.phase = phase

    def _get_setting(self, name: str) -> object:
        """Return a setting of the algorithm, from `algorithm_params` or else its default."""
        params = self.algorithm_params if isinstance(self.algorithm_params, Mapping) else {}
        return params.get(name, ALGORITHMS[self.algorithm][name])

    def _check_algorithm_params(self) -> None:
        """Raise an error for `algorithm_params` that are no dict or hold a key the algorithm does not take.

        Raises:
            ValidationError:
                The settings are no dict or hold an unknown key.
        """
        settings = ALGORITHMS[self.algorithm]
        self._check_option_params('algorithm_params', self.algorithm_params, 'algorithm', self.algorithm, settings)

    def _check(self) -> None:
        """Raise an error for an unknown algorithm, bad settings, or an uncallable objective.

        Raises:
            ValidationError:
                The algorithm is unknown, its settings are invalid, or the objective is not callable.
        """
        super()._check()
        self._check_variant('algorithm', self.algorithm, ALGORITHMS)
        self._check_algorithm_params()
        if not callable(self.objective):
            error_msg = f'The objective of {self.label!r} must be a function of the array of candidates.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of a step.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._advance, phase=self.phase)]

    @staticmethod
    def _load_pymoo(module: str) -> ModuleType:
        """Return a module of pymoo, which the extra `optimization` installs."""
        return load_extra(f'pymoo.{module}', 'optimization', 'OptimizationInteraction')

    def _get_differential_evolution(self, candidates: Array) -> object:
        """Return differential evolution from the candidates."""
        return self._load_pymoo('algorithms.soo.nonconvex.de').DE(
            pop_size=len(candidates),
            sampling=candidates,
            variant=self._get_setting('variant'),
            F=self._get_setting('weight'),
            CR=self._get_setting('crossover'),
        )

    def _get_particle_swarm(self, candidates: Array) -> object:
        """Return particle swarm optimisation from the candidates."""
        return self._load_pymoo('algorithms.soo.nonconvex.pso').PSO(
            pop_size=len(candidates),
            sampling=candidates,
            w=self._get_setting('inertia'),
            c1=self._get_setting('cognitive'),
            c2=self._get_setting('social'),
            adaptive=False,
        )

    def _get_evolution_strategy(self, candidates: Array) -> object:
        """Return an evolution strategy from the candidates."""
        strategy = self._load_pymoo('algorithms.soo.nonconvex.es').ES
        return strategy(pop_size=len(candidates), n_offsprings=self._get_setting('offspring'), sampling=candidates)

    def _get_covariance_adaptation(self, candidates: Array) -> object:
        """Return covariance matrix adaptation from the mean of the candidates."""
        adaptation = self._load_pymoo('algorithms.soo.nonconvex.cmaes').CMAES
        return adaptation(x0=candidates.mean(axis=0), sigma=self._get_setting('sigma'), pop_size=len(candidates))

    def _get_algorithm(self, candidates: Array, seed: int) -> object:
        """Return the named algorithm.

        It is set up on the box of the candidates with a seed.
        """
        makers: dict[str, Callable[[Array], object]] = {
            'differential-evolution': self._get_differential_evolution,
            'particle-swarm': self._get_particle_swarm,
            'evolution-strategy': self._get_evolution_strategy,
            'covariance-adaptation': self._get_covariance_adaptation,
        }
        size = candidates.shape[1]
        lower, upper = (np.broadcast_to(np.asarray(item, dtype=float), (size,)) for item in self.bounds)
        problem = self._load_pymoo('core.problem').Problem(n_var=size, n_obj=1, xl=lower, xu=upper)
        algorithm: Any = makers[self.algorithm](candidates)
        termination = self._load_pymoo('core.termination').NoTermination()
        algorithm.setup(problem, termination=termination, seed=seed, verbose=False)
        return algorithm

    @staticmethod
    def _get_members_of(generation: Array, size: int) -> Array:
        """Return one row per member from the candidates of a generation.

        It repeats them when they are fewer.
        """
        return generation[np.arange(size) % len(generation)]

    def _write(self, agents: Sequence[object], candidates: Array) -> None:
        """Write the candidates into the members."""
        for agent, row in zip(agents, self._get_members_of(candidates, len(agents)), strict=True):
            setattr(agent, self.state, row)

    def _advance(self, system: SystemViewProtocol) -> None:
        """Advance the population by one generation and report its values.

        It does not advance once the algorithm has converged.
        """
        agents = system.get_agents(self.target)
        if 'algorithm' not in system.storage:
            candidates = np.array([getattr(agent, self.state) for agent in agents], dtype=float)
            seed = int(system.random_state.integers(SEEDS))
            system.storage.update(algorithm=self._get_algorithm(candidates, seed), best=np.inf)
        algorithm: Any = system.storage['algorithm']
        if not algorithm.has_next():
            system.report('best', cast(float, system.storage['best']))
            system.report('mean', cast(float, system.storage['mean']))
            return
        population = algorithm.ask()
        generation = population.get('X')
        values = np.asarray(self.objective(generation), dtype=float).ravel()
        population.set('F', values[:, None])
        algorithm.tell(infills=population)
        best = min(cast(float, system.storage['best']), float(values.min()))
        system.storage.update(best=best, mean=float(values.mean()))
        self._write(agents, generation)
        system.report('best', best)
        system.report('mean', float(values.mean()))


class AnnealedCandidateElement(Element):
    """Candidate solution of the plane.

    Its coordinates are sampled one state at a time.

    Args:
        label:
            The label of the candidate or the group.

        x:
            The first coordinate.

        y:
            The second coordinate.

        space:
            The lattice whose sites hold one candidate each, or `None` for one candidate.
    """

    def __init__(
        self,
        label: str,
        x: object = 0.0,
        y: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.y = y


class AnnealingInteraction(Interaction):
    """Boltzmann weight of the energy of candidates at a temperature that falls geometrically.

    The objective of every candidate is its energy over the temperature of the time `t`,
    `E / (T * 1e-3 ** (t / generations))`, so the temperature falls to 1e-3 of its start over `generations` steps,
    and the `MetropolisSolver` of the system moves the state, such as
    `MetropolisSolver(moves={'candidates.x': 'gaussian'})`.
    It anneals a route of a salesman, the placement of a circuit, or the weights of a model.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of candidates on the sites of a lattice.

        state:
            The name of the state the moves change.

        energy:
            The function `energy(namespace)` of the energy of a candidate, which reads it as `namespace.target`.

        temperature:
            The temperature at the start.

        generations:
            The number of steps over which the temperature falls to 1e-3 of its start.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str,
        energy: Callable[[SimpleNamespace], Expression],
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
        generations: Annotated[float, RealSet.open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.energy = energy
        self.temperature = temperature
        self.generations = generations

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the objective of every candidate, its energy over the temperature of the time.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        state = getattr(self._get_member(context, 'target'), self.state)
        cooled = SR(context.temperature) * COOLED ** (context.t / context.generations)
        self.laws_: list[BaseLaw] = [ObjectiveLaw(SR(self.energy(context)) / cooled, state)]


class RunningBestElement(Element):
    """Lowest objective value of a search so far.

    Args:
        label:
            The label of the element.

        best:
            The value before the search starts.
    """

    def __init__(self, label: str, best: float = 1e300) -> None:
        super().__init__(label)
        self.best = best


class SearchCandidateElement(Element):
    """Candidate solution that holds a vector.

    Args:
        label:
            The label of the candidate or the group.

        x:
            The vector of the candidate, one row per candidate.

        n_members:
            The number of candidates, or `None` for one.
    """

    def __init__(self, label: str, x: npt.ArrayLike = (0.0, 0.0), n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class RunningBestInteraction(Interaction):
    """Keep the lowest value of an observable.

    It sets `best <- value if value < best else best`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds `best`.

        source:
            The path of the observable.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: Role,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the lowest value.

        Args:
            context:
                The namespace of the target and of the observable.
        """
        super()._prepare(context)
        best, value = context.target.best, context.source.value
        self.laws_ = [UpdateLaw(best, where(value < best, value, best))]


def _rastrigin(x: Expression, y: Expression) -> Expression:
    """Return the two-dimensional Rastrigin function at symbols."""
    return 20 + x**2 - 10 * cos(2 * pi * x) + y**2 - 10 * cos(2 * pi * y)


def _rosenbrock(x: Expression, y: Expression) -> Expression:
    """Return the two-dimensional Rosenbrock function at symbols."""
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


def _rastrigin_values(values: Array) -> Array:
    """Return the Rastrigin function of every candidate."""
    return 20.0 + (values**2 - 10.0 * np.cos(2.0 * np.pi * values)).sum(axis=1)


def _rosenbrock_values(values: Array) -> Array:
    """Return the Rosenbrock function of every candidate."""
    return (1.0 - values[:, 0]) ** 2 + 100.0 * (values[:, 1] - values[:, 0] ** 2) ** 2


def _rastrigin_energy(s: SimpleNamespace) -> Expression:
    """Return the Rastrigin function of a candidate of a sampling."""
    return _rastrigin(s.target.x, s.target.y)


def _rosenbrock_energy(s: SimpleNamespace) -> Expression:
    """Return the Rosenbrock function of a candidate of a sampling."""
    return _rosenbrock(s.target.x, s.target.y)


LANDSCAPES: dict[str, tuple[Callable[[SimpleNamespace], Expression], Callable[[Array], Array], float]] = {
    'rastrigin': (_rastrigin_energy, _rastrigin_values, 5.12),
    'rosenbrock': (_rosenbrock_energy, _rosenbrock_values, 2.048),
}


def _rastrigin_member(member: SimpleNamespace) -> Expression:
    """Return the Rastrigin function of a member, for an observable."""
    return _rastrigin(member.x, member.y)


def _rosenbrock_member(member: SimpleNamespace) -> Expression:
    """Return the Rosenbrock function of a member, for an observable."""
    return _rosenbrock(member.x, member.y)


MEMBER_ENERGIES = {'rastrigin': _rastrigin_member, 'rosenbrock': _rosenbrock_member}


class EvolutionaryOptimisersSystem(BaseSystem):
    """A population of candidates that searches a two-dimensional landscape.

    Each step is one generation. A population optimiser moves the candidates through `OptimizationInteraction`, and
    reports `search.best`. Simulated annealing samples every coordinate through `AnnealingInteraction` at a temperature
    that falls geometrically to 1e-3 of its start over `generations` steps, moved by a `MetropolisSolver`, and
    `tracker/record.best` holds the lowest energy it has reached, from the observable `search/lowest` that the catalog
    lists, so a run passes it in `observables` (Raman 2021 §6.3.3.3, §6.3.4). The system has the group `candidates`.

    Args:
        n_candidates:
            The number of candidates.

        algorithm:
            `'differential-evolution'`, `'particle-swarm'`, `'evolution-strategy'`, `'covariance-adaptation'`, or
            `'annealing'`.

        algorithm_params:
            The settings of a population optimiser, as `algorithm_params` of `OptimizationInteraction`, or `None` for
            its defaults. Annealing takes none, and reads `temperature`, `width`, and `generations`.

        landscape:
            `'rastrigin'` or `'rosenbrock'`.

        temperature:
            The initial temperature of annealing.

        width:
            The standard deviation of a move of annealing.

        generations:
            The number of steps over which annealing cools.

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

    Raises:
        ValidationError:
            The algorithm or the landscape is unknown, or annealing is given `algorithm_params`.

    References:
        - Raman 2021
        - Storn and Price 1997
        - Kirkpatrick, Gelatt, and Vecchi 1983
    """

    _topics = ('optimisation', 'evolutionary algorithm', 'annealing', 'fitness landscape')
    _extras = ('optimization',)

    def __init__(
        self,
        *,
        n_candidates: int = 40,
        algorithm: str = 'differential-evolution',
        algorithm_params: Mapping[str, object] | None = None,
        landscape: str = 'rastrigin',
        temperature: float = 5.0,
        width: float = 0.5,
        generations: float = 100.0,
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
        self.n_candidates = n_candidates
        self.algorithm = algorithm
        self.algorithm_params = algorithm_params
        self.landscape = landscape
        self.temperature = temperature
        self.width = width
        self.generations = generations

    def _get_annealing(self, start: Array, energy: Callable[[SimpleNamespace], Expression]) -> System:
        """Return candidates that anneal one state at a time, and the best-energy element.

        The search and the tracker of the best energy run side by side, and the tracker reads the lowest energy the
        candidates reach, the observable `search/lowest`.
        """
        candidates = AnnealedCandidateElement(
            'candidates',
            x=start[:, 0],
            y=start[:, 1],
            space=LatticeSpace((len(start),)),
        )
        samplers = [
            AnnealingInteraction(
                f'anneal_{state}',
                target='candidates',
                state=state,
                energy=energy,
                temperature=self.temperature,
                generations=self.generations,
            )
            for state in ('x', 'y')
        ]
        solver = MetropolisSolver(
            moves={'candidates.x': 'gaussian', 'candidates.y': 'gaussian'},
            schedule='colored',
            neighborhood=Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}),
            width=self.width,
        )
        return System(
            self.label,
            systems=[
                System('search', elements=[candidates], interactions=samplers, solver=solver),
                System('tracker', elements=[RunningBestElement('record')]),
            ],
            interactions=[RunningBestInteraction('update', target='tracker/record', source='search/lowest')],
        )

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        if (self.algorithm not in ALGORITHMS and self.algorithm != ANNEALING) or self.landscape not in LANDSCAPES:
            names = ', '.join((*ALGORITHMS, ANNEALING))
            error_msg = (
                f'EvolutionaryOptimisersSystem has algorithm={self.algorithm!r} and landscape={self.landscape!r}. '
                f'Use one of {names}, and one of {", ".join(LANDSCAPES)}.'
            )
            raise ValidationError(error_msg)
        if self.algorithm == ANNEALING and self.algorithm_params:
            error_msg = (
                f'EvolutionaryOptimisersSystem has algorithm_params={self.algorithm_params!r} with annealing. '
                'Annealing takes no algorithm_params. Set temperature, width, and generations instead.'
            )
            raise ValidationError(error_msg)
        energy, objective, bound = LANDSCAPES[self.landscape]
        start = check_random_state(self.random_state).uniform(-bound, bound, (self.n_candidates, N_DIM))
        if self.algorithm == ANNEALING:
            member = MEMBER_ENERGIES[self.landscape]
            lowest = Observable('search/lowest', member, group='candidates', kind='min')
            return self._get_annealing(start, energy).set_params(observables=(lowest,))
        candidates = SearchCandidateElement('candidates', x=start, n_members=self.n_candidates)
        search = OptimizationInteraction(
            'search',
            target='candidates',
            state='x',
            objective=objective,
            bounds=(-bound, bound),
            algorithm=self.algorithm,
            algorithm_params=self.algorithm_params,
        )
        return System(self.label, elements=[candidates], interactions=[search])


SYSTEM = 'evolutionary_optimisers'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = EvolutionaryOptimisersSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# The best value against the generation
# -------------------------------------
# `sweep` runs every optimiser from the same initial candidates, with a random stream of its own spawned from
# `random_state`, so the figure is the same on every build. Annealing, which cools geometrically, reports its best value
# through the tracker of the lowest energy its candidates reach.


def best(trajectory):
    """Return the best value of every generation after the first frame."""
    path = 'search.best' if 'search.best' in trajectory.names else 'tracker/record.best'
    return trajectory.get_values(path)[1:]


algorithms = ['differential-evolution', 'particle-swarm', 'annealing']
optimisers = EvolutionaryOptimisersSystem(random_state=1)
runs = sweep(optimisers, {'algorithm': algorithms}, scoring={'best': best}, random_state=1, horizon=100)
fig, ax = plt.subplots(figsize=(7, 4))
for algorithm, values in zip(runs['param_algorithm'], runs['score_best'], strict=True):
    ax.semilogy(np.asarray(values) + 1e-12, label=algorithm)
ax.set_xlabel('generation')
ax.set_ylabel('best value')
ax.set_title('Search on the Rastrigin function')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the best value of every algorithm never increases, the
# searches reach or approach the minima, wrong names and settings are refused, and annealing gathers candidates at the
# bottom of a well only as it cools.


PATHS = {
    'differential-evolution': 'search.best',
    'particle-swarm': 'search.best',
    'annealing': 'tracker/record.best',
}


def _best(algorithm: str, landscape: str = 'rastrigin') -> np.ndarray:
    """Return the best value of a run of 100 generations after the initial frame."""
    system = EvolutionaryOptimisersSystem(algorithm=algorithm, landscape=landscape, random_state=1)
    return system.prepare().simulate(horizon=100).get_values(PATHS.get(algorithm, 'search.best'))[1:]


class CandidateElement(Element):
    """Candidate with a vector state."""

    def __init__(self, label: str, x: npt.ArrayLike = (0.0, 0.0), n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


def _rastrigin_of_candidates(values: np.ndarray) -> np.ndarray:
    """Return the two-dimensional Rastrigin function of every candidate."""
    return 20.0 + (values**2 - 10.0 * np.cos(2.0 * np.pi * values)).sum(axis=1)


def _system(algorithm: object, count: int = 40, algorithm_params: object = None) -> System:
    """Return a population on the Rastrigin function with an algorithm and its settings."""
    start = np.random.default_rng(0).uniform(-5.12, 5.12, (count, 2))
    group = CandidateElement('swarm', x=start, n_members=count)
    search = OptimizationInteraction(
        'search',
        target='swarm',
        state='x',
        objective=_rastrigin_of_candidates,
        bounds=(-5.12, 5.12),
        algorithm=algorithm,
        algorithm_params=algorithm_params,
    )
    return System(elements=[group], interactions=[search])


def _square(s):
    """Return the energy `x^2` of a candidate."""
    return s.target.x**2


check_system(EvolutionaryOptimisersSystem(random_state=0))

# The best value of every algorithm never increases with the same seed.
for algorithm in PATHS:
    best = _best(algorithm)
    assert np.all(np.diff(best) <= 0)

# Differential evolution ends below 1e-3 on Rastrigin.
assert _best('differential-evolution')[-1] < 1e-3

# The other algorithms search the Rosenbrock landscape, whose start they improve on.
for algorithm in ['evolution-strategy', 'covariance-adaptation', 'annealing']:
    best = _best(algorithm, 'rosenbrock')
    assert best[-1] < best[0] or best[-1] < 1e-3

# An unknown algorithm or landscape is refused.
with expect_error(ValidationError, 'algorithm'):
    EvolutionaryOptimisersSystem(algorithm='ga', random_state=0).prepare()
with expect_error(ValidationError, 'landscape'):
    EvolutionaryOptimisersSystem(landscape='sphere', random_state=0).prepare()

# The best value is below 1e-3 by step 50 and never increases.
trajectory = _system('differential-evolution').set_params(random_state=1).prepare().simulate(horizon=50)
best = trajectory.get_values('search.best')[1:]
assert best[-1] < 1e-3
assert np.all(np.diff(best) <= 0)
assert np.asarray(trajectory.get_agents('swarm', 50).values['x'].tolist()).shape == (40, 2)

# Runs with the same seed are identical and the best value never increases.
for algorithm in ['differential-evolution', 'particle-swarm', 'evolution-strategy', 'covariance-adaptation']:
    first, second = (_system(algorithm).set_params(random_state=1).prepare().simulate(horizon=10) for _ in range(2))
    assert np.array_equal(first.get_values('search.best')[1:], second.get_values('search.best')[1:])
    first_final = np.asarray(first.get_agents('swarm', 10).values['x'].tolist())
    second_final = np.asarray(second.get_agents('swarm', 10).values['x'].tolist())
    assert np.array_equal(first_final, second_final)
    assert np.all(np.diff(first.get_values('search.best')[1:]) <= 0)

# The steps after the algorithm stops itself report the same values and keep the candidates.
trajectory = _system('covariance-adaptation').set_params(random_state=1).prepare().simulate(horizon=400)
best = trajectory.get_values('search.best')
assert best[-1] == best[-2]
assert np.array_equal(
    trajectory.get_agents('swarm', 399).values['x'].tolist(),
    trajectory.get_agents('swarm', 400).values['x'].tolist(),
)

# An unknown algorithm raises an error that names the interaction and lists the algorithms.
with expect_error(ValidationError, r"algorithm 'ga' of 'search'.*'differential-evolution'"):
    _system('ga').prepare()

# Settings the algorithm does not take, or no dict, raise an error that names the interaction.
for params, match in [
    ({'sigma': 0.2}, r"Unknown key 'sigma' in the algorithm_params of 'search'.*'variant'"),
    ([('weight', 0.5)], r"algorithm_params of 'search' are"),
]:
    with expect_error(ValidationError, match):
        _system('differential-evolution', algorithm_params=params).prepare()

# The settings of the algorithm reach pymoo, so other settings give another search.
default = _system('particle-swarm').set_params(random_state=1).prepare().simulate(horizon=5)
explicit = (
    _system('particle-swarm', algorithm_params={'inertia': 0.9})
    .set_params(random_state=1)
    .prepare()
    .simulate(horizon=5)
)
other = (
    _system('particle-swarm', algorithm_params={'inertia': 0.1})
    .set_params(random_state=1)
    .prepare()
    .simulate(horizon=5)
)
assert np.array_equal(default.get_values('search.best')[1:], explicit.get_values('search.best')[1:])
assert not np.array_equal(
    default.get_agents('swarm', 5).values['x'].tolist(),
    other.get_agents('swarm', 5).values['x'].tolist(),
)

# The system hands its settings to the search and refuses settings for annealing.
system = EvolutionaryOptimisersSystem(
    algorithm='evolution-strategy',
    algorithm_params={'offspring': 80},
    random_state=0,
).prepare()
assert system.system_.interactions[0].algorithm_params == {'offspring': 80}
with expect_error(ValidationError, 'algorithm_params'):
    EvolutionaryOptimisersSystem(algorithm='annealing', algorithm_params={'sigma': 0.1}, random_state=0).prepare()

# Candidates in the well `x^2` at temperature 5 gather at 0 only when the temperature falls.
for generations, low, high in [(10.0, 0.0, 0.01), (1e9, 1.0, 5.0)]:
    candidates = AnnealedCandidateElement('candidates', x=np.zeros(64), space=LatticeSpace((64,)))
    anneal = AnnealingInteraction(
        'anneal',
        target='candidates',
        state='x',
        energy=_square,
        temperature=5.0,
        generations=generations,
    )
    solver = MetropolisSolver(moves={'candidates.x': 'gaussian'}, width=0.5)
    system = System(elements=[candidates], interactions=[anneal], solver=solver, random_state=0).prepare()
    positions = system.simulate(horizon=40).get_values('candidates.x')[-1]
    assert low <= np.var(positions) < high
