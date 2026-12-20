"""
# Galton-Watson branching process

Every individual leaves a Poisson number of children, one per individual on average at criticality. Populations of
ten founders then wander up and down from generation to generation, and one after another they die out, even though
the mean size stays constant.
"""

# %%
# The system runs one population of ten founders with mean offspring `m = 1` for 40 generations and logs its size.
# Seven more independent populations are run alike, and the sizes of all eight are logged as time series after the run,
# and the blueprint puts them first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Call, Observable, Role

OFFSPRING_LAWS = ('poisson', 'geometric')


PROBABILITY_TOLERANCE = 1e-9


class IndividualView(AgentViewProtocol, Protocol):
    """View of an individual of a branching process, with its values as attributes."""

    generation: float


class IndividualElement(Element):
    """Individuals of a branching process, each with its generation `generation`.

    Args:
        label:
            The label of the individuals.

        generation:
            The initial generation, one per individual or shared.

        n_members:
            The number of individuals, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'generation'})

    def __init__(
        self,
        label: str,
        *,
        generation: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.generation = generation


class GenerationElement(Element):
    """The size of the current generation of a branching process, as one count.

    Args:
        label:
            The label of the generation.

        count:
            The initial number of individuals.
    """

    def __init__(self, label: str, *, count: Annotated[float, NN] = 1.0) -> None:
        super().__init__(label)
        self.count = count


class BranchingInteraction(Interaction):
    """Replacement of every individual by a random number of offspring at every step.

    The offspring belong to the next generation and act from the next step on, so every step is one generation. The
    number of offspring is Poisson or geometric of mean `m`, or drawn from the probabilities `p_k` of `k` offspring.

    Args:
        label:
            The label of the interaction.

        target:
            The individuals that reproduce and die.

        m:
            The mean number of offspring of an individual for a Poisson or geometric law.

        offspring:
            The law of the number of offspring, `'poisson'`, `'geometric'`, or the probabilities of 0, 1, 2, and more
            offspring, which sum to 1.

    Raises:
        ValidationError:
            The offspring law is unknown, or its probabilities are negative or do not sum to 1.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'population',
        m: float = 1.0,
        offspring: str | Sequence[float] = 'poisson',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.offspring = offspring

    @staticmethod
    def _check_offspring(offspring: str | Sequence[float]) -> None:
        """Raise an error for an unknown offspring law or invalid probabilities."""
        if isinstance(offspring, str):
            if offspring not in OFFSPRING_LAWS:
                error_msg = (
                    f'Unknown offspring law {offspring!r}. Use one of {", ".join(OFFSPRING_LAWS)}, '
                    'or a sequence of probabilities.'
                )
                raise ValidationError(error_msg)
            return
        probabilities = np.asarray(offspring, dtype=float)
        if probabilities.ndim != 1 or (probabilities < 0).any() or abs(probabilities.sum() - 1) > PROBABILITY_TOLERANCE:
            error_msg = f'The offspring probabilities {list(offspring)} must be nonnegative and sum to 1.'
            raise ValidationError(error_msg)

    @staticmethod
    def _draw_offspring(offspring: str | Sequence[float], m: float, count: int, rng: np.random.Generator) -> int:
        """Return the total number of offspring of `count` individuals.

        The total is a Poisson draw of mean `count m`, a negative binomial draw for geometric offspring, or the sum of a
        multinomial draw over the numbers of offspring of a finite law.
        """
        if count == 0:
            return 0
        if offspring == 'poisson':
            return int(rng.poisson(count * m))
        if offspring == 'geometric':
            return int(rng.negative_binomial(count, 1 / (1 + m)))
        probabilities = np.asarray(offspring, dtype=float)
        return int(rng.multinomial(count, probabilities / probabilities.sum()) @ np.arange(len(probabilities)))

    def _check(self) -> None:
        """Raise an error for an offspring law the interaction cannot take.

        Raises:
            ValidationError:
                The offspring law is unknown, or its probabilities are negative or do not sum to 1.
        """
        super()._check()
        self._check_offspring(self.offspring)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the reproduction of every individual as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._replace)]

    def _replace(self, agent: IndividualView, system: SystemView) -> None:
        """Create the offspring of an individual and remove it."""
        for _ in range(self._draw_offspring(self.offspring, self.m, 1, system.random_state)):
            agent.create(generation=agent.generation + 1)
        agent.remove()


class GenerationInteraction(Interaction):
    """Replacement of the size of a generation by the total offspring of its members.

    The total is drawn at once, as a Poisson draw of mean `n m`, a negative binomial draw for geometric offspring, or
    the sum of a multinomial draw over the numbers of offspring of a finite law, so every step is one generation.

    Args:
        label:
            The label of the interaction.

        target:
            The size of the generation.

        m:
            The mean number of offspring of an individual for a Poisson or geometric law.

        offspring:
            The law of the number of offspring, `'poisson'`, `'geometric'`, or the probabilities of 0, 1, 2, and more
            offspring, which sum to 1.

    Raises:
        ValidationError:
            The offspring law is unknown, or its probabilities are negative or do not sum to 1.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'population',
        m: float = 1.0,
        offspring: str | Sequence[float] = 'poisson',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.offspring = offspring

    def _check(self) -> None:
        """Raise an error for an offspring law the interaction cannot take.

        Raises:
            ValidationError:
                The offspring law is unknown, or its probabilities are negative or do not sum to 1.
        """
        super()._check()
        BranchingInteraction._check_offspring(self.offspring)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw of the size of the next generation as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        count = context.target.count
        self.laws_: list[BaseLaw] = [UpdateLaw(count, Call(self._draw_total, (count,), random=True))]

    def _draw_total(self, t: float, count: float, *, random_state: np.random.Generator) -> float:
        """Return the total number of offspring of `count` individuals."""
        return float(BranchingInteraction._draw_offspring(self.offspring, self.m, int(count), random_state))


class GaltonWatsonSystem(BaseSystem):
    """A Galton-Watson branching process with Poisson, geometric, or finite offspring.

    Every step is one generation.

    The mean size of generation `n` is `n_individuals m^n`, where `m` is the mean number of offspring. The process dies
    out with certainty for `m <= 1`, unless every individual has exactly one offspring, and survives with a positive
    probability for `m > 1`. With `individuals`, the system has the group `population`, whose count is the size of the
    current generation. Without it, the system has the state `population.count` alone, whose next value is drawn as
    the total offspring of the generation, so a large generation costs no more than a small one. The system draws
    nothing when it is prepared, so the `random_state` of `simulate` seeds its runs.

    Args:
        n_individuals:
            The size of the first generation.

        m:
            The mean number of offspring of an individual for a Poisson or geometric law.

        offspring:
            The law of the number of offspring, `'poisson'`, `'geometric'`, or the probabilities of 0, 1, 2, and more
            offspring, which sum to 1.

        individuals:
            Whether every individual is an agent of the group `population`, or only the size of the generation is
            tracked.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The offspring law is unknown, or its probabilities are negative or do not sum to 1.

    References:
        - Watson and Galton 1875
        - Gros 2015
        - Jensen 2023
    """

    _topics = ('branching process', 'agents', 'extinction', 'criticality')

    def __init__(
        self,
        *,
        n_individuals: int = 10,
        m: float = 1.0,
        offspring: str | Sequence[float] = 'poisson',
        individuals: bool = True,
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
        self.m = m
        self.offspring = offspring
        self.individuals = individuals

    def _build_system(self) -> System:
        """Return the first generation and its reproduction, by individual or by count."""
        if self.individuals:
            element: Element = IndividualElement('population', n_members=self.n_individuals)
            reproduction: Interaction = BranchingInteraction(
                'reproduction',
                target='population',
                m=self.m,
                offspring=self.offspring,
            )
        else:
            element = GenerationElement('population', count=float(self.n_individuals))
            reproduction = GenerationInteraction(
                'reproduction',
                target='population',
                m=self.m,
                offspring=self.offspring,
            )
        return System(self.label, elements=[element], interactions=[reproduction])


SYSTEM = 'galton_watson'


def sizes(trajectory):
    """Return the size of the population at every generation."""
    return np.array([len(trajectory.get_agents('population', frame).ids) for frame in range(len(trajectory.times))])


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/sizes', name='population sizes', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = GaltonWatsonSystem(n_individuals=10).prepare()
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(41.0))
runs = [trajectory] + [
    system.set_params(random_state=seed).prepare().simulate(horizon=np.arange(41.0)) for seed in range(1, 8)
]
for index, run in enumerate(runs):
    observer.recording_.send_columns(
        f'sizes/population_{index}',
        indexes=[rr.TimeColumn('sim_time', duration=run.times)],
        columns=rr.Scalars.columns(scalars=sizes(run)),
    )
observer.recording_.flush()

# %%
# Extinction probability
# ----------------------
# With Poisson offspring the generating function is `f(s) = exp(m (s - 1))`. Starting from one individual, the
# probability to be extinct by generation `n` is the `n`-th iterate of `f` from 0, and the ultimate extinction
# probability is the smallest root of `q = f(q)`: 1 up to `m = 1` and below 1 above it. The share of 100 runs extinct
# after 12 generations should follow the 12-th iterate.

rates = np.linspace(0.5, 2.0, 7)
founders = [GaltonWatsonSystem(n_individuals=1, m=m).prepare() for m in rates]
extinct = [
    np.mean(
        [
            len(
                founder.set_params(random_state=seed)
                .prepare()
                .simulate(horizon=np.arange(13.0))
                .get_agents('population', 12)
                .ids,
            )
            == 0
            for seed in range(100)
        ],
    )
    for founder in founders
]
grid = np.linspace(0.5, 2.0, 100)
iterate, ultimate = np.zeros_like(grid), np.zeros_like(grid)
for _ in range(12):
    iterate = np.exp(grid * (iterate - 1))
for _ in range(5000):
    ultimate = np.exp(grid * (ultimate - 1))
fig, (paths, extinction) = plt.subplots(1, 2, figsize=(11, 4))
for run in runs:
    paths.plot(run.times, sizes(run))
paths.set_xlabel('generation')
paths.set_ylabel('population size')
paths.set_title('Critical populations die out one by one')
extinction.plot(rates, extinct, 'o', label='simulated, 100 runs')
extinction.plot(grid, iterate, 'k--', label='extinct by generation 12')
extinction.plot(grid, ultimate, 'k:', label='ultimate extinction q')
extinction.set_xlabel('mean offspring m')
extinction.set_ylabel('extinction probability')
extinction.set_title('Extinction is certain up to m = 1')
extinction.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Galton-Watson generations grow as `Z0 m^n` for every
# offspring law and reject invalid ones.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(GaltonWatsonSystem(n_individuals=10))

# Check that the mean generation size is `Z0 m^n`, and that subcritical processes die out.
sizes = [
    _run(GaltonWatsonSystem(n_individuals=50, m=1.2), 5, random_state=seed).get_values('population.count')[-1]
    for seed in range(30)
]
np.testing.assert_allclose(np.mean(sizes), 50 * 1.2**5, rtol=0.15, atol=0.0)
assert _run(GaltonWatsonSystem(n_individuals=10, m=0.5), 30).get_values('population.count')[-1] == 0

# Check that geometric offspring of mean 0.8 give generation 3 a mean of 0.8 cubed.
for individuals in (True, False):
    system = GaltonWatsonSystem(n_individuals=200, m=0.8, offspring='geometric', individuals=individuals)
    system.set_params(random_state=np.random.default_rng(0)).prepare()
    sizes = [system.simulate(3).get_values('population.count')[-1] for seed in range(100)]
    np.testing.assert_allclose(np.mean(sizes) / 200, 0.8**3, rtol=0.1, atol=0.0)

# Check that the offspring probabilities `[0.25, 0.5, 0.25]` have the mean 1.
for individuals in (True, False):
    system = GaltonWatsonSystem(n_individuals=1, offspring=[0.25, 0.5, 0.25], individuals=individuals)
    system.set_params(random_state=np.random.default_rng(0)).prepare()
    sizes = [system.simulate(1).get_values('population.count')[-1] for seed in range(800)]
    np.testing.assert_allclose(np.mean(sizes), 1, rtol=0.0, atol=0.07)

# Check that counts have the mean sizes of the individuals and the mean `m^n`.
counts = GaltonWatsonSystem(
    n_individuals=1,
    m=2.5,
    individuals=False,
    random_state=np.random.default_rng(0),
).prepare()
individuals = GaltonWatsonSystem(n_individuals=1, m=2.5, random_state=np.random.default_rng(1)).prepare()
by_count = [counts.simulate(5).get_values('population.count')[-1] for seed in range(200)]
by_agent = [individuals.simulate(5).get_values('population.count')[-1] for seed in range(200)]
np.testing.assert_allclose(np.mean(by_count), np.mean(by_agent), rtol=0.2, atol=0.0)
sizes = [counts.simulate(12).get_values('population.count')[-1] for seed in range(400)]
np.testing.assert_allclose(np.mean(sizes), 2.5**12, rtol=0.15, atol=0.0)

# Check that an unknown law and probabilities not summing to 1 raise an error.
with expect_error(ValidationError, 'Unknown offspring law'):
    GaltonWatsonSystem(offspring='binomial').prepare()
with expect_error(ValidationError, 'sum to 1'):
    GaltonWatsonSystem(offspring=[0.5, 0.2], individuals=False).prepare()
