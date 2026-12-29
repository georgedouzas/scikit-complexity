"""
# Food security

A country aims to grow all the rice it eats, self-sufficiency, while its population grows by two percent a year and its
rice land is developed and then lost to housing and industry. Input subsidies alone cannot hold self-sufficiency, which
falls to about a fifth in fifty years. Research, extension, bio-fertiliser, and a second crop each year raise the
productivity enough to keep the country near self-sufficiency for decades.
"""

# %%
# The run starts from the rice area, population, and potential yield of Malaysia in 2011, with two thirds of the
# fertiliser subsidised, and lasts fifty years. The blueprint shows the rice area and the population.

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.dynamics import RelaxationInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.experiments import sweep
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity

INPUT_EFFECT = ((0.0, 0.25, 0.5, 0.75, 1.0, 1.5), (0.3, 0.45, 0.58, 0.68, 0.75, 0.8))
LEARNING_EFFECT = ((0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.4, 0.7, 0.9, 1.0))
TONNES_PER_KG = 1e-3
SECTOR = {
    'consumption': 80.0,
    'milling_rate': 0.65,
    'farmer_inputs': 0.3,
    'potential_limit': 10.0,
    'research_time': 20.0,
    'regeneration_time': 10.0,
    'degradation': 0.002,
    'learning_time': 5.0,
}
SECTOR_STATES = ('potential', 'soil_quality', 'practice', 'training', 'bio_fraction', 'cropping_intensity')
LAND_USE = {'conversion_time': 8.0, 'discard_rate': 0.0085}
GROWTH_RATE = 0.021
EXTENSION_TIME = 5.0
TRANSITION_TIME = 10.0
IMPLEMENTATION_TIME = 10.0


def _get_input_ratio(s: SimpleNamespace) -> Expression:
    """Return the input ratio.

    It is the fraction of the recommended inputs that the farmers apply.
    """
    return s.bio_fraction + (1 - s.bio_fraction) * (s.subsidy + (1 - s.subsidy) * s.farmer_inputs)


class RiceSectorElement(Element):
    """Rice sector of a country.

    It holds its land, population, and the factors of the productivity of its rice land. The suitable land is developed
    into rice area and the rice area is discarded, and the population grows exponentially, through transfers within the
    sector of the system, which hold their times and rates. Research raises the potential yield towards a limit,
    chemical fertiliser degrades the soil and fallow regenerates it, and training improves the farming practice through
    a learning table. The training, the share of bio-fertiliser, and the cropping intensity relax towards their targets
    through relaxation interactions of the system, which hold the targets and the times. The interaction `sector` holds
    the funding of research, the subsidy, and the other constants of the productivity, the production, and the
    requirement, which the observables read.

    Args:
        label:
            The label of the sector.

        available_land:
            The initial land suitable for rice and not yet developed.

        rice_area:
            The initial rice area.

        population:
            The initial population.

        potential:
            The initial potential yield.

        soil_quality:
            The initial soil quality, from 0 to 1.

        practice:
            The initial quality of the farming practice, from 0 to 1.

        training:
            The initial coverage of the farmers by training and extension, from 0 to 1.

        bio_fraction:
            The initial share of bio-fertiliser in the inputs.

        cropping_intensity:
            The initial number of crops per year on the rice area.
    """

    def __init__(
        self,
        label: str,
        *,
        available_land: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 0.088,
        rice_area: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 0.680647,
        population: Annotated[object, RealSet.closed_open(0, oo), Quantity('people')] = 18.1024,
        potential: Annotated[object, RealSet.closed_open(0, oo)] = 6.0,
        soil_quality: Annotated[object, RealSet.closed_open(0, oo)] = 0.99,
        practice: Annotated[object, RealSet.closed_open(0, oo)] = 0.61,
        training: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        bio_fraction: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        cropping_intensity: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.available_land = available_land
        self.rice_area = rice_area
        self.population = population
        self.potential = potential
        self.soil_quality = soil_quality
        self.practice = practice
        self.training = training
        self.bio_fraction = bio_fraction
        self.cropping_intensity = cropping_intensity


class PartialAdjustmentInteraction(RelaxationInteraction):
    """Partial adjustment of a quantity towards a target over an adjustment time.

    Economics names it partial adjustment, as of a policy or an investment that closes a gap to its target at a rate.
    The rate is `(goal(ns) - x) / time(ns)` of a state `x` of a target, with optional noise. With a constant goal and
    time and an additive noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx = (goal - x) /
    time dt + sigma dW`, whose stationary variance is `sigma**2 time / 2`. A goal, a time, or a noise function takes the
    namespace of the interaction, whose `target` holds the values of the target, and a number stands for a constant. A
    goal that is a number applies to every component of a vector state.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state relaxes.

        state:
            The name of the state of the target that relaxes.

        goal:
            A function of the namespace that returns the goal, or a number.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.

        noise:
            A function of the namespace that returns the amplitude of the noise, a number, or `None` for no noise.

    Raises:
        ValidationError:
            The state is not a name, or a function is neither callable nor a number.
    """


def _get_productivity(s: SimpleNamespace) -> Expression:
    """Return the productivity of the rice land."""
    return s.potential * series(_get_input_ratio(s), *INPUT_EFFECT) * s.soil_quality * s.practice


def _get_production(s: SimpleNamespace) -> Expression:
    """Return the production of milled rice."""
    return s.milling_rate * _get_productivity(s) * s.rice_area * s.cropping_intensity


def _get_requirement(s: SimpleNamespace) -> Expression:
    """Return the rice the population requires."""
    return s.consumption * TONNES_PER_KG * s.population


def _get_self_sufficiency(s: SimpleNamespace) -> Expression:
    """Return the self-sufficiency, the production over the requirement."""
    return _get_production(s) / _get_requirement(s)


def _get_sector(s: SimpleNamespace) -> SimpleNamespace:
    """Return the factors of the sector `rice` of the namespace of the system, with the constants of `sector`."""
    return SimpleNamespace(**vars(s.sector), **vars(s.rice))


def _observe(function: Callable[[SimpleNamespace], Expression], s: SimpleNamespace) -> Expression:
    """Return a function of the factors of the sector and of the constants of the interaction `sector`."""
    return function(_get_sector(s))


OBSERVABLES = tuple(
    [
        Observable(f'rice.{name}', partial(_observe, expression))
        for name, expression in (
            ('input_ratio', _get_input_ratio),
            ('productivity', _get_productivity),
            ('production', _get_production),
            ('requirement', _get_requirement),
            ('self_sufficiency', _get_self_sufficiency),
        )
    ],
)


class FoodSecuritySystem(BaseSystem):
    """A food security system, the rice self-sufficiency of a country.

    The country acts by subsidy, research, and extension. The land suitable for rice is developed into rice area over
    eight years, and the rice area is discarded for housing, roads, and industry at a small fraction per year. The
    production is the milled share of the productivity times the area times the cropping intensity. The productivity is
    the potential yield, which research raises towards a limit, times a table of the input ratio, the soil quality,
    which chemical fertiliser degrades and fallow regenerates, and the farming practice, which training and extension
    improve through a learning table. The input ratio is the share of the recommended fertiliser that the farmers apply,
    which the subsidy raises, and a target share of bio-fertiliser replaces the chemical one without degrading the soil.
    The requirement is the per capita consumption of a population growing exponentially, and the self-sufficiency level
    is the production over the requirement. Land is conserved, so the rice area peaks once the suitable land is
    developed and then declines, and without research and extension the self-sufficiency falls as the population grows.
    The structure and the initial values follow the food security system of Malaysia of Bala, Arshad and Noh (2017,
    Chapter 10), and the table functions and the rates are illustrative, with the land in millions of hectares, the
    population in millions, the productivity in tonnes of paddy per hectare, the rice in millions of tonnes, and time in
    years.

    The system has the land stocks `rice.available_land` and `rice.rice_area`, the population `rice.population`, the
    factors `rice.potential`, `rice.soil_quality`, `rice.practice`, `rice.training`, `rice.bio_fraction`, and
    `rice.cropping_intensity`, and the flows `rice.development`, `rice.discard`, and `rice.population_growth` per year,
    over years. The observables of the system are `rice.input_ratio`, `rice.productivity`, `rice.production`,
    `rice.requirement`, and `rice.self_sufficiency`.

    Args:
        subsidy:
            The share of the recommended fertiliser that the subsidy pays for.

        bio_target:
            The target share of bio-fertiliser in the inputs.

        research:
            The funding of research for high-yielding varieties, relative to its normal level.

        training_target:
            The target coverage of the farmers by training and extension, from 0 to 1.

        intensity_target:
            The target cropping intensity, the crops per year on the rice area.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Bala et al. 2017
    """

    _topics = ('food security', 'agriculture', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        subsidy: float = 0.67,
        bio_target: float = 0.0,
        research: float = 0.0,
        training_target: float = 0.0,
        intensity_target: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.subsidy = subsidy
        self.bio_target = bio_target
        self.research = research
        self.training_target = training_target
        self.intensity_target = intensity_target

    @staticmethod
    def _get_rice_laws(namespace: SimpleNamespace) -> list[DynamicLaw]:
        """Return the yield potential, the soil, and the practice of the sector, with the constants it holds."""
        constants = {name: namespace.get_value(name) for name in ('research', 'subsidy', *SECTOR)}
        s = SimpleNamespace(**constants, **{name: namespace.get_value(f'rice.{name}') for name in SECTOR_STATES})
        chemical = 1 - s.bio_fraction
        return [
            DynamicLaw(target=s.potential, rate=s.research * (s.potential_limit - s.potential) / s.research_time),
            DynamicLaw(
                target=s.soil_quality,
                rate=(1 - s.soil_quality) / s.regeneration_time
                - s.degradation * chemical * _get_input_ratio(s) * s.cropping_intensity * s.soil_quality,
            ),
            DynamicLaw(
                target=s.practice,
                rate=series(s.training, *LEARNING_EFFECT) * (1 - s.practice) / s.learning_time,
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        sector = RiceSectorElement('rice')
        transfers = [
            Interaction(
                'sector',
                constants={'research': self.research, 'subsidy': self.subsidy, **SECTOR},
                laws=self._get_rice_laws,
            ),
            Interaction(
                'land_use',
                constants={**LAND_USE},
                laws=lambda s: [
                    DynamicLaw(
                        target={s.get_value('rice.available_land'): -1, s.get_value('rice.rice_area'): +1},
                        rate=s.get_value('rice.available_land') / s.get_value('conversion_time'),
                        label='development',
                    ),
                    DynamicLaw(
                        target={s.get_value('rice.rice_area'): -1},
                        rate=s.get_value('discard_rate') * s.get_value('rice.rice_area'),
                        label='discard',
                    ),
                ],
            ),
            Interaction(
                'births',
                constants={'growth_rate': GROWTH_RATE},
                laws=lambda s: [
                    DynamicLaw(
                        target={s.get_value('rice.population'): +1},
                        rate=s.get_value('growth_rate') * s.get_value('rice.population'),
                        label='population_growth',
                    ),
                ],
            ),
        ]
        relaxations = [
            PartialAdjustmentInteraction(
                'training',
                target='rice',
                state='training',
                goal=self.training_target,
                time=EXTENSION_TIME,
            ),
            PartialAdjustmentInteraction(
                'bio_fraction',
                target='rice',
                state='bio_fraction',
                goal=self.bio_target,
                time=TRANSITION_TIME,
            ),
            PartialAdjustmentInteraction(
                'cropping_intensity',
                target='rice',
                state='cropping_intensity',
                goal=self.intensity_target,
                time=IMPLEMENTATION_TIME,
            ),
        ]

        return System(self.label, components=[sector, *transfers, *relaxations])


SYSTEM = 'food_security'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/rice/rice_area', name='rice area (Mha)', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/rice/population', name='population (millions)', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = FoodSecuritySystem().prepare().simulate(horizon=np.arange(201) * 0.25, observers=[observer])

# %%
# Policies against a growing requirement
# --------------------------------------
# The requirement grows as `exp(0.021 t)`, almost threefold in fifty years, while the rice area shrinks by 0.85
# percent a year after the suitable land is developed. With unchanged productivity the self-sufficiency should fall
# roughly as `exp(-0.03 t)`. Withdrawing the subsidy lowers it at once, and the combined policy should raise it above
# one before the growth of the population catches up.

fig, ax = plt.subplots(figsize=(7, 4))
policies = {
    'subsidy 67%': {},
    'no subsidy': {'subsidy': 0.0},
    'half bio-fertiliser': {'subsidy': 0.335, 'bio_target': 0.5},
    'bio-fertiliser, research, extension, two crops': {
        'subsidy': 0.335,
        'bio_target': 0.5,
        'research': 1.0,
        'training_target': 1.0,
        'intensity_target': 2.0,
    },
}
for name, changes in policies.items():
    scenario = (
        trajectory if not changes else FoodSecuritySystem(**changes).prepare().simulate(horizon=np.arange(201) * 0.25)
    )
    ax.plot(np.asarray(scenario.times), scenario.get_values('rice.self_sufficiency'), label=name)
times = np.asarray(trajectory.times)
start = trajectory.get_values('rice.self_sufficiency')[0]
ax.plot(times, start * np.exp(-0.03 * times), 'k:', label='exp(-0.03 t)')
ax.axhline(1.0, color='grey', lw=0.8)
ax.set_xlabel('years')
ax.set_ylabel('production / requirement')
ax.set_title('Rice self-sufficiency under four policies')
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, self-sufficiency falls and recovers with policy, the partial adjustment is the
# general relaxation of `shared.general.dynamics` and follows a moving target, and the policy and the consumption are
# constants of the interactions.

check_system(FoodSecuritySystem())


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


def _run_monitored(system, dt, until, observed=None):
    """Return the trajectory of a system under a conservation monitor, with the observables of `observed`."""
    observables = [] if observed is None else list(observed.observables)
    configured = _configured(system, observables=observables)
    return configured.prepare().simulate(_horizon(until, dt), observers=[ConservationObserver()])


def _peak(trajectory, name):
    """Return the time at which a recorded series peaks."""
    return float(np.asarray(trajectory.times)[np.argmax(trajectory.get_values(name))])


baseline = _run_monitored(FoodSecuritySystem().prepare().system_, 0.25, 50, FoodSecuritySystem())
sufficiency = baseline.get_values('rice.self_sufficiency')
assert sufficiency[-1] < 0.4 * sufficiency[0]
assert 0 < _peak(baseline, 'rice.rice_area') < 10
withdrawn = _run_monitored(FoodSecuritySystem(subsidy=0.0).prepare().system_, 0.25, 50, FoodSecuritySystem())
assert withdrawn.get_values('rice.self_sufficiency')[-1] < sufficiency[-1]
policy = (
    FoodSecuritySystem(subsidy=0.335, bio_target=0.5, research=1.0, training_target=1.0, intensity_target=2.0)
    .prepare()
    .system_
)
assert _run_monitored(policy, 0.25, 50, FoodSecuritySystem()).get_values('rice.self_sufficiency')[-1] > sufficiency[-1]


class _NodeElement(Element):
    """Node element with the value `x`."""

    def __init__(self, label, *, x=0.0):
        super().__init__(label)
        self.x = x


adjustment = PartialAdjustmentInteraction('adjustment', target='policy', goal=lambda s: s.get_value('time'), time=2.0)
moving = System(
    components=[_NodeElement('policy', x=0.0), adjustment],
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
followed = moving.prepare().simulate(horizon=_horizon(3, 0.5))
expected = followed.times - 2.0 * (1 - np.exp(-followed.times / 2.0))
np.testing.assert_allclose(followed.get_values('policy.x'), expected, rtol=1e-7, atol=1e-9)

with expect_error(ValidationError, 'time'):
    PartialAdjustmentInteraction('adjustment', target='policy', time='slow').prepare()

assert issubclass(PartialAdjustmentInteraction, RelaxationInteraction)
stock = System(
    components=[
        Element('stock', states={'x': 0.0}),
        PartialAdjustmentInteraction('relax', target='stock', goal=2.0, time=1.0),
    ],
)
dotted = sweep(stock, [{'relax.goal': 2.0}, {'relax.goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
nested = sweep(stock, [{'relax__goal': 2.0}, {'relax__goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
np.testing.assert_allclose(dotted, nested)
assert np.allclose(dotted[1], 2 * dotted[0], rtol=1e-6, atol=1e-12)

params = FoodSecuritySystem(research=1.0, training_target=0.8).prepare().system_.get_params()
assert (params['sector__research'], params['training__goal'], params['cropping_intensity__goal']) == (1.0, 0.8, 1.0)
assert 'rice__research' not in params

built = FoodSecuritySystem().prepare().system_
assert built.get_params()['sector__consumption'] == 80.0
requirement = _run_monitored(built, 0.25, 0.25, FoodSecuritySystem()).get_values('rice.requirement')[0]
built.set_params(sector__consumption=160.0).prepare()
doubled = _run_monitored(built, 0.25, 0.25, FoodSecuritySystem()).get_values('rice.requirement')[0]
assert math.isclose(doubled, 2 * requirement, rel_tol=1e-6)
