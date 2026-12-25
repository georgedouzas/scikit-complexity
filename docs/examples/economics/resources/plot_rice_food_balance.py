"""
# Rice food balance

Land suitable for rice is converted into rice fields until it runs out, while the fields lose a small fraction every
year to housing, roads, and industry. The population keeps growing, so the food security level, the rice available
over the rice required, rises while new land is cultivated and then falls.
"""

# %%
# The region starts with 68000 hectares of rice out of 120000 suitable, a planning time of 15 years, and 2.8 million
# people, for 100 years. The blueprint shows the area cultivated above the population.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Quantity


class RiceBalanceElement(Element):
    """Rice land and population of a region.

    The area cultivated grows towards the land available over a planning time and loses a fraction to housing, roads,
    and industry, and the population grows by births and falls by deaths, through labelled flows of the system, which
    hold the rates. The flows of the land hold the yield of rice and those of the people the rice each person needs,
    which the observables read.

    Args:
        label:
            The label of the region.

        area_cultivated:
            The area under rice, in hectares.

        population:
            The population.
    """

    def __init__(
        self,
        label: str,
        *,
        area_cultivated: Annotated[float, RealSet.closed_open(0, oo), Quantity('land')] = 68000.0,
        population: Annotated[float, RealSet.closed_open(0, oo), Quantity('people')] = 2800000.0,
    ) -> None:
        super().__init__(label)
        self.area_cultivated = area_cultivated
        self.population = population


def _get_food_available(s: SimpleNamespace) -> Expression:
    """Return the rice available, the area cultivated times the yield of the flows of the land."""
    return s.region.area_cultivated * s.land.crop_yield


def _get_food_required(s: SimpleNamespace) -> Expression:
    """Return the rice required, the population times the rice per capita of the flows of the people."""
    return s.region.population * s.people.food_per_capita


def _get_food_security(s: SimpleNamespace) -> Expression:
    """Return the food security level, the rice available over the rice required."""
    return _get_food_available(s) / _get_food_required(s)


OBSERVABLES = tuple(
    [
        Observable(f'region.{name}', expression)
        for name, expression in (
            ('food_available', _get_food_available),
            ('food_required', _get_food_required),
            ('food_security', _get_food_security),
        )
    ],
)


class RiceFoodBalanceSystem(BaseSystem):
    """Bala's food security model.

    Rice land grows towards the land available against a growing population. The area cultivated grows at
    `MAX((total_land_available - area_cultivated) / planning_time, 0)` and loses `land_fraction_lost` of itself every
    year to housing, roads, and industry. The population grows by `birth_fraction` per person and falls by one over the
    life expectancy. The food security level is the rice available, the area times the yield, over the rice required,
    the population times the rice per capita, and below 1 the region is short of rice. The structure, the equations, and
    the defaults are those of the STELLA model of Bala et al. (2017, Section 4.11.3), in hectares, people, tonnes, and
    years. The area rises for about fifty years towards the land available, and the food security rises for about
    twenty-five years and then falls as the population grows.

    The system has the stocks `region.area_cultivated` and `region.population`, and the flows
    `region.area_increase_rate`, `region.land_lost`, `region.birth_rate`, and `region.death_rate` per year. The
    observables of the system are `region.food_available`, `region.food_required`, and `region.food_security`.

    Args:
        area_cultivated:
            The initial area under rice, in hectares.

        population:
            The initial population.

        total_land_available:
            The land suitable for rice, in hectares.

        planning_time:
            The years over which the land suitable for rice is to be covered.

        land_fraction_lost:
            The fraction of the area cultivated lost every year.

        crop_yield:
            The yield of rice, in tonnes per hectare.

        birth_fraction:
            The births per person and year.

        life_expectancy:
            The life expectancy, in years.

        food_per_capita:
            The rice each person needs, in tonnes per year.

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

    _topics = ('food security', 'agriculture', 'land use', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        area_cultivated: float = 68000.0,
        population: float = 2800000.0,
        total_land_available: float = 120000.0,
        planning_time: float = 15.0,
        land_fraction_lost: float = 0.00085,
        crop_yield: float = 3.2,
        birth_fraction: float = 0.025,
        life_expectancy: float = 65.0,
        food_per_capita: float = 0.18,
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
        self.area_cultivated = area_cultivated
        self.population = population
        self.total_land_available = total_land_available
        self.planning_time = planning_time
        self.land_fraction_lost = land_fraction_lost
        self.crop_yield = crop_yield
        self.birth_fraction = birth_fraction
        self.life_expectancy = life_expectancy
        self.food_per_capita = food_per_capita

    def _check(self) -> None:
        """Raise an error for a negative yield or a rice per capita that is not positive.

        Raises:
            ValidationError:
                The yield is negative or the rice per capita is not positive, named in the message.
        """
        super()._check()
        if self.crop_yield < 0:
            error_msg = f'The crop_yield of the system {self.label!r} must not be negative, not {self.crop_yield!r}.'
            raise ValidationError(error_msg)
        if self.food_per_capita <= 0:
            error_msg = (
                f'The food_per_capita of the system {self.label!r} must be positive, not {self.food_per_capita!r}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_area_increase(s: SimpleNamespace) -> Expression:
        """Return the area increase rate.

        It is `MAX((total_land_available - area_cultivated) / planning_time, 0)`.
        """
        gap = (s.total_land_available - s.target.area_cultivated) / s.planning_time
        return where(gap > 0, gap, 0)

    @staticmethod
    def _get_land_flows(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the increase of the area cultivated and the land lost to housing, roads, and industry."""
        area = s.target.area_cultivated
        return [
            DynamicLaw(target={area: +1}, rate=RiceFoodBalanceSystem._get_area_increase(s), label='area_increase_rate'),
            DynamicLaw(target={area: -1}, rate=area * s.land_fraction_lost, label='land_lost'),
        ]

    @staticmethod
    def _get_people_flows(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the births and the deaths of the population."""
        population = s.target.population
        return [
            DynamicLaw(target={population: +1}, rate=population * s.birth_fraction, label='birth_rate'),
            DynamicLaw(target={population: -1}, rate=population / s.life_expectancy, label='death_rate'),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        region = RiceBalanceElement('region', area_cultivated=self.area_cultivated, population=self.population)
        land = Interaction(
            'land',
            roles={'target': 'region'},
            params={
                'total_land_available': self.total_land_available,
                'planning_time': self.planning_time,
                'land_fraction_lost': self.land_fraction_lost,
                'crop_yield': self.crop_yield,
            },
            laws=self._get_land_flows,
        )
        people = Interaction(
            'people',
            roles={'target': 'region'},
            params={
                'birth_fraction': self.birth_fraction,
                'life_expectancy': self.life_expectancy,
                'food_per_capita': self.food_per_capita,
            },
            laws=self._get_people_flows,
        )

        return System(self.label, elements=[region], interactions=[land, people])


SYSTEM = 'rice_food_balance'

blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/region/area_cultivated', name='area cultivated'),
        rrb.TimeSeriesView(origin='/region/population', name='population'),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = RiceFoodBalanceSystem().prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# Food security against time
# --------------------------
# The area cultivated approaches the balance `L / (1 + T f)` between the conversion of the remaining land and the
# land lost, and the population grows exponentially at the birth fraction minus one over the life expectancy. The food
# security should rise for about twenty years, while the area grows faster than the population, and then fall below
# its starting level, as in Fig. 4.21 of Bala et al.

times = np.asarray(trajectory.times)
fig, (land, security) = plt.subplots(1, 2, figsize=(10, 4))
land.plot(times, trajectory.get_values('region.area_increase_rate'), label='area increase rate')
land.plot(times, trajectory.get_values('region.land_lost'), '--', label='land lost')
land.set_xlabel('years')
land.set_ylabel('hectares per year')
land.set_title('The flows of rice land')
land.legend()
security.plot(times, trajectory.get_values('region.food_security'))
security.axhline(1.0, color='black', linestyle=':', lw=0.8)
security.set_xlabel('years')
security.set_ylabel('food available / food required')
security.set_title('The food security level')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, the area approaches its balance as food security peaks and falls, and the
# land and population rates are parameters of the flows that the observables read.

check_system(RiceFoodBalanceSystem())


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


def _simulate(system, *, until, dt=None, observables=(), random_state=None):
    """Return the trajectory of a system, prepared and simulated."""
    configured = _configured(system, observables=observables, random_state=random_state)
    return configured.prepare().simulate(_horizon(until, dt))


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _simulate(system, until=until, dt=dt, observables=observables, random_state=0)


trajectory = _run(
    RiceFoodBalanceSystem().prepare().system_,
    100.0,
    0.25,
    observables=RiceFoodBalanceSystem().prepare().observables_,
)
area, security, times = (
    trajectory.get_values('region.area_cultivated'),
    trajectory.get_values('region.food_security'),
    np.asarray(trajectory.times),
)
assert math.isclose(area[-1], 120000.0 / (1 + 15.0 * 0.00085), rel_tol=0.01)
assert math.isclose(security[0], 68000.0 * 3.2 / (2800000.0 * 0.18), rel_tol=1e-6)
assert 10 < times[np.argmax(security)] < 35
assert security[-1] < security[0]
assert math.isclose(
    trajectory.get_values('region.population')[-1],
    2800000.0 * np.exp((0.025 - 1 / 65.0) * 100.0),
    rel_tol=0.01,
)

built = RiceFoodBalanceSystem(birth_fraction=0.03).prepare().system_
params = built.get_params()
assert (params['people__birth_fraction'], params['land__planning_time']) == (0.03, 15.0)
assert 'region__birth_fraction' not in params
childless = built.set_params(people__birth_fraction=0.0).prepare().simulate(horizon=_horizon(10, 10))
assert np.isclose(childless.get_values('region.population')[-1], 2.8e6 * np.exp(-10.0 / 65.0), rtol=1e-3)

built = RiceFoodBalanceSystem().prepare().system_
observables = RiceFoodBalanceSystem().prepare().observables_
available = _simulate(built, until=0.0, observables=observables).get_values('region.food_available')[0]
built.set_params(land__crop_yield=6.4).prepare()
doubled = _simulate(built, until=0.0, observables=observables).get_values('region.food_available')[0]
assert math.isclose(doubled, 2 * available, rel_tol=1e-6)
with expect_error(ValidationError, 'food_per_capita'):
    RiceFoodBalanceSystem(food_per_capita=0.0).prepare()
