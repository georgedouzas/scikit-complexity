"""
# Cocoa boom and bust

Cocoa plantations expand while they pay, and farmers thin the shading trees to raise the yield. The thinning lets the
insects multiply, the yield collapses, and the planted area busts within two decades. A subsidy that keeps the shade
and controls the insects avoids the bust.
"""

# %%
# The run starts from ten thousand hectares of cocoa in a forest of half a million and lasts fifty years without a
# subsidy. The blueprint shows the planted area and the insect attack index.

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
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity

PROFITABILITY_EFFECT = (
    (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    (0.02, 0.738, 1.16, 1.5, 1.76, 2.0, 2.14, 2.21, 2.24, 2.24, 2.27),
)
YIELD_EFFECT = (
    (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
    (0.645, 0.555, 0.47, 0.41, 0.37, 0.32, 0.29, 0.26, 0.23, 0.215, 0.21),
)
PROFIT_EFFECT = (
    (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 100.0),
    (1.11, 1.09, 1.08, 1.07, 1.06, 1.05, 1.04, 1.03, 1.02),
)
ECOLOGICAL_EFFECT = (
    (0.0, 8.33, 16.7, 25.0, 33.3, 41.7, 50.0, 58.3, 66.7, 75.0, 83.3, 91.7, 100.0),
    (1.0, 0.87, 0.725, 0.535, 0.41, 0.335, 0.24, 0.2, 0.11, 0.075, 0.045, 0.02, 0.005),
)
INTENSIFICATION_EFFECT = (
    (0.0, 8.33, 16.7, 25.0, 33.3, 41.7, 50.0, 58.3, 66.7, 75.0, 100.0),
    (1.04, 1.18, 1.24, 1.29, 1.34, 1.37, 1.41, 1.45, 1.46, 1.48, 1.48),
)
FULL_INDEX = 100.0
LAND_USE = {
    'yield_normal': 5.0,
    'thinning_cost': 20.0,
    'adjustment_time': 3.0,
    'abandon_time': 4.0,
    'conversion_time': 3.0,
    'palm_margin': 0.4,
}
FARMING = {'thinning_time': 8.0, 'insect_control': 0.3}
PLANTATION_STATES = ('forest', 'area', 'abandoned', 'shade_removal', 'insects')


class PlantationElement(Element):
    """Cocoa land in forest, planted, and abandoned stocks.

    The shade is thinned and lets the insects in. Farmers plant forest towards a desired area that grows with the
    profitability of cocoa, abandon plantations whose yield and profit fall, and leave abandoned land to the forest or
    convert it to oil palm when cocoa pays less than palm. Removing shade raises the yield and lets the insects grow
    logistically, and the subsidy keeps the shade and controls the insects. The land flows are transfers within the
    plantation of the system, which hold the price, the costs, the yield, and the times of the land use that the
    observables read, and the farming holds the growth and the control of the insects, the thinning time, and the
    subsidy.

    Args:
        label:
            The label of the plantation.

        forest:
            The initial forest land.

        area:
            The initial cocoa area.

        abandoned:
            The initial abandoned land.

        shade_removal:
            The initial index of shade removal, from 0 to 100.

        insects:
            The initial index of insect attack, from 0 to 100.
    """

    def __init__(
        self,
        label: str,
        *,
        forest: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 490.0,
        area: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 10.0,
        abandoned: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 0.0,
        shade_removal: Annotated[object, RealSet.closed_open(0, oo)] = 5.0,
        insects: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.forest = forest
        self.area = area
        self.abandoned = abandoned
        self.shade_removal = shade_removal
        self.insects = insects


def _get_cocoa_yield(s: SimpleNamespace) -> Expression:
    """Return the yield of cocoa per area.

    The insects and the removal of shade change it.
    """
    return s.yield_normal * series(s.insects, *ECOLOGICAL_EFFECT) * series(s.shade_removal, *INTENSIFICATION_EFFECT)


def _get_profit_per_area(s: SimpleNamespace) -> Expression:
    """Return the profit per area of cocoa land."""
    return s.price * _get_cocoa_yield(s) - s.cost - s.thinning_cost * s.shade_removal / FULL_INDEX


def _get_profitability(s: SimpleNamespace) -> Expression:
    """Return the profitability of cocoa land, the positive profit over the revenue."""
    return clip(_get_profit_per_area(s), 0) / (s.price * _get_cocoa_yield(s))


def _observe(function: Callable[[SimpleNamespace], Expression], s: SimpleNamespace) -> Expression:
    """Return a function of the land of the plantation and of the constants of its land use."""
    return function(SimpleNamespace(**vars(s.land_use), **vars(s.cocoa)))


OBSERVABLES = (
    Observable('cocoa.cocoa_yield', partial(_observe, _get_cocoa_yield)),
    Observable('cocoa.profit_per_area', partial(_observe, _get_profit_per_area)),
    Observable('cocoa.profitability', partial(_observe, _get_profitability)),
)


class CocoaSystem(BaseSystem):
    """A cocoa production system, plantations that boom and bust.

    They boom with their profit and bust with the insects they invite. The planted area moves towards a desired area,
    the current area times a table function of the profit margin, so a profitable crop expands it. Farmers thin the
    shading trees, which raises the yield through an intensification table but lets the insects multiply. Insect attack
    lowers the yield through an ecological table, and the area is abandoned at a rate that falls with the yield and the
    profit through two more tables. Abandoned land is converted to oil palm. A subsidy for shade conservation and pest
    control slows the thinning and controls the insects. Land is conserved, so the area booms while the yield is high
    and busts once the insects take over, unless a subsidy keeps the shade. The structure and the five table functions
    follow the boom and bust of cocoa in Malaysia of Bala, Arshad and Noh (2017, Chapter 8), and the rates, the price,
    and the costs are illustrative, with the area in thousands of hectares, the yield in hundreds of kilograms per
    hectare, the money in ringgit per hundred kilograms and per hectare, the shade removal and the insect attack as
    indices from 0 to 100, and time in years.

    The system has the land stocks `cocoa.area` and `cocoa.abandoned`, the indices `cocoa.shade_removal` and
    `cocoa.insects`, and the flows `cocoa.planting`, `cocoa.abandonment`, and `cocoa.conversion` per year, over years.
    The observables of the system are `cocoa.cocoa_yield`, `cocoa.profit_per_area`, and `cocoa.profitability`.

    Args:
        area:
            The initial planted area.

        price:
            The farm price of cocoa.

        cost:
            The operating cost per hectare.

        insect_growth:
            The largest relative growth rate of the insect attack, reached with all shade removed.

        subsidy:
            The coverage of the subsidy and extension programme, from 0 to 1.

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

    _topics = ('agriculture', 'boom and bust', 'stocks and flows', 'system dynamics', 'ode')

    @staticmethod
    def _get_cocoa_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the thinning of shade and the growth and control of the insects."""
        land = s.get_value('cocoa')
        unprotected = 1 - s.get_value('subsidy')
        return [
            DynamicLaw(
                target=land.shade_removal,
                rate=unprotected * (FULL_INDEX - land.shade_removal) / s.get_value('thinning_time'),
            ),
            DynamicLaw(
                target=land.insects,
                rate=s.get_value('insect_growth')
                * unprotected
                * land.shade_removal
                / FULL_INDEX
                * land.insects
                * (1 - land.insects / FULL_INDEX)
                - s.get_value('insect_control') * s.get_value('subsidy') * land.insects,
            ),
        ]

    @staticmethod
    def _get_planting(s: SimpleNamespace) -> Expression:
        """Return the planting of forest towards the desired area.

        The desired area grows with the profitability.
        """
        land = CocoaSystem._get_land(s)
        desired = land.area * series(_get_profitability(land), *PROFITABILITY_EFFECT)
        return clip(desired - land.area, 0) / land.adjustment_time * land.forest / (land.forest + land.area)

    @staticmethod
    def _get_abandonment(s: SimpleNamespace) -> Expression:
        """Return the abandonment of plantations whose yield and profit fall."""
        land = CocoaSystem._get_land(s)
        effects = series(_get_cocoa_yield(land), *YIELD_EFFECT) * series(_get_profit_per_area(land), *PROFIT_EFFECT)
        return land.area * effects / land.abandon_time

    @staticmethod
    def _get_conversion(land: SimpleNamespace) -> Expression:
        """Return the share of the abandoned land converted to oil palm.

        It grows as cocoa pays less than palm.
        """
        return clip(land.palm_margin - _get_profitability(land), 0) / land.palm_margin

    def __init__(
        self,
        *,
        area: float = 10.0,
        price: float = 40.0,
        cost: float = 100.0,
        insect_growth: float = 0.6,
        subsidy: float = 0.0,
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
        self.area = area
        self.price = price
        self.cost = cost
        self.insect_growth = insect_growth
        self.subsidy = subsidy

    def _check(self) -> None:
        """Raise an error for a negative price or cost.

        Raises:
            ValidationError:
                The price or the cost is negative, named in the message.
        """
        super()._check()
        for name, value in (('price', self.price), ('cost', self.cost)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_land(s: SimpleNamespace) -> SimpleNamespace:
        """Return the land of the plantation the land use binds, with the constants of the land use."""
        constants = {name: s.get_value(name) for name in ('price', 'cost', *LAND_USE)}
        return SimpleNamespace(**constants, **{name: s.get_value(f'cocoa.{name}') for name in PLANTATION_STATES})

    @staticmethod
    def _get_land_use(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the planting, abandonment, fallow, and conversion of cocoa land, reported under the plantation."""
        land = CocoaSystem._get_land(s)
        conversion = CocoaSystem._get_conversion(land)
        return [
            DynamicLaw(target={land.forest: -1, land.area: +1}, rate=CocoaSystem._get_planting(s), label='planting'),
            DynamicLaw(
                target={land.area: -1, land.abandoned: +1},
                rate=CocoaSystem._get_abandonment(s),
                label='abandonment',
            ),
            DynamicLaw(
                target={land.abandoned: -1, land.forest: +1},
                rate=(1 - conversion) * land.abandoned / land.conversion_time,
                label='fallow',
            ),
            DynamicLaw(
                target={land.abandoned: -1},
                rate=conversion * land.abandoned / land.conversion_time,
                label='conversion',
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        plantation = PlantationElement('cocoa', area=self.area)
        return System(
            self.label,
            components=[
                plantation,
                Interaction(
                    'farming',
                    constants={'insect_growth': self.insect_growth, 'subsidy': self.subsidy, **FARMING},
                    laws=self._get_cocoa_laws,
                ),
                Interaction(
                    'land_use',
                    constants={'price': self.price, 'cost': self.cost, **LAND_USE},
                    laws=self._get_land_use,
                ),
            ],
        )


SYSTEM = 'cocoa'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/cocoa/area', name='planted area', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/cocoa/insects', name='insect attack', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CocoaSystem().prepare().simulate(horizon=np.arange(201) * 0.25, observers=[observer])

# %%
# Subsidy coverage decides the bust
# ---------------------------------
# Without a subsidy the area peaks after about twelve years and falls to almost nothing as the yield collapses. A
# subsidy slows the thinning and pays for insect control, so the area should keep growing for longer, and with full
# coverage it should level off near the limit of the forest instead of busting.

fig, (area, crop) = plt.subplots(1, 2, figsize=(10, 4))
runs = {0.0: trajectory}
runs.update(
    {subsidy: CocoaSystem(subsidy=subsidy).prepare().simulate(horizon=np.arange(201) * 0.25) for subsidy in (0.6, 1.0)},
)
for subsidy, scenario in runs.items():
    times = np.asarray(scenario.times)
    area.plot(times, scenario.get_values('cocoa.area'), label=f'subsidy {subsidy:.0%}')
    crop.plot(times, scenario.get_values('cocoa.cocoa_yield'), label=f'subsidy {subsidy:.0%}')
area.set_xlabel('years')
area.set_ylabel('planted area (thousand ha)')
area.set_title('Planted area')
area.legend()
crop.set_xlabel('years')
crop.set_ylabel('yield (100 kg per ha)')
crop.set_title('Cocoa yield')
crop.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, the area booms and busts under the insects unless a full subsidy keeps the
# shade, and the farming and the land use hold their constants.

check_system(CocoaSystem())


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


bust = _run_monitored(CocoaSystem().prepare().system_, 0.25, 50)
area = bust.get_values('cocoa.area')
assert area.max() > 10 * area[0]
assert 5 < _peak(bust, 'cocoa.area') < 25
assert area[-1] < 0.05 * area.max()
assert bust.get_values('cocoa.insects')[-1] > 90
sustained = _run_monitored(CocoaSystem(subsidy=1.0).prepare().system_, 0.25, 50).get_values('cocoa.area')
assert sustained[-1] > 0.9 * sustained.max()

params = CocoaSystem(insect_growth=0.5, subsidy=0.5).prepare().system_.get_params()
assert (params['farming__insect_growth'], params['farming__subsidy']) == (0.5, 0.5)
assert 'cocoa__subsidy' not in params

built = CocoaSystem().prepare().system_
assert built.get_params()['land_use__yield_normal'] == 5.0
crop = _run_monitored(built, 0.25, 0.25, CocoaSystem()).get_values('cocoa.cocoa_yield')[0]
built.set_params(land_use__yield_normal=10.0).prepare()
doubled = _run_monitored(built, 0.25, 0.25, CocoaSystem()).get_values('cocoa.cocoa_yield')[0]
assert math.isclose(doubled, 2 * crop, rel_tol=1e-6)

with expect_error(ValidationError, 'price'):
    CocoaSystem(price=-1.0).prepare()
