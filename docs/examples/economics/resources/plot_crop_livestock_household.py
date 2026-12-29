"""
# Crop livestock household

A small farming family lives on its crop income and receives a grant to start rearing livestock. It buys animals
when it can afford them and its herd has room, sells a fifth of its herd every year, and the animals it buys can be
sold only after three years. Livestock raises the household's income, but only after the maturation delay.
"""

# %%
# The household starts with a wealth of 10000, four animals, and half a hectare of crops, for 12 years. The blueprint
# shows the wealth above the herd.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, floor

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable

RATES = (
    'crop_area',
    'yield_normal',
    'price',
    'unit_price',
    'purchase_price',
    'household_consumption',
    'max_livestock',
    'sale_fraction',
)


def _get_rates(s: SimpleNamespace) -> SimpleNamespace:
    """Return the constants of the equations that their laws read by path, as the namespace the helpers take."""
    return SimpleNamespace(**{name: s.get_value(name) for name in RATES})


def _get_crop_production(household: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the crop production, the area times the normal yield times the yield multiplier."""
    return rates.crop_area * rates.yield_normal * household.yield_multiplier


def _get_income_from_crop(household: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the income from the crop, the production times the price."""
    return _get_crop_production(household, rates) * rates.price


def _get_income_from_livestock(household: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the income from the livestock, the animals sold times their price."""
    return _get_sale(household, rates) * rates.unit_price


def _get_sale(household: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the animals the household sells in the year, `INT(livestock sale_fraction)`."""
    return floor(household.livestock * rates.sale_fraction)


def _get_purchase(household: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the animals bought in the year, the affordable ones when the herd has room for them."""
    affordable = floor(household.wealth / rates.purchase_price)
    room = rates.max_livestock + _get_sale(household, rates) - household.livestock
    return where(affordable <= room, affordable, 0)


def _observe_crop_production(s: SimpleNamespace) -> Expression:
    """Return the crop production of the household, with the constants of its equations."""
    return _get_crop_production(s.household, s.equations)


def _observe_income_from_crop(s: SimpleNamespace) -> Expression:
    """Return the income from the crop of the household, with the constants of its equations."""
    return _get_income_from_crop(s.household, s.equations)


def _observe_income_from_livestock(s: SimpleNamespace) -> Expression:
    """Return the income from the livestock of the household, with the constants of its equations."""
    return _get_income_from_livestock(s.household, s.equations)


def _observe_sale(s: SimpleNamespace) -> Expression:
    """Return the animals the household sells, with the constants of its equations."""
    return _get_sale(s.household, s.equations)


def _observe_purchase(s: SimpleNamespace) -> Expression:
    """Return the animals the household buys, with the constants of its equations."""
    return _get_purchase(s.household, s.equations)


OBSERVABLES = (
    Observable('crop_production', _observe_crop_production),
    Observable('income_from_crop', _observe_income_from_crop),
    Observable('income_from_livestock', _observe_income_from_livestock),
    Observable('sale', _observe_sale),
    Observable('purchase', _observe_purchase),
)


class CropLivestockHouseholdSystem(DynamicalSystem):
    """Bala's crop livestock model.

    A farming household adds livestock rearing to its crop income. A household with a fixed crop area and a grant or
    loan to start rearing livestock earns the crop production times the price and the sales of animals, and spends on
    its consumption and on buying animals. Every year it sells the integer part of a fraction of its herd and buys as
    many animals as its wealth affords when the herd has room for them, and the animals it buys join the herd after
    three years. The equations and the defaults are those of the STELLA model of Bala et al. (2017, Section 4.11.6),
    whose `DELAY(purchase_of_livestock, 3)` is a pipeline of three years and whose `INT` truncates, so the model is a
    yearly map. The effects of the cropping intensity and the regeneration on the yield are zero. Livestock raises the
    income of the household considerably, but only after the maturation delay.

    The system has the stocks `household.wealth`, `household.livestock`, and `household.yield_multiplier`, and the
    purchases of the previous year `household.purchases`, over years. The observables of the system are
    `crop_production`, `income_from_crop`, `income_from_livestock`, `sale`, and `purchase`.

    Args:
        wealth:
            The initial wealth of the household.

        livestock:
            The initial herd.

        crop_area:
            The crop area, in hectares.

        yield_normal:
            The normal crop yield, in tonnes per hectare.

        price:
            The price of a tonne of crop.

        unit_price:
            The price an animal sells for.

        purchase_price:
            The price of an animal bought.

        household_consumption:
            The consumption of the household per year.

        max_livestock:
            The largest herd the household can rear.

        sale_fraction:
            The fraction of the herd sold every year.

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

    _topics = (
        'agriculture',
        'livestock',
        'household',
        'livelihood',
        'stocks and flows',
        'system dynamics',
        'discrete map',
    )

    def __init__(
        self,
        *,
        wealth: float = 10000.0,
        livestock: float = 4.0,
        crop_area: float = 0.5,
        yield_normal: float = 3.2,
        price: float = 50000.0,
        unit_price: float = 35000.0,
        purchase_price: float = 15000.0,
        household_consumption: float = 75000.0,
        max_livestock: float = 8.0,
        sale_fraction: float = 0.2,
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
            element='household',
            time='discrete',
            label=label,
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
        self.wealth = wealth
        self.livestock = livestock
        self.crop_area = crop_area
        self.yield_normal = yield_normal
        self.price = price
        self.unit_price = unit_price
        self.purchase_price = purchase_price
        self.household_consumption = household_consumption
        self.max_livestock = max_livestock
        self.sale_fraction = sale_fraction

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        sale = int(self.livestock * self.sale_fraction)
        affordable = int(self.wealth / self.purchase_price)
        purchases = float(affordable if affordable <= self.max_livestock + sale - self.livestock else 0)
        return {
            'wealth': self.wealth,
            'livestock': self.livestock,
            'yield_multiplier': 1.0,
            'purchases': purchases,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'crop_area': self.crop_area,
            'yield_normal': self.yield_normal,
            'price': self.price,
            'unit_price': self.unit_price,
            'purchase_price': self.purchase_price,
            'household_consumption': self.household_consumption,
            'max_livestock': self.max_livestock,
            'sale_fraction': self.sale_fraction,
            'yield_regeneration': 0.0,
            'cropping_intensity': 0.0,
        }

    def _get_equations(self) -> Equations:
        """Return the yearly steps of the stocks, the purchases joining the herd three years later."""
        return {
            'wealth': self._get_wealth,
            'livestock': lambda s: (
                s.get_value('household.livestock')
                + s.get_value('household.purchases', lag=2)
                - _get_sale(s.get_value('household'), _get_rates(s))
            ),
            'yield_multiplier': lambda s: (
                s.get_value('household.yield_multiplier')
                * (1 + s.get_value('yield_regeneration') - s.get_value('cropping_intensity'))
            ),
            'purchases': lambda s: _get_purchase(s.get_value('household'), _get_rates(s)),
        }

    @staticmethod
    def _get_wealth(s: SimpleNamespace) -> Expression:
        """Return the wealth after the incomes and the spending of the year."""
        household, rates = s.get_value('household'), _get_rates(s)
        income = _get_income_from_crop(household, rates) + _get_income_from_livestock(household, rates)
        expenditure = _get_purchase(household, rates) * rates.purchase_price + rates.household_consumption
        return s.get_value('household.wealth') + income - expenditure


SYSTEM = 'crop_livestock_household'

blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/household/wealth', name='wealth'),
        rrb.TimeSeriesView(origin='/household/livestock', name='livestock'),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CropLivestockHouseholdSystem().prepare().simulate(horizon=12, observers=[observer])

# %%
# Incomes and the maturation delay
# --------------------------------
# The crop income stays at 80000 a year, slightly above the consumption of 75000. Animals bought in a year join the herd
# three years later, so the income from livestock should stay at zero for the first five years and then come in most
# years, lifting the wealth well above its start, as in Fig. 4.27 of Bala et al.

years = np.asarray(trajectory.times)
fig, (income, herd) = plt.subplots(1, 2, figsize=(10, 4))
income.step(years, trajectory.get_values('income_from_crop'), where='post', label='income from crop')
income.step(
    years,
    trajectory.get_values('income_from_livestock'),
    where='post',
    label='income from livestock',
)
income.step(years, trajectory.get_values('household.wealth'), where='post', label='wealth')
income.set_xlabel('years')
income.set_ylabel('money')
income.set_title('Incomes and wealth')
income.legend()
herd.step(years, trajectory.get_values('purchase'), where='post', label='animals bought')
herd.step(years, trajectory.get_values('sale'), where='post', label='animals sold')
herd.step(years, trajectory.get_values('household.livestock'), where='post', label='herd')
herd.set_xlabel('years')
herd.set_ylabel('animals')
herd.set_title('The herd')
herd.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the STELLA years worked by hand hold: purchases join the herd three years
# later and then bring livestock income.

check_system(CropLivestockHouseholdSystem())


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


trajectory = _run(CropLivestockHouseholdSystem(), 12)
purchase, livestock = trajectory.get_values('purchase'), trajectory.get_values('household.livestock')
assert purchase[1] == 1.0
assert livestock.tolist()[:6] == [4.0, 4.0, 4.0, 4.0, 4.0, 5.0]
wealth = trajectory.get_values('household.wealth')
assert wealth[1] == 10000.0 + 80000.0 - 75000.0 - 15000.0 * purchase[0]
assert np.all(trajectory.get_values('income_from_livestock')[:5] == 0.0)
assert trajectory.get_values('income_from_livestock')[-4:].mean() > 20000.0
assert wealth[-3:].max() > 4 * wealth[0]
