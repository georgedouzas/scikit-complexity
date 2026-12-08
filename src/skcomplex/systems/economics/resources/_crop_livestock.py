"""Resources systems: a farming household that rears livestock.

Its wealth from crops buys livestock that it rears and sells.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, floor

from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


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
    """Return the crop production of the household, with the parameters of its equations."""
    return _get_crop_production(s.household, s.equations)


def _observe_income_from_crop(s: SimpleNamespace) -> Expression:
    """Return the income from the crop of the household, with the parameters of its equations."""
    return _get_income_from_crop(s.household, s.equations)


def _observe_income_from_livestock(s: SimpleNamespace) -> Expression:
    """Return the income from the livestock of the household, with the parameters of its equations."""
    return _get_income_from_livestock(s.household, s.equations)


def _observe_sale(s: SimpleNamespace) -> Expression:
    """Return the animals the household sells, with the parameters of its equations."""
    return _get_sale(s.household, s.equations)


def _observe_purchase(s: SimpleNamespace) -> Expression:
    """Return the animals the household buys, with the parameters of its equations."""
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

    `simulate()` runs to time 12 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.economics.resources import CropLivestockHouseholdSystem
        >>> CropLivestockHouseholdSystem(price=10.0).prepare().system_.get_params()['equations__price']
        10.0
    """

    _horizon = 12.0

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

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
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
            'livestock': lambda s: s.target.livestock + s.target.purchases(t=s.t - 2) - _get_sale(s.target, s),
            'yield_multiplier': lambda s: (
                s.target.yield_multiplier * (1 + s.yield_regeneration - s.cropping_intensity)
            ),
            'purchases': lambda s: _get_purchase(s.target, s),
        }

    @staticmethod
    def _get_wealth(s: SimpleNamespace) -> Expression:
        """Return the wealth after the incomes and the spending of the year."""
        household = s.target
        income = _get_income_from_crop(household, s) + _get_income_from_livestock(household, s)
        expenditure = _get_purchase(household, s) * s.purchase_price + s.household_consumption
        return household.wealth + income - expenditure
