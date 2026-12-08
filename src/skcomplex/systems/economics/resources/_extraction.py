"""Natural resources systems: capital that grows by extracting a resource.

The resource is nonrenewable or renewable.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import clip, series
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity
from ...general.dynamics import StockFlowSystem
from ...general.dynamics.types import FlowTable

FISH_YIELD = (0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49, 0.64, 0.81, 1.0)
REGENERATION = (0.0, 0.25, 0.4, 0.48, 0.5, 0.5, 0.48, 0.4, 0.3, 0.15, 0.0)
PRICE_BY_YIELD = (10.0, 7.0, 5.0, 3.0, 2.0, 1.5, 1.2)
OIL_YIELD = (0.0, 0.1, 0.25, 0.45, 0.65, 0.8, 0.9, 0.95, 0.98, 1.0, 1.0)
RESOURCE_LEVELS = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0)
YIELD_LEVELS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


class FisheryElement(Element):
    """Capital that harvests a regenerating resource.

    Its price rises as the yield falls. The resource regenerates at a rate per unit of stock that is a hump-shaped table
    of the stock, zero when it is empty or full. The harvest is the capital times the yield per unit of capital, a table
    of the stock. The fishery holds the stocks, and transfers within it of the system move the resource and the
    capital, read the tables, and hold the cost, the growth goal, and the lifetime of the capital.

    Args:
        label:
            The label of the fishery.

        resource:
            The initial resource stock.

        capital:
            The initial capital.

    Examples:
        >>> from skcomplex.systems.economics.resources import FisheryElement
        >>> FisheryElement('fishery', capital=10.0).capital
        10.0
    """

    def __init__(
        self,
        label: str,
        *,
        resource: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 1000.0,
        capital: Annotated[float, RealSet.closed_open(0, oo), Quantity('capital')] = 5.0,
    ) -> None:
        super().__init__(label)
        self.resource = resource
        self.capital = capital


class OilEconomySystem(StockFlowSystem):
    """Meadows' oil economy, capital that grows on a nonrenewable resource.

    The capital collapses as the resource runs out. The capital grows exponentially while extraction is cheap, peaks as
    falling yields cut the profit, and declines with depreciation, leaving part of the resource in the ground. The
    system has the resource `oil.resource` and the capital `oil.capital`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        resource:
            The initial resource stock.

        capital:
            The initial capital.

        price:
            The price of the resource, used without a price table.

        cost:
            The operating cost per unit of capital.

        growth_goal:
            The largest investment per unit of capital.

        lifetime:
            The average lifetime of the capital.

        price_table:
            The price at the yields 0, 0.1, 0.2, 0.4, 0.6, 0.8, and 1, or `None` for a constant price.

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
        - Meadows 2008

    Examples:
        >>> from skcomplex.systems.economics.resources import OilEconomySystem
        >>> OilEconomySystem(resource=2000.0, price=4.0).prepare().system_.get_params()['flows__price']
        4.0
    """

    _horizon = np.arange(101.0)

    _topics = ('nonrenewable resource', 'system dynamics', 'ode')

    @staticmethod
    def _get_efficiency(holder: SimpleNamespace, yields: Sequence[float]) -> Expression:
        """Return the yield per unit of capital, a table of the resource stock."""
        return series(holder.resource, RESOURCE_LEVELS, yields)

    @staticmethod
    def _get_investment(holder: SimpleNamespace, revenue: Expression, rates: SimpleNamespace) -> Expression:
        """Return the investment.

        It is the profit of a revenue clipped to the growth goal per unit of capital, at the cost and the growth goal of
        `rates`.
        """
        return clip(revenue - rates.cost * holder.capital, 0, rates.growth_goal * holder.capital)

    @staticmethod
    def _harvest(holder: SimpleNamespace, yields: Sequence[float]) -> Expression:
        """Return the harvest or extraction.

        It is the capital times the yield per unit of capital.
        """
        return holder.capital * OilEconomySystem._get_efficiency(holder, yields)

    def __init__(
        self,
        *,
        resource: float = 1000.0,
        capital: float = 5.0,
        price: float = 3.0,
        cost: float = 0.1,
        growth_goal: float = 0.1,
        lifetime: float = 20.0,
        price_table: Sequence[float] | None = None,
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
            element='oil',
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
        self.resource = resource
        self.capital = capital
        self.price = price
        self.cost = cost
        self.growth_goal = growth_goal
        self.lifetime = lifetime
        self.price_table = price_table

    @staticmethod
    def _get_oil_price(s: SimpleNamespace, yields: Sequence[float], prices: Sequence[float] | None) -> Expression:
        """Return the price of the oil, the constant `price` of the namespace or a table of the yield."""
        return (
            s.price
            if prices is None
            else series(OilEconomySystem._get_efficiency(s.target, yields), YIELD_LEVELS, prices)
        )

    def _check(self) -> None:
        """Raise an error for a parameter outside its allowed values.

        Raises:
            ValidationError:
                The price or the lifetime is not positive, or the cost or the growth goal is negative, named in the
                message.
        """
        super()._check()
        for name, value in (('price', self.price), ('lifetime', self.lifetime)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('cost', self.cost), ('growth_goal', self.growth_goal)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'resource': self.resource,
            'capital': self.capital,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stocks, by name."""
        return {
            'resource': RealSet.closed_open(0, oo),
            'capital': RealSet.closed_open(0, oo),
        }

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'resource': 'oil',
            'capital': 'capital',
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'price': self.price,
            'cost': self.cost,
            'growth_goal': self.growth_goal,
            'lifetime': self.lifetime,
        }

    def _get_flows(self) -> FlowTable:
        """Return the extraction of the resource, the investment in capital, and its depreciation."""
        prices = None if self.price_table is None else tuple(float(value) for value in self.price_table)
        return {
            'extraction': ('resource', None, lambda s: OilEconomySystem._harvest(s.target, OIL_YIELD)),
            'investment': (
                None,
                'capital',
                lambda s: OilEconomySystem._get_investment(
                    s.target,
                    self._get_oil_price(s, OIL_YIELD, prices) * OilEconomySystem._harvest(s.target, OIL_YIELD),
                    s,
                ),
            ),
            'depreciation': ('capital', None, lambda s: s.target.capital / s.lifetime),
        }


class FisheryCapitalSystem(BaseSystem):
    """Meadows' fishing fleet, capital that grows on a renewable resource.

    The capital can overshoot the resource. The capital grows while the harvest pays, and the outcome depends on the
    yield per unit of capital. With the default yield, which falls with the square of the stock, the fleet and the stock
    settle at an equilibrium. A technology that keeps the yield high at low stocks lets the fleet overshoot, and the
    stock and then the fleet collapse. The system has the resource `fishery.resource` and the capital `fishery.capital`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        resource:
            The initial resource stock.

        capital:
            The initial capital.

        cost:
            The operating cost per unit of capital.

        growth_goal:
            The largest investment per unit of capital.

        lifetime:
            The average lifetime of the capital.

        yield_table:
            The yield per unit of capital at the resource levels 0, 100, ..., 1000.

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
        - Meadows 2008

    Examples:
        >>> from skcomplex.systems.economics.resources import FisheryCapitalSystem
        >>> FisheryCapitalSystem(lifetime=10.0).prepare().system_.get_params()['depreciation__lifetime']
        10.0
    """

    _horizon = np.arange(101.0)

    _topics = ('renewable resource', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        resource: float = 1000.0,
        capital: float = 5.0,
        cost: float = 1.0,
        growth_goal: float = 0.1,
        lifetime: float = 20.0,
        yield_table: Sequence[float] = FISH_YIELD,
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
        self.resource = resource
        self.capital = capital
        self.cost = cost
        self.growth_goal = growth_goal
        self.lifetime = lifetime
        self.yield_table = yield_table

    @staticmethod
    def _get_fish_revenue(holder: SimpleNamespace, yields: Sequence[float], prices: Sequence[float]) -> Expression:
        """Return the revenue of the harvest at the price, a table of the yield."""
        return series(
            OilEconomySystem._get_efficiency(holder, yields),
            YIELD_LEVELS,
            prices,
        ) * OilEconomySystem._harvest(holder, yields)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        fishery = FisheryElement('fishery', resource=self.resource, capital=self.capital)
        yields, regenerations, prices = tuple(float(value) for value in self.yield_table), REGENERATION, PRICE_BY_YIELD

        fish = Interaction(
            'fish',
            roles={'target': 'fishery'},
            laws=lambda s: [
                RateLaw(
                    {s.target.resource: +1},
                    s.target.resource * series(s.target.resource, RESOURCE_LEVELS, regenerations),
                    label='regeneration',
                ),
                RateLaw({s.target.resource: -1}, OilEconomySystem._harvest(s.target, yields), label='harvest'),
            ],
        )
        investment = Interaction(
            'investment',
            roles={'target': 'fishery'},
            params={'cost': self.cost, 'growth_goal': self.growth_goal},
            laws=lambda s: [
                RateLaw(
                    {s.target.capital: +1},
                    OilEconomySystem._get_investment(s.target, self._get_fish_revenue(s.target, yields, prices), s),
                    label='investment',
                ),
            ],
        )
        depreciation = Interaction(
            'depreciation',
            roles={'target': 'fishery'},
            params={'lifetime': self.lifetime},
            laws=lambda s: [RateLaw({s.target.capital: -1}, s.target.capital / s.lifetime, label='depreciation')],
        )
        return System(
            self.label,
            elements=[fishery],
            interactions=[fish, investment, depreciation],
        )
