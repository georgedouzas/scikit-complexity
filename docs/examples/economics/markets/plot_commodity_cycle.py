"""
# Commodity cycle with capacity delay

A commodity market sets its price from the inventory coverage. A higher price draws more production from the existing
capacity and leads producers to order new capacity, which arrives only after a construction delay. By the time it
arrives the price has already fallen, so capacity overshoots and the price and the capacity cycle.
"""

# %%
# The market starts in equilibrium, with a capacity of 100 units a year and a quarter of a year of inventory. Demand
# rises by 10% in year 2, and the run lasts 60 years. The blueprint shows the inventory above the capacity.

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
from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import distributed_delay, series, step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity

PRICE_TABLE = ((0.0, 0.5, 1.0, 1.5, 2.0, 3.0), (3.0, 1.8, 1.0, 0.65, 0.5, 0.4))
INVESTMENT_TABLE = ((0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0), (0.0, 0.1, 1.0, 2.5, 4.0, 5.0, 5.5))


class CommodityMarketElement(Element):
    """Commodity market whose inventory production fills and consumption drains.

    Its capacity is built after a delay. The price is a falling table function of the coverage of the demand by the
    inventory relative to the desired coverage. Production is the capacity times the relative price to the supply
    elasticity, consumption the demand times the relative price to minus the demand elasticity. Capacity is ordered at
    the rate of retirements times a rising table function of the smoothed price, completed through a third-order delay,
    and retired over its lifetime. The market holds the stocks, and labelled flows of the system move the commodity and
    the capacity and hold the constants of the market, which the observables read from the flows of the capacity.

    Args:
        label:
            The label of the market.

        inventory:
            The initial inventory of the commodity.

        capacity:
            The initial production capacity per year.
    """

    def __init__(
        self,
        label: str,
        *,
        inventory: Annotated[float, RealSet.closed_open(0, oo), Quantity('commodity')] = 25.0,
        capacity: Annotated[float, RealSet.closed_open(0, oo), Quantity('capacity')] = 100.0,
    ) -> None:
        super().__init__(label)
        self.inventory = inventory
        self.capacity = capacity


PRICING = ('demand', 'demand_step', 'step_time', 'desired_coverage', 'reference_price')


def _get_coverage(s: SimpleNamespace) -> Expression:
    """Return the coverage of the demand by the inventory."""
    return s.inventory / _get_demand(s)


def _get_price(s: SimpleNamespace) -> Expression:
    """Return the price, which falls as the coverage rises above the desired coverage."""
    return s.reference_price * series(_get_coverage(s) / s.desired_coverage, *PRICE_TABLE)


def _get_expected_price(s: SimpleNamespace) -> Expression:
    """Return the expected price, the price smoothed over the expectation time."""
    return distributed_delay(_get_price(s), conserved=False, time=s.expectation_time)


def _get_capacity_orders(s: SimpleNamespace) -> Expression:
    """Return the orders of capacity, which rise with the expected price."""
    return s.capacity / s.lifetime * series(_get_expected_price(s) / s.reference_price, *INVESTMENT_TABLE)


def _observe(function: Callable[[SimpleNamespace], Expression], s: SimpleNamespace) -> Expression:
    """Return a function of the stocks of the market and of the constants of both flows."""
    return function(SimpleNamespace(**vars(s.commodity), **vars(s.capacity_flows), **vars(s.market), t=s.t))


OBSERVABLES = (
    Observable('market.coverage', partial(_observe, _get_coverage)),
    Observable('market.price', partial(_observe, _get_price)),
    Observable('market.expected_price', partial(_observe, _get_expected_price)),
    Observable('market.capacity_orders', partial(_observe, _get_capacity_orders)),
)


def _get_demand(s: SimpleNamespace) -> Expression:
    """Return the demand at the reference price, after its step."""
    return s.demand + step(s.t, s.step_time, s.demand_step)


class CommodityCycleSystem(BaseSystem):
    """A commodity market whose price and capacity cycle.

    New capacity arrives after a delay. The inventory is a stock of the commodity that production fills and consumption
    drains. The price is a falling table function of the inventory coverage, the years of demand the inventory holds,
    relative to the desired coverage. A high price raises the utilization of capacity and lowers consumption with
    constant elasticities. Producers form an expected price by smoothing the price, and order new capacity at the rate
    of retirements multiplied by a rising table function of the expected price. Orders become capacity through a
    third-order delay. After a step in demand the market overshoots, so the price and the capacity oscillate, the
    commodity cycle of Bala et al. Section 4.11.4. The book was not at hand, so the tables and the constants are a
    documented reconstruction of that structure, in years and in units of the reference demand and price. The market
    starts in equilibrium.

    The system has the inventory `market.inventory` and the capacity `market.capacity` in years, the flows
    `market.production`, `market.consumption`, `market.completions`, and `market.retirements`. The observables of the
    system are `market.coverage`, `market.price`, `market.expected_price`, and `market.capacity_orders`.

    Args:
        inventory:
            The initial inventory of the commodity.

        capacity:
            The initial production capacity per year.

        demand:
            The demand per year at the reference price.

        demand_step:
            The permanent change of the demand.

        step_time:
            The year of the change of the demand.

        desired_coverage:
            The years of demand producers want the inventory to hold.

        reference_price:
            The price at the desired coverage.

        supply_elasticity:
            The elasticity of the utilization of capacity with respect to the price.

        demand_elasticity:
            The elasticity of consumption with respect to the price, as a positive number.

        expectation_time:
            The time over which producers smooth the price into their expected price.

        construction_delay:
            The average time between an order of capacity and its completion.

        lifetime:
            The average lifetime of capacity.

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

    _topics = ('commodity cycle', 'delay', 'oscillations', 'stocks and flows', 'system dynamics', 'ode')

    @staticmethod
    def _get_market(s: SimpleNamespace, constants: Sequence[str] = (), pricing: str = '') -> SimpleNamespace:
        """Return the stocks of the market whose commodity or capacity a flow moves.

        They come with the constants of the flow and those of the pricing, which the commodity flows hold, read at the
        prefix `pricing` of their paths, such as `'commodity.'`.
        """
        values = {name: s.get_value(name) for name in constants}
        values |= {name: s.get_value(f'{pricing}{name}') for name in PRICING}
        stocks = {name: s.get_value(f'market.{name}') for name in ('inventory', 'capacity')}
        return SimpleNamespace(**values, **stocks, t=s.get_value('time'))

    def __init__(
        self,
        *,
        inventory: float = 25.0,
        capacity: float = 100.0,
        demand: float = 100.0,
        demand_step: float = 10.0,
        step_time: float = 2.0,
        desired_coverage: float = 0.25,
        reference_price: float = 1.0,
        supply_elasticity: float = 0.1,
        demand_elasticity: float = 0.25,
        expectation_time: float = 1.0,
        construction_delay: float = 3.0,
        lifetime: float = 15.0,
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
        self.inventory = inventory
        self.capacity = capacity
        self.demand = demand
        self.demand_step = demand_step
        self.step_time = step_time
        self.desired_coverage = desired_coverage
        self.reference_price = reference_price
        self.supply_elasticity = supply_elasticity
        self.demand_elasticity = demand_elasticity
        self.expectation_time = expectation_time
        self.construction_delay = construction_delay
        self.lifetime = lifetime

    def _check(self) -> None:
        """Raise an error for a negative step time or a demand, coverage, price, or time that is not positive.

        Raises:
            ValidationError:
                The step time is negative, or the demand, the desired coverage, the reference price, the expectation
                time, or the lifetime is not positive, named in the message.
        """
        super()._check()
        if self.step_time < 0:
            error_msg = f'The step_time of the system {self.label!r} must not be negative, not {self.step_time!r}.'
            raise ValidationError(error_msg)
        positive = (
            ('demand', self.demand),
            ('desired_coverage', self.desired_coverage),
            ('reference_price', self.reference_price),
            ('expectation_time', self.expectation_time),
            ('lifetime', self.lifetime),
        )
        for name, value in positive:
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_production(s: SimpleNamespace) -> Expression:
        """Return the production.

        It is the capacity times the relative price to the supply elasticity.
        """
        market = CommodityCycleSystem._get_market(s)
        return market.capacity * (_get_price(market) / market.reference_price) ** s.get_value('supply_elasticity')

    @staticmethod
    def _get_consumption(s: SimpleNamespace) -> Expression:
        """Return the consumption.

        It is the demand times the relative price to minus the demand elasticity.
        """
        market = CommodityCycleSystem._get_market(s)
        relative = _get_price(market) / market.reference_price
        return _get_demand(market) * relative ** (-s.get_value('demand_elasticity'))

    @staticmethod
    def _get_completions(s: SimpleNamespace) -> Expression:
        """Return the completions of capacity, the orders through a third-order delay, at the commodity pricing."""
        market = CommodityCycleSystem._get_market(s, ('expectation_time', 'lifetime'), 'commodity.')
        return distributed_delay(_get_capacity_orders(market), order=3, time=s.get_value('construction_delay'))

    @staticmethod
    def _get_commodity_flows(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the production into the inventory and the consumption out of it."""
        inventory = s.get_value('market.inventory')
        return [
            DynamicLaw(target={inventory: +1}, rate=CommodityCycleSystem._get_production(s), label='production'),
            DynamicLaw(target={inventory: -1}, rate=CommodityCycleSystem._get_consumption(s), label='consumption'),
        ]

    @staticmethod
    def _get_capacity_flows(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the completions of capacity and its retirements over its lifetime."""
        capacity = s.get_value('market.capacity')
        return [
            DynamicLaw(target={capacity: +1}, rate=CommodityCycleSystem._get_completions(s), label='completions'),
            DynamicLaw(target={capacity: -1}, rate=capacity / s.get_value('lifetime'), label='retirements'),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants.

        Both flows read the demand and the price, whose constants the commodity flows hold and the flows of the
        capacity read as `s.get_value('commodity.<name>')`. The flows of the capacity hold the expectation time and
        the lifetime that the orders read.
        """
        market = CommodityMarketElement('market', inventory=self.inventory, capacity=self.capacity)
        pricing = {
            'demand': self.demand,
            'demand_step': self.demand_step,
            'step_time': self.step_time,
            'desired_coverage': self.desired_coverage,
            'reference_price': self.reference_price,
        }
        commodity = Interaction(
            'commodity',
            constants={
                'supply_elasticity': self.supply_elasticity,
                'demand_elasticity': self.demand_elasticity,
                **pricing,
            },
            laws=self._get_commodity_flows,
        )
        capacity_flows = Interaction(
            'capacity_flows',
            constants={
                'construction_delay': self.construction_delay,
                'expectation_time': self.expectation_time,
                'lifetime': self.lifetime,
            },
            laws=self._get_capacity_flows,
        )

        return System(self.label, components=[market, commodity, capacity_flows])


SYSTEM = 'commodity_cycle'

blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/market/inventory', name='inventory'),
        rrb.TimeSeriesView(origin='/market/capacity', name='capacity'),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CommodityCycleSystem().prepare().simulate(horizon=np.arange(241) * 0.25, observers=[observer])

# %%
# The price leads the capacity
# ----------------------------
# The loop analysis finds the balancing loops of the market. The longest one runs from the capacity through the
# production to the inventory, whose price sets the capacity orders, and back through the construction delay and the
# completions to the capacity, and its delay drives the cycle. The price peaks first, the capacity orders follow, and
# the capacity peaks years later.

polarities = loops(CommodityCycleSystem()).polarities
summary = ', '.join(f'{polarities.count(kind)} {kind}' for kind in ('reinforcing', 'balancing'))

times = np.asarray(trajectory.times)
fig, (price, capacity) = plt.subplots(1, 2, figsize=(10, 4))
price.plot(times, trajectory.get_values('market.price'), label='price')
price.plot(times, trajectory.get_values('market.expected_price'), '--', label='expected price')
price.set_xlabel('years')
price.set_ylabel('price relative to the reference')
price.set_title('The price')
price.legend()
capacity.plot(times, trajectory.get_values('market.capacity_orders'), label='capacity orders')
capacity.plot(times, trajectory.get_values('market.completions'), '--', label='completions')
capacity.plot(times, trajectory.get_values('market.retirements'), ':', label='retirements')
capacity.set_xlabel('years')
capacity.set_ylabel('capacity per year')
capacity.set_title('The flows of capacity')
capacity.legend()
fig.suptitle(f'Feedback loops: {summary}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the capacity and the price cycle after the demand step, the elasticities, the
# delay, and the reference price are constants of the flows, and a lifetime that is not positive is rejected.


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


def _run_seeded(system, until, dt, observed=None):
    """Return the run of a system with a fixed seed, recording the observables of the system `observed` if given."""
    observables = [] if observed is None else list(observed.observables)
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


def _peaks(values):
    """Return the indices of the local maxima of a series."""
    return np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])) + 1


check_system(CommodityCycleSystem())

seeded = _run_seeded(CommodityCycleSystem().prepare().system_, 40.0, 0.5, CommodityCycleSystem())
capacity, price = seeded.get_values('market.capacity'), seeded.get_values('market.price')
assert np.allclose(price[:4], 1.0)
assert len(_peaks(capacity)) >= 2
assert price.max() > 1.2
assert price.min() < 0.7

built = CommodityCycleSystem(supply_elasticity=0.2, construction_delay=4.0).prepare().system_
params = built.get_params()
assert (params['commodity__supply_elasticity'], params['capacity_flows__construction_delay']) == (0.2, 4.0)
assert 'market__supply_elasticity' not in params
rigid = built.set_params(commodity__demand_elasticity=0.0).prepare().simulate(horizon=np.arange(2.0))
assert np.all(np.isfinite(rigid.get_values('market.inventory')))

built = CommodityCycleSystem().prepare().system_
assert built.get_params()['commodity__reference_price'] == 1.0
assert 'capacity_flows__reference_price' not in built.get_params()
built.set_params(commodity__reference_price=2.0)
assert np.allclose(_run_seeded(built, 1.0, 0.5, CommodityCycleSystem()).get_values('market.price'), 2.0)

with expect_error(ValidationError, 'lifetime'):
    CommodityCycleSystem(lifetime=0.0).prepare()
