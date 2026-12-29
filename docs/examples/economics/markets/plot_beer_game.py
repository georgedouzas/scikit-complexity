"""
# Beer distribution game

A retailer, a wholesaler, a distributor, and a factory pass orders upstream and beer downstream, each through a delay.
Every echelon orders by Sterman's anchoring and adjustment rule, which underweights the beer already on order. When
customer demand steps from 4 to 8 cases a week, the orders swing wider at every echelon upstream, the bullwhip effect.
"""

# %%
# Every echelon starts with 12 cases and the chain ships 4 cases a week. Demand doubles in week 5, and the run lasts
# 36 weeks. The blueprint shows the inventory of every echelon.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import pairwise
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import distributed_delay, maximum, minimum, step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity, Role

ECHELONS = ('retailer', 'wholesaler', 'distributor', 'factory')
ORDER_CONSTANTS = ('alpha', 'beta', 'desired')
DEMAND_CONSTANTS = ('demand', 'step_time', 'demand_step')


class EchelonElement(Element):
    """Echelon of a supply chain, the stocks of a retailer, a wholesaler, a distributor, or a factory.

    The interactions of `BeerGameSystem` ship its backlog from its inventory, order by anchoring and adjustment, and
    hold the constants of the rules.

    Args:
        label:
            The label of the echelon.

        inventory:
            The initial inventory, in cases.

        in_transit:
            The initial beer on its way to the echelon.

        backlog:
            The initial orders waiting to ship.

        expected:
            The initial expected demand.

        supply_line:
            The initial beer ordered and not received.
    """

    def __init__(
        self,
        label: str,
        *,
        inventory: Annotated[float, RealSet.closed_open(0, oo), Quantity('beer')] = 12.0,
        in_transit: Annotated[float, RealSet.closed_open(0, oo), Quantity('beer')] = 8.0,
        backlog: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        expected: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        supply_line: Annotated[float, RealSet.closed_open(0, oo)] = 16.0,
    ) -> None:
        super().__init__(label)
        self.inventory = inventory
        self.in_transit = in_transit
        self.backlog = backlog
        self.expected = expected
        self.supply_line = supply_line


class EchelonInteraction(Interaction):
    """Shipping of the backlog of an echelon of a supply chain and the decay of its expected demand.

    The echelon ships its backlog over the dispatch time, limited by its inventory, and its expected demand decays at
    the rate `theta`, while the orders that reach it raise both.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the echelon.

        theta:
            The rate at which the expected demand adapts to incoming orders.

        dispatch_time:
            The constant of another interaction that holds the time over which the echelon ships its backlog, as
            `'<interaction>.<name>'`, such as `'timing.dispatch_time'`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        theta: Annotated[float, RealSet.closed_open(0, oo)] = 0.36,
        dispatch_time: str = 'timing.dispatch_time',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.theta = theta
        self.dispatch_time = dispatch_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the shipping of the backlog and the decay of the expectation as the laws.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        echelon, dispatch_time = context.get_value(self.target), context.get_value(self.dispatch_time)
        expected = context.get_value(f'{self.target}.expected')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.backlog'),
                rate=-EchelonInteraction._get_shipments(echelon, dispatch_time),
            ),
            DynamicLaw(target=expected, rate=-context.get_value('theta') * expected),
        ]

    @staticmethod
    def _get_shipments(echelon: SimpleNamespace, dispatch_time: object) -> Expression:
        """Return the shipments of an echelon, its backlog limited by its inventory over the dispatch time."""
        return minimum(echelon.backlog, echelon.inventory) / dispatch_time


class BreweryInteraction(Interaction):
    """Brewery of a supply chain.

    It brews the orders of the factory over its production delay. The brewing is a flow `starts` into the beer in
    production at the factory and a flow `completions` on to its inventory. The factory orders by Sterman's anchoring
    and adjustment rule, its expected demand plus `alpha` times the gap between its desired stock and its effective
    inventory, the inventory less the backlog, less `beta` times its supply line, never negative.

    Args:
        label:
            The label of the brewery.

        factory:
            The path of the factory.

        alpha:
            The fraction of the stock gap ordered per week.

        beta:
            The weight of the supply line in the stock gap.

        desired:
            The desired stock `S'` of the factory.

        production_delay:
            The average time a brew takes.
    """

    def __init__(
        self,
        label: str,
        *,
        factory: Role,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.26,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.34,
        desired: float = 13.44,
        production_delay: Annotated[float, RealSet.open(0, oo)] = 3.0,
    ) -> None:
        super().__init__(label)
        self.factory = factory
        self.alpha = alpha
        self.beta = beta
        self.desired = desired
        self.production_delay = production_delay

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the starts and the completions of the brews as the flows.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        factory, rates = context.get_value(self.factory), _get_rates(context, (*ORDER_CONSTANTS, 'production_delay'))
        in_transit, inventory = (context.get_value(f'{self.factory}.{name}') for name in ('in_transit', 'inventory'))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target={in_transit: +1},
                rate=BreweryInteraction._get_orders(factory, rates),
                label='starts',
            ),
            DynamicLaw(
                target={in_transit: -1, inventory: +1},
                rate=BreweryInteraction._get_completions(factory, rates),
                label='completions',
            ),
        ]

    @staticmethod
    def _get_orders(echelon: SimpleNamespace, rates: SimpleNamespace) -> Expression:
        """Return the orders of an echelon by Sterman's anchoring and adjustment rule, with the constants of `rates`.

        They are never negative.
        """
        effective = echelon.inventory - echelon.backlog
        orders = echelon.expected + rates.alpha * (rates.desired - effective - rates.beta * echelon.supply_line)
        return maximum(orders, 0)

    @staticmethod
    def _get_completions(factory: SimpleNamespace, rates: SimpleNamespace) -> Expression:
        """Return the brews completed for the factory.

        They are its orders after a third-order production delay.
        """
        return distributed_delay(BreweryInteraction._get_orders(factory, rates), order=3, time=rates.production_delay)


class RetailDemandInteraction(Interaction):
    """Customers of a supply chain, who take the shipments of the retailer.

    The sales are a flow out of the inventory of the retailer.

    Args:
        label:
            The label of the customers.

        retailer:
            The path of the retailer.

        dispatch_time:
            The constant of another interaction that holds the time over which the retailer ships its backlog, as
            `'<interaction>.<name>'`, such as `'timing.dispatch_time'`.
    """

    def __init__(
        self,
        label: str,
        *,
        retailer: Role,
        dispatch_time: str = 'timing.dispatch_time',
    ) -> None:
        super().__init__(label)
        self.retailer = retailer
        self.dispatch_time = dispatch_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sales out of the inventory of the retailer as the flow.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        retailer = context.get_value(self.retailer)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target={context.get_value(f'{self.retailer}.inventory'): -1},
                rate=EchelonInteraction._get_shipments(retailer, context.get_value(self.dispatch_time)),
                label='sales',
            ),
        ]


class SupplyLinkInteraction(Interaction):
    """Link of a supply chain.

    It ships beer from the upstream echelon to the downstream echelon. The shipments flow from the inventory of the
    upstream echelon to the beer in transit to the downstream echelon, and the arrivals, after a third-order delay of
    the shipping delay, flow on to its inventory.

    Args:
        label:
            The label of the link.

        downstream:
            The path of the echelon that orders.

        upstream:
            The path of the echelon that ships.

        dispatch_time:
            The constant of another interaction that holds the time over which the upstream echelon ships its
            backlog, as `'<interaction>.<name>'`, such as `'timing.dispatch_time'`.

        shipping_delay:
            The average time a shipment takes to reach the downstream echelon.
    """

    def __init__(
        self,
        label: str,
        *,
        downstream: Role,
        upstream: Role,
        dispatch_time: str = 'timing.dispatch_time',
        shipping_delay: Annotated[float, RealSet.open(0, oo)] = 2.0,
    ) -> None:
        super().__init__(label)
        self.downstream = downstream
        self.upstream = upstream
        self.dispatch_time = dispatch_time
        self.shipping_delay = shipping_delay

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the shipments and their arrivals as the flows.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        upstream, dispatch_time = context.get_value(self.upstream), context.get_value(self.dispatch_time)
        in_transit, inventory = (context.get_value(f'{self.downstream}.{name}') for name in ('in_transit', 'inventory'))
        arrivals = SupplyLinkInteraction._get_arrivals(upstream, dispatch_time, context.get_value('shipping_delay'))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target={context.get_value(f'{self.upstream}.inventory'): -1, in_transit: +1},
                rate=EchelonInteraction._get_shipments(upstream, dispatch_time),
                label='shipments',
            ),
            DynamicLaw(target={in_transit: -1, inventory: +1}, rate=arrivals, label='arrivals'),
        ]

    @staticmethod
    def _get_arrivals(upstream: SimpleNamespace, dispatch_time: object, shipping_delay: object) -> Expression:
        """Return the arrivals at the downstream echelon.

        They are the shipments of the upstream echelon after a third-order shipping delay.
        """
        shipments = EchelonInteraction._get_shipments(upstream, dispatch_time)
        return distributed_delay(shipments, order=3, time=shipping_delay)


def _get_orders_of(label: str, s: SimpleNamespace) -> Expression:
    """Return the orders of an echelon of the namespace of the system, with the constants of its supply line."""
    return BreweryInteraction._get_orders(vars(s)[label], vars(s)[f'{label}_supply_line'])


def _get_shipments_of(label: str, s: SimpleNamespace) -> Expression:
    """Return the shipments of an echelon of the namespace of the system, with the dispatch time of the timing."""
    return EchelonInteraction._get_shipments(vars(s)[label], s.timing.dispatch_time)


def _get_customer_orders(s: SimpleNamespace) -> Expression:
    """Return the orders of the customers of the namespace of the system, with the constants of the backlog."""
    return _get_demand(s.retailer_backlog, s.t)


OBSERVABLES = (
    *(Observable(f'{label}.orders', partial(_get_orders_of, label)) for label in ECHELONS),
    *(Observable(f'{label}.shipments', partial(_get_shipments_of, label)) for label in ECHELONS),
    Observable('customers.orders', _get_customer_orders),
)


def _get_demand(rates: SimpleNamespace, t: Expression) -> Expression:
    """Return the orders of the customers, the demand of `rates` after its step."""
    return rates.demand + step(t, rates.step_time, rates.demand_step)


def _get_rates(s: SimpleNamespace, names: Sequence[str]) -> SimpleNamespace:
    """Return the constants of an interaction that its laws read by path, as the namespace the helpers take."""
    return SimpleNamespace(**{name: s.get_value(name) for name in names})


class BeerGameSystem(BaseSystem):
    """Sterman's beer distribution game.

    Its orders swing wider at every echelon upstream. A retailer, a wholesaler, a distributor, and a factory each hold
    an inventory of beer and a backlog of orders waiting to ship. Each ships its backlog over the dispatch time, limited
    by its inventory, and the beer reaches the next echelon downstream after the shipping delay. Orders reach the next
    echelon upstream after the mail delay, and the factory brews its orders over the production delay. Customer demand
    steps from 4 to 8 cases a week in week 5. Every echelon orders by Sterman's anchoring and adjustment rule, its
    expected demand plus `alpha` times the gap between its desired stock `S'` and its effective inventory, the inventory
    less the backlog, plus `beta` times its supply line, the beer it ordered and has not received. The expected demand
    adapts to incoming orders at the rate `theta`. The defaults of `theta`, `alpha`, and `beta` are the median estimates
    of Sterman 1989, and `S'` is set so the chain starts in equilibrium at 4 cases a week. The game is weekly and its
    delays are fixed, while this system is a continuous approximation in which third-order delays stand in for the fixed
    ones. The amplitude of the orders grows from the retailer to the factory, the bullwhip effect.

    The system has the stocks `<echelon>.inventory`, `<echelon>.in_transit`, `<echelon>.backlog`, `<echelon>.expected`,
    and `<echelon>.supply_line` of the echelons `retailer`, `wholesaler`, `distributor`, and `factory`, and the flows
    `<upstream>_to_<downstream>.shipments` between the echelons, `<downstream>.arrivals` at every echelon a link
    supplies, `retailer.sales`, and `factory.starts` and `factory.completions`. The interaction `timing` holds the
    dispatch time and the mail delay that every echelon shares. The interactions `<echelon>_shipping` ship the backlog
    of every echelon and decay its expectation, the rates `<echelon>_backlog` and `<echelon>_expected` add the orders
    that reach every echelon and adapt its expectation, and the rates `<echelon>_supply_line` keep its supply line. The
    observables of the system are the orders `<echelon>.orders` and the shipments `<echelon>.shipments` of every
    echelon, and the orders of the customers `customers.orders`.

    Args:
        inventory:
            The initial inventory of every echelon, in cases.

        demand:
            The customer demand, in cases a week.

        demand_step:
            The permanent change of the customer demand.

        step_time:
            The week of the change of the customer demand.

        theta:
            The rate at which the expected demand adapts to incoming orders.

        alpha:
            The fraction of the stock gap ordered per week.

        beta:
            The weight of the supply line in the stock gap.

        dispatch_time:
            The time over which an echelon ships its backlog.

        mail_delay:
            The average time an order takes to reach the next echelon upstream.

        shipping_delay:
            The average time a shipment takes to reach the next echelon downstream.

        production_delay:
            The average time the factory takes to brew its orders.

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
        - Sterman 1989
    """

    _topics = ('supply chain', 'bullwhip effect', 'delay', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        inventory: float = 12.0,
        demand: float = 4.0,
        demand_step: float = 4.0,
        step_time: float = 5.0,
        theta: float = 0.36,
        alpha: float = 0.26,
        beta: float = 0.34,
        dispatch_time: float = 1.0,
        mail_delay: float = 2.0,
        shipping_delay: float = 2.0,
        production_delay: float = 3.0,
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
        self.demand = demand
        self.demand_step = demand_step
        self.step_time = step_time
        self.theta = theta
        self.alpha = alpha
        self.beta = beta
        self.dispatch_time = dispatch_time
        self.mail_delay = mail_delay
        self.shipping_delay = shipping_delay
        self.production_delay = production_delay

    def _check(self) -> None:
        """Raise an error for a demand, a step time, or a time of the timing the system cannot take.

        The other constants are checked by the interactions that hold them.

        Raises:
            ValidationError:
                The demand or the week of its step is negative, or the dispatch time or the mail delay is not positive,
                named in the message.
        """
        super()._check()
        for name, value in (('demand', self.demand), ('step_time', self.step_time)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('dispatch_time', self.dispatch_time), ('mail_delay', self.mail_delay)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_received(s: SimpleNamespace, downstream: str) -> Expression:
        """Return the orders of the downstream echelon that reach its supplier.

        They arrive after a third-order mail delay, which the timing holds, with the constants of the orders of `s`.
        """
        orders = BreweryInteraction._get_orders(s.get_value(downstream), _get_rates(s, ORDER_CONSTANTS))
        return distributed_delay(orders, order=3, time=s.get_value('timing.mail_delay'))

    def _get_desired(self, label: str) -> float:
        """Return the desired stock `S'` of an echelon, which starts the chain in equilibrium."""
        pipeline = self.production_delay if label == 'factory' else self.shipping_delay
        lead_time = pipeline if label == 'factory' else self.mail_delay + self.shipping_delay
        return self.inventory - self.demand * self.dispatch_time + self.beta * self.demand * lead_time

    def _get_link_rates(self, downstream: str, upstream: str) -> list[Interaction]:
        """Return the rates of a link.

        They are the supply line of the downstream echelon and the incoming orders upstream, with the constants of the
        orders of the downstream echelon.
        """
        orders = {'alpha': self.alpha, 'beta': self.beta, 'desired': self._get_desired(downstream)}
        return [
            Interaction(
                f'{downstream}_supply_line',
                constants={**orders, 'shipping_delay': self.shipping_delay},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value(f'{downstream}.supply_line'),
                        rate=BreweryInteraction._get_orders(s.get_value(downstream), _get_rates(s, ORDER_CONSTANTS))
                        - SupplyLinkInteraction._get_arrivals(
                            s.get_value(upstream),
                            s.get_value('timing.dispatch_time'),
                            s.get_value('shipping_delay'),
                        ),
                    ),
                ],
            ),
            Interaction(
                f'{upstream}_backlog',
                constants=orders,
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value(f'{upstream}.backlog'),
                        rate=BeerGameSystem._get_received(s, downstream),
                    ),
                ],
            ),
            Interaction(
                f'{upstream}_expected',
                constants={**orders, 'theta': self.theta},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value(f'{upstream}.expected'),
                        rate=s.get_value('theta') * BeerGameSystem._get_received(s, downstream),
                    ),
                ],
            ),
        ]

    def _get_customer_rates(self) -> list[Interaction]:
        """Return the rates of the customers.

        They are the demand that reaches the retailer and its expectation.
        """
        demand = {'demand': self.demand, 'demand_step': self.demand_step, 'step_time': self.step_time}
        return [
            Interaction(
                'retailer_backlog',
                constants=demand,
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('retailer.backlog'),
                        rate=_get_demand(_get_rates(s, DEMAND_CONSTANTS), s.get_value('time')),
                    ),
                ],
            ),
            Interaction(
                'retailer_expected',
                constants={**demand, 'theta': self.theta},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('retailer.expected'),
                        rate=s.get_value('theta') * _get_demand(_get_rates(s, DEMAND_CONSTANTS), s.get_value('time')),
                    ),
                ],
            ),
        ]

    def _get_brewery_rate(self) -> Interaction:
        """Return the rate of the supply line of the factory.

        It is its orders less the brews completed.
        """
        return Interaction(
            'factory_supply_line',
            constants={
                'alpha': self.alpha,
                'beta': self.beta,
                'desired': self._get_desired('factory'),
                'production_delay': self.production_delay,
            },
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('factory.supply_line'),
                    rate=BreweryInteraction._get_orders(s.get_value('factory'), _get_rates(s, ORDER_CONSTANTS))
                    - BreweryInteraction._get_completions(
                        s.get_value('factory'),
                        _get_rates(s, (*ORDER_CONSTANTS, 'production_delay')),
                    ),
                ),
            ],
        )

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        throughput = self.demand * self.dispatch_time
        echelons = []
        for label in ECHELONS:
            pipeline = self.production_delay if label == 'factory' else self.shipping_delay
            lead_time = pipeline if label == 'factory' else self.mail_delay + self.shipping_delay
            echelon = EchelonElement(
                label,
                inventory=self.inventory,
                in_transit=self.demand * pipeline,
                backlog=throughput,
                expected=self.demand,
                supply_line=self.demand * lead_time,
            )
            echelons.append(echelon)
        timing = Interaction('timing', constants={'dispatch_time': self.dispatch_time, 'mail_delay': self.mail_delay})
        shipping = [EchelonInteraction(f'{label}_shipping', target=label, theta=self.theta) for label in ECHELONS]
        links = [
            interaction
            for downstream, upstream in pairwise(ECHELONS)
            for interaction in (
                *self._get_link_rates(downstream, upstream),
                SupplyLinkInteraction(
                    f'{upstream}_to_{downstream}',
                    downstream=downstream,
                    upstream=upstream,
                    shipping_delay=self.shipping_delay,
                ),
            )
        ]
        customers = [
            *self._get_customer_rates(),
            RetailDemandInteraction('customers', retailer='retailer'),
        ]
        brewery = BreweryInteraction(
            'brewery',
            factory='factory',
            alpha=self.alpha,
            beta=self.beta,
            desired=self._get_desired('factory'),
            production_delay=self.production_delay,
        )
        return System(
            self.label,
            components=[*echelons, timing, *shipping, *links, *customers, self._get_brewery_rate(), brewery],
        )


SYSTEM = 'beer_game'
ECHELONS = ('retailer', 'wholesaler', 'distributor', 'factory')

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=[f'/{echelon}/inventory' for echelon in ECHELONS],
        name='inventories',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = BeerGameSystem().prepare().simulate(horizon=np.arange(73) * 0.5, observers=[observer])

# %%
# The bullwhip effect
# -------------------
# The orders of each echelon peak later and higher than the orders it receives. The peak orders grow from the
# retailer to the factory, although customer demand only doubles.

times = np.asarray(trajectory.times)
fig, (orders, peaks) = plt.subplots(1, 2, figsize=(10, 4))
orders.plot(times, trajectory.get_values('customers.orders'), color='black', linestyle=':', label='customer demand')
for echelon in ECHELONS:
    orders.plot(times, trajectory.get_values(f'{echelon}.orders'), label=echelon)
orders.set_xlabel('weeks')
orders.set_ylabel('cases per week')
orders.set_title('The orders of every echelon')
orders.legend()
peaks.bar(ECHELONS, [trajectory.get_values(f'{echelon}.orders').max() for echelon in ECHELONS])
peaks.axhline(8.0, color='black', linestyle=':', label='customer demand after the step')
peaks.set_ylabel('peak orders, cases per week')
peaks.set_title('The amplification of orders upstream')
peaks.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the chain rests until demand steps up and amplifies orders upstream, and its
# rules and timing are constants of its interactions.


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


check_system(BeerGameSystem())

seeded = _run_seeded(BeerGameSystem().prepare().system_, 36.0, 0.5, BeerGameSystem())
for echelon in ECHELONS:
    assert np.allclose(seeded.get_values(f'{echelon}.orders')[:11], 4.0)
peaks = [seeded.get_values(f'{echelon}.orders').max() for echelon in ECHELONS]
assert all(upstream > downstream for downstream, upstream in pairwise(peaks))
assert peaks[-1] > 3 * peaks[0]

built = BeerGameSystem(theta=0.5).prepare().system_
params = built.get_params()
assert params['retailer_shipping__theta'] == params['wholesaler_expected__theta'] == 0.5
assert params['brewery__production_delay'] == 3.0
assert 'retailer__theta' not in params
flat = {'retailer_backlog__demand_step': 0.0, 'retailer_expected__demand_step': 0.0}
still = built.set_params(**flat).prepare().simulate(horizon=_horizon(20, 0.5))
assert np.allclose(still.get_values('customers.orders'), 4.0)
assert np.allclose(still.get_values('factory.orders'), 4.0)

built = BeerGameSystem().prepare().system_
params = built.get_params()
assert (params['timing__dispatch_time'], params['timing__mail_delay']) == (1.0, 2.0)
assert params['retailer_shipping__dispatch_time'] == params['customers__dispatch_time'] == 'timing.dispatch_time'
assert not any(name.endswith('__mail_delay') for name in params if not name.startswith('timing'))
slow = built.set_params(timing__mail_delay=4.0).prepare().simulate(horizon=_horizon(36, 0.5))
fast = BeerGameSystem().prepare().simulate(horizon=_horizon(36, 0.5))
assert slow.get_values('factory.orders').max() > fast.get_values('factory.orders').max()
