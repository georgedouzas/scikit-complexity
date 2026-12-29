"""
# Shops and digital markets

Sixteen shops on a grid sell to a shopper on every cell. When everyone shops online, distance no longer shelters a
shop, the cheapest one takes every shopper, and within a few steps all but two of the sixteen shops close, while
shops that compete in person for nearby shoppers mostly survive.
"""

# %%
# Every step every shopper wants one unit and buys it from the shop of the lowest price plus travel cost, where the
# travel cost is one per cell in person and zero online. Shops search for the price of the largest profit by trial and
# error, pay a fixed cost of 20 every step, and close when their money runs out. In this run everyone shops online.
# The blueprint shows the number of open shops and, beside it, the shops on the grid coloured by price.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, SupportsFloat, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import SR, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.policy import PolicyRuleInteraction
from shared.general.agents import BirthDeathInteraction
from shared.general.matching import MatchingInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, sign
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

STEPPINGS = ('multiplicative', 'additive')
SCHEDULES = (None, 'synchronous', 'sequential', 'random-sequential', 'member')


class PriceAdjustmentInteraction(Interaction):
    """Price adjustment of a state of discrete time by the sign of a signal, kept within bounds.

    Economics names it a price adjustment by trial and error, as a shop that raises its price while demand exceeds its
    supply and lowers it otherwise. With the stepping `'multiplicative'` the next value of the state `x` is
    `x (1 + step sign(signal))`, and with the stepping `'additive'` it is `x + step sign(signal)`, so the state rises
    while the signal is positive, falls while it is negative, and stays while it is zero, by trial and error rather
    than by the size of the signal. The next value is then limited to `[lower, upper]`.

    Without a `schedule` it sets an update law, and the signal, the step, and the bounds are numbers or functions of the
    namespace, where `namespace.target` holds the states and constants of the target. With a `schedule` it sets one
    rule that walks the agents of the target in that order, and they are numbers or functions `f(agent, system)` that
    return numbers. Under the schedule `'synchronous'` every agent steps from the values at the start of the rule,
    under `'sequential'` or `'random-sequential'` one after the other, in their order or in a new random order, and
    under `'member'` each in its own activation.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state steps.

        state:
            The name of the state of the target.

        signal:
            The function of the signal whose sign sets the direction of the step.

        step:
            The size of the step, relative with the stepping `'multiplicative'`, a number or a function.

        stepping:
            `'multiplicative'` or `'additive'`.

        lower:
            The lowest next value, a number or a function, or `None` for none.

        upper:
            The highest next value, a number or a function, or `None` for none.

        phase:
            The phase of the step the rule of a schedule runs in, or `''` for the default phase.

        schedule:
            The order in which a rule walks the agents, `'synchronous'`, `'sequential'`, `'random-sequential'`, or
            `'member'`, or `None` for an update law of the state of the target.

    Raises:
        ValidationError:
            The stepping or the schedule is unknown, or the signal is not callable, raised by `prepare`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str,
        signal: Callable[..., object],
        step: float | Callable[..., object] = 0.1,
        stepping: str = 'multiplicative',
        lower: float | Callable[..., object] | None = None,
        upper: float | Callable[..., object] | None = None,
        phase: str = '',
        schedule: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.signal = signal
        self.step = step
        self.stepping = stepping
        self.lower = lower
        self.upper = upper
        self.phase = phase
        self.schedule = schedule

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The stepping or the schedule is unknown, or the signal is not callable.
        """
        super()._check()
        if self.schedule not in SCHEDULES:
            error_msg = f'The schedule of {self.label!r} is {self.schedule!r}. Use one of {SCHEDULES}.'
            raise ValidationError(error_msg)
        if self.stepping not in STEPPINGS:
            error_msg = f'The stepping of {self.label!r} is {self.stepping!r}. Use one of {", ".join(STEPPINGS)}.'
            raise ValidationError(error_msg)
        if not callable(self.signal):
            error_msg = f'The signal of {self.label!r} must be callable, but it is {self.signal!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of the state, or the rule of the agents, as the laws.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        if self.schedule == 'member':
            self.laws_: list[DynamicLaw] = [
                DynamicLaw(target=context.get_value(self.target), update=self._step_member, label=self.phase),
            ]
        elif self.schedule is not None:
            self.laws_ = [DynamicLaw(target=context, update=self._step_agents, label=self.phase)]
        else:
            self.laws_ = [
                DynamicLaw(target=getattr(context.get_value(self.target), self.state), update=self._get_next(context)),
            ]

    def _read(self, item: float | Callable[..., object] | None, *arguments: object) -> object:
        """Return a number, the value of a function at the arguments, or `None`."""
        return item(*arguments) if callable(item) else item

    def _get_number(
        self,
        item: float | Callable[..., object] | None,
        agent: AgentViewProtocol,
        system: SystemViewProtocol,
    ) -> float | None:
        """Return a number or the value of a function of an agent as a number, or `None`."""
        found = self._read(item, agent, system)
        if found is None:
            return None
        if not isinstance(found, SupportsFloat):
            error_msg = f'A function of {self.label!r} returns {found!r} for an agent. Return a number.'
            raise ValidationError(error_msg)
        return float(found)

    def _get_agent_next(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the next value of the state of an agent."""
        direction = float(np.sign(self._get_number(self.signal, agent, system) or 0.0))
        step = self._get_number(self.step, agent, system) or 0.0
        current = float(getattr(agent, self.state))
        value = current + step * direction if self.stepping == 'additive' else current * (1 + step * direction)
        lower, upper = self._get_number(self.lower, agent, system), self._get_number(self.upper, agent, system)
        if upper is not None:
            value = min(upper, value)
        if lower is not None:
            value = max(lower, value)
        return value

    def _step_member(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Step the state of one agent, in its own activation."""
        if agent.alive:
            setattr(agent, self.state, self._get_agent_next(agent, system))

    def _step_agents(self, system: SystemViewProtocol) -> None:
        """Step the state of every agent by the schedule.

        Args:
            system:
                The system view of the adjustment.
        """
        agents = list(system.get_agents('target'))
        if self.schedule == 'synchronous':
            values = [self._get_agent_next(agent, system) for agent in agents]
            for agent, value in zip(agents, values, strict=True):
                setattr(agent, self.state, value)
            return
        order = (
            system.random_state.permutation(len(agents)) if self.schedule == 'random-sequential' else range(len(agents))
        )
        for index in order:
            self._step_member(agents[int(index)], system)

    def _get_next(self, namespace: SimpleNamespace) -> object:
        """Return the next value of the state of the update law."""
        value = SR(getattr(namespace.get_value(self.target), self.state))
        direction = sign(self._read(self.signal, namespace))
        step = SR(self._read(self.step, namespace))
        stepped = value + step * direction if self.stepping == 'additive' else value * (1 + step * direction)
        return clip(stepped, self._read(self.lower, namespace), self._read(self.upper, namespace))


@runtime_checkable
class ResidentView(AgentViewProtocol, Protocol):
    """Shopper as the rules see it.

    It holds its `bid`, `demand`, `money`, and `travel`.
    """

    bid: float
    demand: float
    money: float
    travel: float


@runtime_checkable
class StoreView(AgentViewProtocol, Protocol):
    """Shop as the rules see it.

    The states are the `price`, the `ask` of the step, the `supply` left, the `sales`, the `money`, the `profit`, and
    the `direction` of the last change of the price.
    """

    price: float
    ask: float
    supply: float
    sales: float
    money: float
    profit: float
    direction: float


class ResidentElement(Element):
    """Shopper who wants one unit a step.

    It shops in person, paying for travel, or online, where distance is free.

    Args:
        label:
            The label of the agent or group.

        bid:
            The highest price the shopper pays.

        demand:
            The units still wanted in the step.

        money:
            The money of the shopper.

        travel:
            The travel cost per cell of the current step, zero online.

        states:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'travel', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        bid: Annotated[object, RealSet.closed_open(0, oo)] = 20.0,
        demand: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        money: object = 1000.0,
        travel: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        states: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, space=space)
        self.n_members = n_members
        self.bid = bid
        self.demand = demand
        self.money = money
        self.travel = travel

    @staticmethod
    def get_preference(shopper: object, shop: object) -> float:
        """Return the preference of a shopper for a shop.

        It is the opposite of the delivered price. The delivered price is the shop's ask plus the shopper's travel cost
        per cell times the distance to the shop.

        Args:
            shopper:
                The shopper.

            shop:
                The shop.

        Returns:
            preference:
                The opposite of the delivered price, higher for a preferred shop.
        """
        if not isinstance(shopper, ResidentView) or not isinstance(shop, StoreView):
            return -math.inf
        return -(shop.ask + shopper.travel * shopper.get_distance_to(shop))


class StoreElement(Element):
    """Shop that offers its capacity at its price.

    It searches for the price of the largest profit, and may close. The shop searches for its price by trial and error:
    it moves the price by a step in the same direction as long as its profit grows, and turns back when the profit
    falls, never below the unit cost. It pays the unit cost of every unit sold and the fixed cost every step, and closes
    when its money runs out. The interactions of `ShopsSystem` hold the capacity, the costs, and the step.

    Args:
        label:
            The label of the agent or group.

        price:
            The price of a unit.

        ask:
            The price offered in the current step.

        supply:
            The units still offered in the step.

        sales:
            The units sold in the last step.

        money:
            The money of the shop.

        profit:
            The profit of the last step.

        direction:
            The direction of the last change of the price, 1 up or -1 down.

        states:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'price'})

    def __init__(
        self,
        label: str,
        *,
        price: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        ask: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        supply: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        sales: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        money: object = 100.0,
        profit: object = 0.0,
        direction: object = 1.0,
        states: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, space=space)
        self.n_members = n_members
        self.price = price
        self.ask = ask
        self.supply = supply
        self.sales = sales
        self.money = money
        self.profit = profit
        self.direction = direction

    @staticmethod
    def record_sale(*, provider: object, quantity: float, **kwargs: object) -> None:
        """Count the units of a purchase in the sales of the shop.

        Args:
            provider:
                The shop a shopper buys from.

            quantity:
                The units of the purchase.

            **kwargs:
                The other arguments of the match, which the count does not read.
        """
        del kwargs
        if isinstance(provider, StoreView):
            provider.sales += quantity


def _get_largest_share(sales: object) -> float:
    """Return the share of the sales of the shop that sells the most."""
    values = np.asarray(sales, dtype=float)
    return float(values.max() / values.sum()) if values.size and values.sum() > 0 else 0.0


OBSERVABLES = (
    Observable('open_shops', group='shops', variable='price', kind='count'),
    Observable('mean_price', group='shops', variable='price', kind='mean'),
    Observable('concentration', group='shops', variable='sales', kind=_get_largest_share),
)


class ShopsSystem(BaseSystem):
    """Shops on a grid that compete for the shoppers on every cell.

    The shoppers buy in person or in a digital market. Every step every shopper wants one unit and shops online with
    probability `online`, and in person otherwise, when it pays a travel cost for the distance to the shop. The shoppers
    choose in random order the shops they prefer by price plus travel cost, within the shops' capacities, a greedy
    matching that pays the shop's ask for a unit. Shops search for the price of the largest profit by trial and error,
    pay a fixed cost every step, and close when their money runs out. Distance gives every shop a local market, so many
    shops survive with high prices. In the digital market the cheapest shop takes every shopper, the others undercut it,
    prices fall toward the unit cost, and most shops close (Hamill and Gilbert 2016 sec. 6.3-6.4).

    The system has the groups `shoppers` and `shops` and the market `shopping`, whose reporters are the
    `shopping.value`, `shopping.volume`, and `shopping.unmatched` of the purchases.

    Args:
        n_shops:
            The initial number of shops.

        shape:
            The number of columns and rows of the grid, with one shopper per cell.

        online:
            The probability that a shopper shops online in a step.

        distance_cost:
            The travel cost per cell of shopping in person.

        capacity:
            The units every shop can sell in a step.

        fixed_cost:
            The cost of running a shop for a step.

        unit_cost:
            The cost of a unit sold, the lowest price of a shop.

        adjustment:
            The relative change of the price of a shop in a step.

        value:
            The highest price a shopper pays.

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
        - Hamill and Gilbert 2016 sec. 6.3-6.4
    """

    _topics = ('market', 'agents', 'retail', 'digital market', 'grid')

    def __init__(
        self,
        *,
        n_shops: int = 16,
        shape: Sequence[int] = (20, 20),
        online: float = 0.0,
        distance_cost: float = 1.0,
        capacity: float = 1000.0,
        fixed_cost: float = 20.0,
        unit_cost: float = 1.0,
        adjustment: float = 0.05,
        value: float = 20.0,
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
        self.n_shops = n_shops
        self.shape = shape
        self.online = online
        self.distance_cost = distance_cost
        self.capacity = capacity
        self.fixed_cost = fixed_cost
        self.unit_cost = unit_cost
        self.adjustment = adjustment
        self.value = value

    def _check(self) -> None:
        """Raise an error for a probability, a capacity, or a cost the system cannot take.

        Raises:
            ValidationError:
                The probability `online` lies outside `[0, 1]`, the capacity is not positive, or a cost or the
                adjustment is negative, named in the message.
        """
        super()._check()
        if not 0 <= self.online <= 1:
            error_msg = f'The online of the system {self.label!r} must lie in [0, 1], not {self.online!r}.'
            raise ValidationError(error_msg)
        if self.capacity <= 0:
            error_msg = f'The capacity of the system {self.label!r} must be positive, not {self.capacity!r}.'
            raise ValidationError(error_msg)
        costs = (
            ('distance_cost', self.distance_cost),
            ('fixed_cost', self.fixed_cost),
            ('unit_cost', self.unit_cost),
            ('adjustment', self.adjustment),
        )
        for name, value in costs:
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _open(system: SystemView) -> None:
        """Open the market, where every shopper wants one unit and every shop offers its capacity.

        A shopper shops online, at no travel cost, with the probability `online`, and in person otherwise.
        """
        shoppers = cast(list[ResidentView], system.get_agents('shoppers'))
        for shopper in shoppers:
            shopper.demand = 1.0
        online, distance_cost = system.get_constant('online'), system.get_constant('distance_cost')
        for shopper in shoppers:
            shopper.travel = 0.0 if system.random_state.random() < online else distance_cost
        shops = cast(list[StoreView], system.get_agents('shops'))
        for shop in shops:
            shop.supply = system.get_constant('capacity')
        for shop in shops:
            shop.ask = float(shop.price)
        for shop in shops:
            shop.sales = 0.0

    @staticmethod
    def _get_unit_cost(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the unit cost of the settlement, the lowest price of a shop."""
        del agent
        return system.get_constant('settlement.unit_cost')

    @staticmethod
    def _settle(system: SystemView) -> None:
        """Settle the accounts of every shop.

        A shop turns its price back when its profit falls, records the profit, and pays its costs. The pricing then
        steps the price by the sign of the direction.
        """
        shops = cast(list[StoreView], system.get_agents('shops'))
        unit_cost, fixed_cost = system.get_constant('unit_cost'), system.get_constant('fixed_cost')
        profits = [shop.sales * (shop.ask - unit_cost) - fixed_cost for shop in shops]
        for shop, profit in zip(shops, profits, strict=True):
            shop.direction = float(-shop.direction if profit < shop.profit else shop.direction)
        for shop, profit in zip(shops, profits, strict=True):
            shop.profit = float(profit)
        for shop in shops:
            shop.money = float(shop.money - shop.sales * unit_cost - fixed_cost)

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        rng = check_random_state(self.random_state)
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        places = rng.choice(len(cells), size=min(self.n_shops, len(cells)), replace=False)
        space = LatticeSpace(tuple(self.shape), boundary='fixed', metric='chebyshev')
        xs, ys = np.array(cells).T
        shoppers = ResidentElement(
            'shoppers',
            bid=self.value,
            states={'x': xs, 'y': ys},
            n_members=len(cells),
            space=space,
        )
        stores = StoreElement(
            'shops',
            price=rng.uniform(0.25 * self.value, 0.75 * self.value, len(places)),
            states={'x': xs[places], 'y': ys[places]},
            n_members=len(places),
            space=space,
        )
        plan = [
            Interaction(
                'opening',
                roles={'shoppers': 'shoppers', 'shops': 'shops'},
                constants={'online': self.online, 'distance_cost': self.distance_cost, 'capacity': self.capacity},
                laws=lambda s: [DynamicLaw(target=s, update=ShopsSystem._open, label='market')],
            ),
        ]
        settlement = [
            Interaction(
                'settlement',
                roles={'shops': 'shops'},
                constants={'unit_cost': self.unit_cost, 'fixed_cost': self.fixed_cost},
                laws=lambda s: [DynamicLaw(target=s, update=ShopsSystem._settle, label='accounts')],
            ),
            PriceAdjustmentInteraction(
                'settlement_price',
                target='shops',
                state='price',
                signal=lambda agent, system: agent.direction,
                step=self.adjustment,
                lower=ShopsSystem._get_unit_cost,
                schedule='synchronous',
                phase='accounts',
            ),
            BirthDeathInteraction(
                'closure',
                target='shops',
                death=lambda agent, system: agent.money < 0,
                phase='accounts',
            ),
        ]
        shopping = MatchingInteraction[SystemView](
            'shopping',
            requesters='shoppers',
            providers='shops',
            rule='partner',
            rule_params={'choice': 'score', 'score': ResidentElement.get_preference, 'value': 'provider'},
            reserve=('bid', 'ask'),
            quantity=('demand', 'supply'),
            transfers=(('money', -1),),
            phase='market',
            on_match=StoreElement.record_sale,
        )
        return System(
            self.label,
            components=[shoppers, stores, *plan, shopping, *settlement],
            space=space,
            solver=MesaSolver(phases={'market': {'laws': ['market']}, 'accounts': {'laws': ['accounts']}}),
        )


SYSTEM = 'shops'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
open_shops = rrb.TimeSeriesView(origin='/open_shops', name='open shops', axis_x=rrb.TimeAxis(view_range=whole_run))
town = rrb.Spatial2DView(
    origin='/',
    contents=['/shoppers/**', '/shops/**'],
    name='town',
    overrides={
        'shoppers': rr.Points2D.from_fields(colors=[90, 90, 90], radii=0.2).visualizer(),
        'shops': rr.Points2D.from_fields(radii=0.6).visualizer(),
    },
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(open_shops, town, column_shares=[3, 2]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = ShopsSystem(online=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(horizon=100, observers=[observer])

# %%
# Distance protects shops
# -----------------------
# Hamill and Gilbert (2016 sec. 6.3-6.4) contrast local shops, each with a market of the shoppers nearby, with a digital
# market where location does not matter. With more shoppers online fewer shops should survive and the largest shop
# should take a larger share of the sales. The price should fall in the digital market, where shops undercut each
# other, and stay high where travel costs give every shop a small monopoly.

shares = np.linspace(0.0, 1.0, 5)
survivors, leaders, prices = [], [], []
for share in shares:
    system = ShopsSystem(online=share, random_state=0)
    run = system.prepare().simulate(horizon=100)
    survivors.append(run.get_values('open_shops')[-1])
    leaders.append(run.get_values('concentration')[-1])
    prices.append(run.get_values('mean_price')[50:].mean())
fig, (count, leader, price) = plt.subplots(1, 3, figsize=(13, 4))
count.plot(shares, survivors, marker='o')
count.set_xlabel('share of shoppers online')
count.set_ylabel('open shops after 100 steps')
count.set_title('Online shopping closes shops')
leader.plot(shares, leaders, marker='o', color='C1')
leader.set_xlabel('share of shoppers online')
leader.set_ylabel('share of sales of the largest shop')
leader.set_title('One shop takes the market')
price.plot(shares, prices, marker='o', color='C2')
price.set_xlabel('share of shoppers online')
price.set_ylabel('mean price over the last 50 steps')
price.set_title('Competition online lowers prices')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, online shopping leaves fewer shops, a larger leader, and lower prices, a
# central bank of a policy rule raises its rate only above its target, and the price adjustment steps within bounds.

check_system(ShopsSystem(online=1.0, random_state=0))

# The sweep above ran the local market (share 0) and the digital one (share 1) with the seed of the former test.
assert survivors[-1] < survivors[0]
assert leaders[-1] > 2 * leaders[0]
assert prices[-1] < prices[0]


class _ShopElement(Element):
    """Shop with a price and the drift of its price."""

    def __init__(self, label: str, *, price: float = 1.0, drift: float = 0.03, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.price = price
        self.drift = drift


class _InflationInteraction(Interaction):
    """Pricing of shops whose price grows by a drift and noise, slowed by the interest rate."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context=None):
        """Set the pricing of every shop as its rule."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(self.target), update=self.inflate)]

    def inflate(self, agent, system):
        """Raise the price."""
        agent.price *= 1 + agent.drift + system.random_state.normal(0, 0.02) - system.constants['bank.rate']


class _CentralBankInteraction(PolicyRuleInteraction):
    """Central bank that raises its rate whenever inflation of the price level exceeds the target."""

    _reports: ClassVar[tuple[str, ...]] = ('inflation',)

    def __init__(self, label: str, *, phase: str = '', rate: float = 0.0, target: float = 0.02) -> None:
        super().__init__(label, phase=phase)
        self.rate = rate
        self.target = target

    def _act(self, system):
        """Measure inflation and raise the rate above the target."""
        level = system.get_observable('price_level')
        inflation = level / system.storage.get('level', 1.0) - 1
        system.storage['level'] = level
        system.report('inflation', inflation)
        if inflation > system.get_constant('target'):
            system.set_constant('rate', system.get_constant('rate') + 0.005)


class _QuoteElement(Element):
    """Holder of a quote `x` and a goal `goal`."""

    def __init__(
        self,
        label: str,
        *,
        x: object = 1.0,
        goal: object = 2.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x
        self.goal = goal


def _adjusted(element, adjustment, until):
    """Return the trajectory of an element whose quote a price adjustment steps."""
    return System(components=[element, adjustment], random_state=0).prepare().simulate(horizon=until)


def _crowded(agent, system):
    """Return a signal that is positive while the quotes of the group sum to less than 2.5."""
    return 2.5 - sum(other.x for other in system.get_agents('target'))


banked = System(
    components=[
        _ShopElement('shops', n_members=20),
        _InflationInteraction('pricing', target='shops'),
        _CentralBankInteraction('bank', phase='policy'),
    ],
    solver=MesaSolver(phases={'policy': {'laws': ['policy']}}),
)
level = [Observable('price_level', group='shops', variable='price')]
inflated = banked.set_params(random_state=0, observables=level).prepare().simulate(horizon=40)
rate, inflation = inflated.get_values('bank.rate'), inflated.get_values('bank.inflation')
changed = np.diff(rate) != 0
assert changed.any()
assert not changed.all()
np.testing.assert_array_equal(changed, inflation[1:] > 0.02)
assert np.isnan(inflation[0])

search = PriceAdjustmentInteraction(
    'search',
    target='quote',
    state='x',
    signal=lambda s: s.target.goal - s.target.x,
    step=0.5,
    upper=2.0,
)
assert _adjusted(_QuoteElement('quote'), search, 3).get_values('quote.x').tolist() == [1.0, 1.5, 2.0, 2.0]

search = PriceAdjustmentInteraction(
    'search',
    target='quote',
    state='x',
    signal=lambda s: s.target.goal - s.target.x,
    step=0.5,
    stepping='additive',
)
assert _adjusted(_QuoteElement('quote', x=3.0), search, 3).get_values('quote.x').tolist() == [3.0, 2.5, 2.0, 2.0]

search = PriceAdjustmentInteraction(
    'search',
    target='quotes',
    state='x',
    signal=lambda agent, system: agent.goal - agent.x,
    step=lambda agent, system: 0.5,
    lower=lambda agent, system: 0.8,
    schedule='synchronous',
)
stepped = _adjusted(_QuoteElement('quotes', x=[1.0, 4.0], goal=[0.0, 8.0], n_members=2), search, 2)
assert np.allclose(stepped.get_agents('quotes', 1).values['x'], [0.8, 6.0], rtol=1e-6, atol=1e-12)
assert np.allclose(stepped.get_agents('quotes', 2).values['x'], [0.8, 9.0], rtol=1e-6, atol=1e-12)

for schedule, expected in [('synchronous', [2.0, 2.0]), ('sequential', [2.0, 0.0]), ('member', [0.0, 2.0])]:
    search = PriceAdjustmentInteraction(
        'search',
        target='quotes',
        state='x',
        signal=_crowded,
        step=1.0,
        stepping='additive',
        schedule=schedule,
    )
    values = _adjusted(_QuoteElement('quotes', x=[1.0, 1.0], n_members=2), search, 1).get_agents('quotes', 1)
    values = values.values['x'].tolist()
    assert sorted(values) == sorted(expected)
    if schedule == 'sequential':
        assert values == expected

for arguments in [{'stepping': 'power'}, {'signal': 1.0}, {'schedule': 'parallel'}]:
    settings = {'signal': lambda s: 1, **arguments}
    with expect_error(ValidationError):
        PriceAdjustmentInteraction('search', target='quote', state='x', **settings).prepare()
