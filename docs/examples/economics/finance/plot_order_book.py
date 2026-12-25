"""
# Order book with imitation

Four hundred traders on a grid quote limit orders for one share, as fundamentalists who expect the price to return to
its value of 100 or as chartists who expect the last move to go on. The order book clears their orders, and the price
swings around the fundamental value while traders copy the strategy of more successful neighbours, so the share of
chartists falls.
"""

# %%
# Every step every trader forecasts the price with its strategy and a 2% noise, and bids its forecast for one share
# when it is above the last price or asks it when it is below. A matching law pairs the orders with the limit order
# book shared by the economics systems, with price-time priority, and every trade moves money and a share between the
# two traders. Then every trader may copy the strategy of a random neighbour whose wealth grew more. Half the traders
# start as chartists. The blueprint shows the price and the share of chartists.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy import stats

from shared.checks import check_system
from shared.economics.forecasting import heuristics
from shared.general.agents import ImitationInteraction
from shared.general.matching import MatchingInteraction
from shared.general.matching.types import Match
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, Pairing
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

LOWEST_PRICE = 0.01
HOLDINGS = ('money', 'shares')
OBSERVABLES = (
    Observable('chartists', group='traders', variable='strategy', kind='mean'),
    Observable('mean_wealth', group='traders', variable='wealth', kind='mean'),
    *(Observable(f'total_{name}', group='traders', variable=name, kind='sum') for name in HOLDINGS),
)
INVARIANTS = {f'total_{name}': 1e-6 for name in HOLDINGS}


class StockTraderView(AgentViewProtocol, Protocol):
    """Stock trader as the rules see it.

    It holds its strategy, holdings, order, wealth, and gain. The order is the limit prices `bid` and `ask` and the
    quantities `demand` and `supply`.
    """

    strategy: float
    money: float
    shares: float
    bid: float
    ask: float
    demand: float
    supply: float
    wealth: float
    gain: float


class StockTraderElement(Element):
    """Trader who forecasts the price, quotes a limit order, and imitates.

    It forecasts as a fundamentalist or a chartist, with the parameters of the forecast that the limit orders hold. A
    fundamentalist expects the price `p` to revert to the fundamental value `F`, `p + reversion (F - p)`, and a chartist
    expects the last change to go on, `p + extrapolation (p - p')`, both with a relative noise. The trader bids its
    expectation for one share when it is above the price and it can pay, and asks its expectation for one share when it
    is below and it holds one. After trading, an `ImitationInteraction` of rule `'better'` lets a trader whose wealth
    grew less than that of a random neighbour copy the neighbour's
    strategy.

    Args:
        label:
            The label of the agent or group.

        strategy:
            0 for a fundamentalist, 1 for a chartist.

        money:
            The money of the trader.

        shares:
            The shares of the trader.

        bid:
            The limit price of a buy order.

        ask:
            The limit price of a sell order.

        demand:
            The shares wanted in the step.

        supply:
            The shares offered in the step.

        wealth:
            The money plus the shares at the last price.

        gain:
            The change of the wealth in the last step.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'strategy', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        money: object = 1000.0,
        shares: object = 10.0,
        bid: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        ask: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        demand: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        supply: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        wealth: object = 0.0,
        gain: object = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.strategy = strategy
        self.money = money
        self.shares = shares
        self.bid = bid
        self.ask = ask
        self.demand = demand
        self.supply = supply
        self.wealth = wealth
        self.gain = gain


class LimitOrderInteraction(Interaction):
    """Limit orders of the traders of the order book.

    Every trader forecasts the price and quotes a limit order for one share. A fundamentalist expects the price to close
    the share `reversion` of its gap to the fundamental value, and a chartist expects the last change of the price to
    repeat by the share `extrapolation`, both with a relative normal noise of standard deviation `noise`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of traders.

        fundamental:
            The fundamental value of the share.

        reversion:
            The share of the gap to the fundamental value a fundamentalist expects to close.

        extrapolation:
            The share of the last change of the price a chartist expects to repeat.

        noise:
            The standard deviation of the relative noise of a forecast.

        phase:
            The phase the traders quote in.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        fundamental: Annotated[float, RealSet.open(0, oo)] = 100.0,
        reversion: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        extrapolation: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        phase: str = 'quote',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.fundamental = fundamental
        self.reversion = reversion
        self.extrapolation = extrapolation
        self.noise = noise
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the quote of every trader as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._quote, label=self.phase)]

    @staticmethod
    def _get_prices(system: SystemView, fundamental: float) -> tuple[float, float]:
        """Return the last two prices of the book, the fundamental value before the first.

        Args:
            system:
                The system view of the rule.

            fundamental:
                The fundamental value of the share.

        Returns:
            prices:
                The last price and the one before it.
        """
        history = system.get_history('book.price', 2)
        prices = [value for value in history if math.isfinite(value)] or [fundamental]
        return prices[-1], prices[0]

    def _quote(self, agent: StockTraderView, system: SystemView) -> None:
        """Forecast the price and quote a limit order for one share.

        Args:
            agent:
                The trader.

            system:
                The system.
        """
        fundamental = system.get_parameter('fundamental')
        price, previous = self._get_prices(system, fundamental)
        if agent.strategy:
            expected = heuristics.trend([previous, price], strength=system.get_parameter('extrapolation'))
        else:
            expected = heuristics.fundamental(
                [price],
                fundamental=fundamental,
                reversion=1 - system.get_parameter('reversion'),
            )
        noise = system.get_parameter('noise')
        expected = max(LOWEST_PRICE, expected * (1 + noise * system.random_state.normal()))
        buying = expected > price
        new_bid, new_ask = (expected, 0.0) if buying else (0.0, expected)
        agent.bid = new_bid
        agent.ask = new_ask
        agent.demand = float(buying and agent.money >= expected)
        agent.supply = float(not buying and agent.shares >= 1)


class AccountingInteraction(Interaction):
    """Accounts of the traders of the order book after every step of trade.

    Every trader values its money and shares at the last price, and its gain is the change of this wealth in the step.
    Before the first trade the price is the fundamental value, the parameter `fundamental` of the limit orders labelled
    `quotes`, which the accounts read as `quotes.fundamental`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of traders.

        phase:
            The phase the accounts run in.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str = 'account',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accounts of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context, update=self._account, label=self.phase)]

    def _account(self, system: SystemView) -> None:
        """Set the gain of every trader, and then its wealth at the last price.

        Args:
            system:
                The system view of the accounts.
        """
        traders = cast(list[StockTraderView], system.get_agents('target'))
        for trader in traders:
            trader.gain = self._get_gain(trader, system)
        for trader in traders:
            trader.wealth = self._get_wealth(trader, system)

    @staticmethod
    def _get_gain(agent: StockTraderView, system: SystemView) -> float:
        """Return the change of the wealth valued at the last price.

        It is zero before the first valuation.

        Args:
            agent:
                The trader.

            system:
                The system view of the accounting.

        Returns:
            gain:
                The change of the wealth in the step.
        """
        return AccountingInteraction._get_wealth(agent, system) - agent.wealth if agent.wealth else 0.0

    @staticmethod
    def _get_wealth(agent: StockTraderView, system: SystemView) -> float:
        """Return the money plus the shares valued at the last price.

        Args:
            agent:
                The trader.

            system:
                The system view of the accounting.

        Returns:
            wealth:
                The wealth of the trader.
        """
        price, _ = LimitOrderInteraction._get_prices(system, system.get_parameter('quotes.fundamental'))
        return agent.money + agent.shares * price


class BookInteraction(MatchingInteraction[SystemView]):
    """Limit order book that matches the orders of the traders.

    It reports the last traded price. The book is a matching of the traders with themselves, which binds the requesters'
    limit to their `bid` and the providers' to their `ask`, and every trade is two transfers, money from buyer to seller
    and shares from seller to buyer, so the total money and the total shares stay the same, which the default run checks
    as invariants. The book reports the last traded `price`, the previous price when nothing trades, and the traded
    `volume`.

    Args:
        label:
            The label of the book.

        requesters:
            The path of the group of buying traders.

        providers:
            The path of the group of selling traders.

        rule:
            The name of the algorithm that matches the orders, such as `'continuous'`, as in `MatchingInteraction`.

        rule_params:
            The settings of the rule, or `None` for its defaults.

        reserve:
            The states with the limit prices of the buyers and of the sellers.

        quantity:
            The states with the quantities the buyers want and the sellers offer.

        cap:
            The state of a buyer with the money it can spend.

        transfers:
            The states every trade moves, money paid by the buyer and shares delivered to it.

        phase:
            The phase the book clears in.

        on_match:
            A function of every trade, run after the transfers with the keyword arguments of `MatchingInteraction`, or
            `None`.

        opening:
            The price before the first trade.
    """

    _reports: ClassVar[tuple[str, ...]] = ('price', 'volume')

    def __init__(
        self,
        label: str,
        *,
        requesters: Role,
        providers: Role,
        rule: str | Pairing = 'random-search',
        rule_params: Mapping[str, object] | None = None,
        reserve: str | tuple[str, str] = ('bid', 'ask'),
        quantity: str | tuple[str, str] = ('demand', 'supply'),
        cap: str = 'money',
        transfers: Sequence[tuple[str, int]] = (('money', -1), ('shares', 1)),
        phase: str = 'trade',
        on_match: Callable[..., None] | None = None,
        opening: float = 100.0,
    ) -> None:
        super().__init__(
            label,
            requesters=requesters,
            providers=providers,
            rule=rule,
            rule_params=rule_params,
            reserve=reserve,
            quantity=quantity,
            cap=cap,
            transfers=transfers,
            phase=phase,
            on_match=on_match,
        )
        self.opening = opening

    def _report_matches(self, matches: list[Match], unmatched: float, system: SystemView) -> None:
        """Report the last traded price and the traded volume.

        When nothing trades, it reports the previous price.

        Args:
            matches:
                The trades of the clearing.

            unmatched:
                The quantity of both sides left after the clearing, which the book does not report.

            system:
                The system view of the book.
        """
        del unmatched
        last = system.get_history('price', 1)
        price = matches[-1][3] if matches else (float(last[-1]) if len(last) else self.opening)
        system.report('price', price)
        system.report('volume', sum(quantity for _, _, quantity, _ in matches))


class OrderBookSystem(BaseSystem):
    """A stock market of fundamentalists and chartists on a grid.

    They trade in a limit order book and imitate. Every step every trader forecasts the price, as a fundamentalist who
    expects it to revert to the fundamental value or as a chartist who expects the last change to go on, and quotes a
    limit order for one share at its forecast. The order book matches the orders with price-time priority, and every
    trade moves money and a share between the two traders. Then traders copy the strategy of a neighbour whose wealth
    grew more. Fundamentalists hold the price near the fundamental value, chartists amplify its swings, and imitation
    lets the share of chartists wander, so the returns come in bursts with fat tails.

    The two strategies are the fundamentalists and chartists of Lux and Marchesi (1999), and imitating a wealthier
    neighbour on the grid stands in for their switching between strategies. The order book is the order-driven market of
    Caiani et al. (2016, section 3.2.1). The traders of Caiani's chapter 3, noise traders who follow gurus of an
    evolving network, are a different model. The system has the group `traders` and the book `book`, whose reporters are
    `book.price` and `book.volume`, and the imitation `imitation` of the strategies of more successful neighbours.

    Args:
        shape:
            The number of columns and rows of the grid, with one trader per cell.

        chartists:
            The initial share of chartists.

        fundamental:
            The fundamental value of the share.

        reversion:
            The share of the gap to the fundamental value a fundamentalist expects to close.

        extrapolation:
            The share of the last change of the price a chartist expects to repeat.

        noise:
            The standard deviation of the relative noise of a forecast.

        imitation:
            The probability that a trader looks at a neighbour in a step.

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
        - Lux and Marchesi 1999
        - Caiani et al. 2016 §3.2.1
    """

    _topics = ('stock market', 'agents', 'order book', 'imitation', 'fundamentalists', 'chartists')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        chartists: float = 0.3,
        fundamental: float = 100.0,
        reversion: float = 0.2,
        extrapolation: float = 1.0,
        noise: float = 0.02,
        imitation: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = INVARIANTS,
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
        self.shape = shape
        self.chartists = chartists
        self.fundamental = fundamental
        self.reversion = reversion
        self.extrapolation = extrapolation
        self.noise = noise
        self.imitation = imitation

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        space = LatticeSpace(tuple(self.shape), boundary='periodic', metric='manhattan')
        x, y = np.array(cells).T
        traders = StockTraderElement(
            'traders',
            strategy=(rng.random(len(cells)) < self.chartists).astype(float),
            money=10 * self.fundamental,
            shares=10.0,
            wealth=20 * self.fundamental,
            values={'x': x, 'y': y},
            n_members=len(cells),
            space=space,
        )
        return System(
            self.label,
            elements=[traders],
            interactions=[
                LimitOrderInteraction(
                    'quotes',
                    target='traders',
                    fundamental=self.fundamental,
                    reversion=self.reversion,
                    extrapolation=self.extrapolation,
                    noise=self.noise,
                ),
                BookInteraction(
                    'book',
                    requesters='traders',
                    providers='traders',
                    rule='continuous',
                    opening=self.fundamental,
                ),
                AccountingInteraction('accounts', target='traders'),
                ImitationInteraction(
                    'imitation',
                    target='traders',
                    state='strategy',
                    payoff='gain',
                    rule='better',
                    schedule='synchronous',
                    probability=self.imitation,
                    phase='imitation',
                ),
            ],
            space=space,
            solver=MesaSolver(
                phases={
                    'quote': {'laws': ['quote']},
                    'trade': {'laws': ['trade']},
                    'account': {'laws': ['account']},
                    'imitation': {'laws': ['imitation'], 'activation': 'synchronous'},
                },
            ),
        )


SYSTEM = 'order_book'
STEPS = 150

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/reporters/book.price', name='price', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(origin='/chartists', name='share of chartists', axis_x=rrb.TimeAxis(view_range=whole_run)),
        row_shares=[2, 1],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = OrderBookSystem(chartists=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Chartists make the market volatile
# ----------------------------------
# Fundamentalists pull the price back toward the fundamental value, while chartists extrapolate its moves (Lux and
# Marchesi 1999). Without imitation, the standard deviation of the log returns should grow with the share of
# chartists, and the price should wander further from 100. Since fundamentalists buy low and sell high, they earn more,
# and imitation should drive the share of chartists down over the run.

shares = (0.0, 0.25, 0.5, 0.75)
volatility, deviation = [], []
for share in shares:
    run = OrderBookSystem(chartists=share, imitation=0.0, random_state=0).prepare().simulate(horizon=STEPS)
    prices = run.get_values('book.price')[1:]
    volatility.append(np.diff(np.log(prices)).std())
    deviation.append(np.abs(np.log(prices / 100)).mean())
fig, (returns, chartists) = plt.subplots(1, 2, figsize=(11, 4))
returns.plot(shares, volatility, marker='o', label='standard deviation of log returns')
returns.plot(shares, deviation, marker='s', label='mean distance of log price from log 100')
returns.set_xlabel('share of chartists, without imitation')
returns.set_ylabel('size')
returns.set_title('Chartists amplify the swings of the price')
returns.legend()
chartists.plot(trajectory.times, trajectory.get_values('chartists'))
chartists.set_xlabel('step')
chartists.set_ylabel('share of chartists')
chartists.set_title('Imitation favours fundamentalists')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. Chartists raise the volatility while trades conserve money and shares, imitation
# drives out chartists, the quotes hold the forecast parameters, and the system checks its totals.


check_system(OrderBookSystem(chartists=0.5, random_state=0))

assert OrderBookSystem(random_state=0).invariants == {'total_money': 1e-6, 'total_shares': 1e-6}

returns = {}
for share in (0.0, 0.5):
    book = OrderBookSystem(chartists=share, imitation=0.0, random_state=0).prepare().simulate(horizon=150)
    returns[share] = np.diff(np.log(book.get_values('book.price')[1:]))
    holdings = book.get_agents('traders', 150).values
    assert math.isclose(holdings['money'].sum(), 400 * 1000.0, rel_tol=1e-6)
    assert math.isclose(holdings['shares'].sum(), 400 * 10.0, rel_tol=1e-6)
assert returns[0.5].std() > 1.5 * returns[0.0].std()
assert abs(stats.trim_mean(returns[0.0], 0.1)) < 0.01

imitating = OrderBookSystem(chartists=0.5, random_state=0).prepare().simulate(horizon=150)
assert imitating.get_values('chartists')[-1] < 0.6 * imitating.get_values('chartists')[0]

built = OrderBookSystem(shape=(6, 6), chartists=0.0, imitation=0.0, random_state=0).prepare().system_
assert built.get_params()['quotes__reversion'] == 0.2
built.set_params(quotes__fundamental=150.0, quotes__noise=0.0)
asks = built.prepare().simulate(horizon=1).get_agents('traders', 1).values['ask']
assert np.allclose(asks, 150.0, rtol=1e-6, atol=1e-12)
