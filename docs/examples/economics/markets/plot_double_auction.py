"""
# Double auction

Zero-intelligence traders quote random prices, yet a double auction with a budget constraint gives them nearly all of
the competitive surplus: the efficiency of every trading period stays above 90%. Without the constraint, traders make
losing trades and the efficiency drops.
"""

# %%
# Fifty buyers value one unit each and fifty sellers can each produce one unit at a cost. Every step is a trading
# period of 20 rounds: each trader that has not traded yet quotes a random price, below its value or above its cost,
# and a limit order book with price-time priority matches the quotes. A ledger then reports the realised surplus as a
# share of the maximum one, and every trader gets a new unit. The blueprint shows the efficiency of every period.

import typing
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.policy import PolicyRuleInteraction
from shared.general.matching import MatchingInteraction
from shared.general.matching.types import Match
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, Pairing, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import AgentView, BaseSolver, MesaSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state

PROTOCOLS = ('order_book', 'call_auction')


@runtime_checkable
class ZeroIntelligenceBuyerView(AgentViewProtocol, Protocol):
    """Zero-intelligence buyer as the rules see it.

    It reads its `bid`, `demand`, and `profit`.
    """

    bid: float
    demand: float
    profit: float


class ZeroIntelligenceBuyerElement(Element):
    """Buyer of one unit per trading period who bids a random price.

    Under the budget constraint, the bid is below its value. In every round of a trading period, a buyer that has not
    bought yet bids a price drawn uniformly from 0 to its value, or to the price ceiling without the constraint, the
    zero-intelligence traders of Gode and Sunder (1993). The quotes hold the value of every buyer, the ceiling, and
    the constraint.

    Args:
        label:
            The label of the agent or group.

        bid:
            The current bid.

        demand:
            The number of units still wanted in the trading period.

        profit:
            The accumulated surplus of the buyer's trades.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        bid: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        demand: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        profit: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.bid = bid
        self.demand = demand
        self.profit = profit


@runtime_checkable
class ZeroIntelligenceSellerView(AgentViewProtocol, Protocol):
    """Zero-intelligence seller as the rules see it.

    It reads its `ask`, `supply`, and `profit`.
    """

    ask: float
    supply: float
    profit: float


class ZeroIntelligenceSellerElement(Element):
    """Seller of one unit per trading period who asks a random price.

    Under the budget constraint, the ask is above its cost. In every round of a trading period, a seller that has not
    sold yet asks a price drawn uniformly from its cost, or from 0 without the constraint, to the price ceiling. The
    quotes hold the cost of every seller, the ceiling, and the constraint.

    Args:
        label:
            The label of the agent or group.

        ask:
            The current ask.

        supply:
            The number of units still offered in the trading period.

        profit:
            The accumulated surplus of the seller's trades.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        ask: Annotated[object, RealSet.closed_open(0, oo)] = 200.0,
        supply: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        profit: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.ask = ask
        self.supply = supply
        self.profit = profit


def maximum_surplus(values: np.ndarray, costs: np.ndarray) -> float:
    """Return the largest total surplus of single units.

    It is the competitive surplus of the supply and demand schedules.

    Args:
        values:
            The value of a unit to every buyer.

        costs:
            The cost of a unit to every seller.

    Returns:
        surplus:
            The sum of the positive differences between the highest values and the lowest costs.
    """
    demand, supply = np.sort(values)[::-1], np.sort(costs)
    size = min(len(demand), len(supply))
    return float(np.maximum(demand[:size] - supply[:size], 0).sum())


class QuotingInteraction(Interaction):
    """Quotes of the zero-intelligence traders in every round.

    Every buyer bids a price drawn uniformly from 0 to its value and every seller asks a price drawn uniformly from its
    cost to the price ceiling. Without the budget constraint, the bid goes up to the ceiling and the ask starts from 0.

    Args:
        label:
            The label of the quotes.

        buyers:
            The path of the group of buyers.

        sellers:
            The path of the group of sellers.

        ceiling:
            The highest price of the market.

        constrained:
            One when the traders never bid above their value or ask below their cost, zero otherwise.

        phase:
            The phase the traders quote in.

        value:
            The value of the unit to every buyer, its redemption value.

        cost:
            The cost of the unit to every seller.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        buyers: Role,
        sellers: Role,
        ceiling: Annotated[float, RealSet.open(0, oo)] = 200.0,
        constrained: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        phase: str | None = 'trade',
        value: Annotated[npt.ArrayLike, PerMember('buyers'), RealSet.closed_open(0, oo)] = 100.0,
        cost: Annotated[npt.ArrayLike, PerMember('sellers'), RealSet.closed_open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label)
        self.buyers = buyers
        self.sellers = sellers
        self.ceiling = ceiling
        self.constrained = constrained
        self.phase = phase
        self.value = value
        self.cost = cost

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the quotes of every round as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._quote, phase=self.phase)]

    def _quote(self, system: SystemView) -> None:
        """Draw the bid of every buyer and then the ask of every seller.

        Args:
            system:
                The system view of the quotes.
        """
        ceiling, constrained = system.get_parameter('ceiling'), system.get_parameter('constrained')
        for buyer in cast(list[ZeroIntelligenceBuyerView], system.get_agents('buyers')):
            top = system.get_parameter('value', buyer) if constrained else ceiling
            buyer.bid = float(system.random_state.uniform(0.0, top))
        for seller in cast(list[ZeroIntelligenceSellerView], system.get_agents('sellers')):
            bottom = system.get_parameter('cost', seller) if constrained else 0.0
            seller.ask = float(system.random_state.uniform(bottom, max(bottom, ceiling)))


class AuctionLedgerInteraction(PolicyRuleInteraction[SystemView]):
    """Ledger that closes every trading period.

    It measures its surplus and gives every trader a new unit. The realised surplus is the value of the units bought
    minus the cost of the units sold, and the allocative efficiency is its ratio to the maximum surplus of the supply
    and demand schedules.

    Args:
        label:
            The label of the ledger.

        phase:
            The phase the ledger acts in.

        quotes:
            The label of the quotes, which hold the value of every buyer and the cost of every seller.
    """

    _reports: ClassVar[tuple[str, ...]] = ('surplus', 'efficiency')

    def __init__(self, label: str, *, phase: str | None = None, quotes: str = 'quotes') -> None:
        super().__init__(label, phase=phase)
        self.quotes = quotes

    def _act(self, system: SystemView) -> None:
        """Report the surplus and the efficiency of the trading period.

        It then opens the next one.

        Args:
            system:
                The system view scoped to the ledger.
        """
        buyers = cast(list[ZeroIntelligenceBuyerView], system.get_agents('buyers'))
        sellers = cast(list[ZeroIntelligenceSellerView], system.get_agents('sellers'))
        values = np.array([system.get_parameter(f'{self.quotes}.value', buyer) for buyer in buyers])
        costs = np.array([system.get_parameter(f'{self.quotes}.cost', seller) for seller in sellers])
        bought = np.array([buyer.demand <= 0 for buyer in buyers])
        sold = np.array([seller.supply <= 0 for seller in sellers])
        surplus = float(values[bought].sum() - costs[sold].sum())
        system.report('surplus', surplus)
        system.report('efficiency', surplus / maximum_surplus(values, costs))
        for buyer in buyers:
            buyer.demand = 1.0
        for seller in sellers:
            seller.supply = 1.0


class DoubleAuctionSystem(BaseSystem):
    """Gode and Sunder's double auction of zero-intelligence traders.

    Each step is a trading period. Every buyer values one unit and every seller can produce one unit at a cost, both
    drawn uniformly below the price ceiling. During a trading period of several rounds, every trader that has not traded
    yet quotes a random price and the market matches the quotes, continuously in a limit order book or at one uniform
    price in a call auction. With the budget constraint (ZI-C) no trader accepts a loss, and the market alone reaches
    nearly the whole competitive surplus. Without it (ZI-U), traders make losing trades and the efficiency drops.

    The traders are the zero-intelligence traders of Gode and Sunder (1993). The double auction of Gooding (2019), whose
    traders adapt their bids and asks, is a different model. The system has the groups `buyers` and `sellers`, the
    market `auction`, and the realised `ledger.surplus` and `ledger.efficiency` of every trading period.

    Args:
        n_buyers:
            The number of buyers.

        n_sellers:
            The number of sellers.

        protocol:
            The protocol of the market, `'order_book'` or `'call_auction'`.

        n_rounds:
            The number of quoting rounds of a trading period.

        constrained:
            Whether traders never quote at a loss.

        ceiling:
            The highest price of the market.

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

    Raises:
        ValueError:
            The protocol is unknown.

    References:
        - Gode and Sunder 1993
    """

    _topics = ('market', 'agents', 'double auction', 'zero intelligence')

    def __init__(
        self,
        *,
        n_buyers: int = 50,
        n_sellers: int = 50,
        protocol: str = 'order_book',
        n_rounds: int = 20,
        constrained: bool = True,
        ceiling: float = 200.0,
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
        self.n_buyers = n_buyers
        self.n_sellers = n_sellers
        self.protocol = protocol
        self.n_rounds = n_rounds
        self.constrained = constrained
        self.ceiling = ceiling

    def _check(self) -> None:
        """Raise an error for a protocol the system cannot take.

        Raises:
            ValidationError:
                The protocol is unknown, named in the message.
        """
        super()._check()
        if self.protocol not in PROTOCOLS:
            error_msg = f'The protocol of the system {self.label!r} must be one of {PROTOCOLS}, not {self.protocol!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _record_profit(
        requester: object,
        provider: object,
        quantity: float,
        value: float,
        system: SystemView,
    ) -> None:
        """Add the surplus of a trade to the profits of the buyer and the seller, by the values the quotes hold."""
        buyer, seller = requester, provider
        if not isinstance(buyer, ZeroIntelligenceBuyerView) or not isinstance(seller, ZeroIntelligenceSellerView):
            return
        buyer.profit += quantity * (system.get_parameter('quotes.value', buyer) - value)
        seller.profit += quantity * (value - system.get_parameter('quotes.cost', seller))

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        values = rng.uniform(0.25 * self.ceiling, self.ceiling, self.n_buyers)
        costs = rng.uniform(0.0, 0.75 * self.ceiling, self.n_sellers)
        buyers = ZeroIntelligenceBuyerElement('buyers', n_members=self.n_buyers)
        sellers = ZeroIntelligenceSellerElement('sellers', n_members=self.n_sellers)
        quotes = QuotingInteraction(
            'quotes',
            buyers='buyers',
            sellers='sellers',
            ceiling=self.ceiling,
            constrained=float(self.constrained),
            value=values,
            cost=costs,
        )
        market = MatchingInteraction[SystemView](
            'auction',
            requesters='buyers',
            providers='sellers',
            rule='continuous' if self.protocol == 'order_book' else 'batch',
            reserve=('bid', 'ask'),
            quantity=('demand', 'supply'),
            phase='trade',
            on_match=self._record_profit,
        )
        return System(
            self.label,
            elements=[buyers, sellers],
            interactions=[
                quotes,
                market,
                AuctionLedgerInteraction('ledger', phase='close'),
            ],
            solver=MesaSolver(phases={'trade': {'repeat': self.n_rounds}, 'close': {}}),
        )


SYSTEM = 'double_auction'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters',
        contents=['/reporters/ledger.efficiency'],
        name='allocative efficiency',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = DoubleAuctionSystem(random_state=0).prepare().simulate(horizon=20, observers=[observer])

# %%
# The budget constraint, not intelligence
# ---------------------------------------
# Gode and Sunder (1993) found that the efficiency of markets of zero-intelligence traders with a budget constraint
# (ZI-C) is close to that of human traders, around 97-99%, while unconstrained traders (ZI-U) lose a large share of
# the surplus. Both protocols of the library, the continuous order book and the call auction at one uniform price,
# should reproduce the gap.

efficiencies = {}
for protocol in ('order_book', 'call_auction'):
    for constrained in (True, False):
        system = DoubleAuctionSystem(protocol=protocol, constrained=constrained, random_state=0)
        trajectory = system.prepare().simulate(horizon=20)
        efficiencies[protocol, constrained] = trajectory.get_values('ledger.efficiency')[1:]
labels = [
    f'{protocol.replace("_", " ")}\n{"ZI-C" if constrained else "ZI-U"}' for protocol, constrained in efficiencies
]
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot(list(efficiencies.values()))
ax.set_xticks(np.arange(1, len(labels) + 1), labels)
ax.axhline(0.9, ls='--', color='grey', label='90% of the maximum surplus')
ax.set_ylabel('allocative efficiency per period')
ax.set_title('Budget constraints make random traders efficient')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, budget-constrained zero-intelligence traders realise most of the surplus under
# both protocols and lose it without the constraint, which the quotes hold with the value and cost of every trader.
# This script also hosts the checks of the general `MatchingInteraction` of `shared.general.matching`, which it uses:
# every rule pairs, prices, and settles as it states, and invalid rules are rejected.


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


def _run_observed(system, until):
    """Return the run of a system with a fixed seed."""
    return _configured(system, random_state=0).prepare().simulate(until)


check_system(DoubleAuctionSystem(random_state=0))

for protocol in ('order_book', 'call_auction'):
    constrained = _run_observed(
        DoubleAuctionSystem(n_buyers=30, n_sellers=30, protocol=protocol, random_state=0).prepare().system_,
        10,
    ).get_values('ledger.efficiency')[1:]
    unconstrained = _run_observed(
        DoubleAuctionSystem(n_buyers=30, n_sellers=30, protocol=protocol, constrained=False, random_state=0)
        .prepare()
        .system_,
        10,
    ).get_values('ledger.efficiency')[1:]
    assert constrained.mean() > 0.9
    assert unconstrained.mean() < constrained.mean() - 0.1

with expect_error(ValueError, 'protocol'):
    DoubleAuctionSystem(protocol='barter', random_state=0).prepare()

assert maximum_surplus(np.array([10.0, 6.0, 2.0]), np.array([1.0, 4.0, 8.0])) == 11.0

built = DoubleAuctionSystem(n_buyers=30, n_sellers=30, random_state=0).prepare().system_
assert built.get_params()['quotes__constrained'] == 1.0
constrained = _run_observed(built, 10).get_values('ledger.efficiency')[1:]
unconstrained = _run_observed(built.set_params(quotes__constrained=0.0).prepare(), 10)
assert unconstrained.get_values('ledger.efficiency')[1:].mean() < constrained.mean() - 0.1

built = DoubleAuctionSystem(n_buyers=3, n_sellers=3, random_state=0).prepare().system_
built.set_params(quotes__value=[10.0, 10.0, 10.0], quotes__cost=[2.0, 2.0, 2.0])
run = _run_observed(built.prepare(), 2)
assert run.get_agents('buyers', 2).values['bid'].max() <= 10.0
assert run.get_values('ledger.efficiency')[1] <= 1.0
profits = run.get_agents('buyers', 2).values['profit'] + run.get_agents('sellers', 2).values['profit']
assert np.isclose(profits.sum(), run.get_values('ledger.surplus')[1:].sum(), rtol=1e-6)

# %%
# The checks of the general matching follow, on participants of their own.

# Former `conftest.py` of the general matching.


type Clearing = Callable[..., list[tuple[float, float, float, float, float]]]


class ParticipantView(AgentView):
    """View of a participant of a matching, with its states as attributes."""

    reserve: float
    quantity: float
    cap: float
    partner: float
    money: float
    goods: float
    value: float


class ParticipantElement(Element):
    """Participant of a matching with a reserve, a quantity, a cap, a partner, holdings, and a value."""

    def __init__(
        self,
        label: str,
        *,
        reserve: object = 0.0,
        quantity: object = 1.0,
        cap: object = np.inf,
        partner: object = -1.0,
        money: object = 0.0,
        goods: object = 0.0,
        value: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.reserve = reserve
        self.quantity = quantity
        self.cap = cap
        self.partner = partner
        self.money = money
        self.goods = goods
        self.value = value

    @classmethod
    def _get_view(cls) -> type[ParticipantView]:
        """Return the view of the participants, which types their states."""
        return ParticipantView


def _clear(
    rule: str | Pairing,
    requesters: Mapping[str, object],
    providers: Mapping[str, object],
    steps: int = 1,
    rule_params: Mapping[str, object] | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """Return the reserves of both sides, the provider's value, the quantity, and the price of every match of a run."""
    records: list[tuple[float, float, float, float, float]] = []

    def record(
        *,
        requester: object,
        provider: object,
        quantity: float,
        value: float,
        system: SystemViewProtocol,
    ) -> None:
        """Record the reserves of both sides, the provider's value, the quantity, and the price of a match."""
        del system
        if not isinstance(requester, ParticipantView) or not isinstance(provider, ParticipantView):
            return
        records.append((requester.reserve, provider.reserve, provider.value, quantity, value))

    sizes = [len(np.atleast_1d(np.asarray(values['reserve']))) for values in (providers, requesters)]
    system = System(
        elements=[
            ParticipantElement('providers', n_members=sizes[0], **providers),
            ParticipantElement('requesters', n_members=sizes[1], **requesters),
        ],
        interactions=[
            MatchingInteraction(
                'matching',
                requesters='requesters',
                providers='providers',
                rule=rule,
                rule_params=rule_params,
                on_match=record,
            ),
        ],
        random_state=0,
    )
    system.prepare().simulate(horizon=steps)
    return records


# Former `test_matching.py` of the general matching.


class _MatchQuotingInteraction(Interaction):
    """Quotes of the members of a group in the phase `quote`, by a rule of one member."""

    def __init__(self, label, *, target: Role, rule=None):
        super().__init__(label)
        self.target = target
        self.rule = rule

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the quoting rule of every member of the target group."""
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self.rule, phase='quote')]


def _quote_below(agent, system):
    """Quote a random reserve below the value while the requester still requests a unit."""
    agent.reserve = system.random_state.uniform(0, agent.value) if agent.quantity > 0 else 0.0


def _quote_above(agent, system):
    """Quote a random reserve above the value while the provider still provides a unit."""
    agent.reserve = system.random_state.uniform(agent.value, 200) if agent.quantity > 0 else 200.0


def _auction(size, rng):
    """Return the values, the costs, and a uniform price matching of requesters with budgets and providers."""
    values = rng.uniform(50, 200, size)
    costs = rng.uniform(0, 150, size)
    requesters = ParticipantElement('buyers', value=values, money=values, n_members=size)
    providers = ParticipantElement('sellers', value=costs, n_members=size)
    matching = MatchingInteraction(
        'auction',
        requesters='buyers',
        providers='sellers',
        rule='batch',
        cap='money',
        transfers=(('money', -1), ('goods', 1)),
        phase='clear',
    )
    quotes = [
        _MatchQuotingInteraction('bids', target='buyers', rule=_quote_below),
        _MatchQuotingInteraction('asks', target='sellers', rule=_quote_above),
    ]
    system = System(
        elements=[requesters, providers],
        interactions=[*quotes, matching],
        solver=MesaSolver(phases={'quote': {}, 'clear': {}}),
    )
    return values, costs, system


def test_match_settles_transfers_and_realises_the_surplus() -> None:
    """Test that random quotes within budgets realise most of the surplus and the transfers conserve the money."""
    values, costs, system = _auction(50, np.random.default_rng(1))
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=30)
    requesters = trajectory.get_agents('buyers', 30).values
    providers = trajectory.get_agents('sellers', 30).values
    bought, sold = requesters['goods'] > 0, providers['goods'] < 0
    realised = requesters['value'][bought].sum() - providers['value'][sold].sum()
    maximum = np.sum(np.maximum(np.sort(values)[::-1] - np.sort(costs), 0))
    assert realised > 0.9 * maximum
    assert np.allclose(requesters['money'].sum() + providers['money'].sum(), values.sum(), rtol=1e-6, atol=1e-12)
    assert np.nansum(trajectory.get_values('auction.volume')) == bought.sum()
    assert np.all(requesters['quantity'][bought] == 0.0)


def test_match_reads_the_states_named_by_a_pair() -> None:
    """Test that a pair of names reads the requesters' reserve from its first state, the providers' from its second."""
    system = System(
        elements=[
            ParticipantElement('providers', reserve=5.0, n_members=1),
            ParticipantElement('requesters', reserve=1.0, value=9.0, n_members=1),
        ],
        interactions=[
            MatchingInteraction(
                'matching',
                requesters='requesters',
                providers='providers',
                rule='batch',
                reserve=('value', 'reserve'),
            ),
        ],
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=1)
    assert trajectory.get_values('matching.value')[-1] == 7.0
    assert trajectory.get_values('matching.unmatched')[-1] == 0.0


def test_init_defaults_to_random_search() -> None:
    """Test that a matching without a rule matches by random search with its default settings."""
    matching = MatchingInteraction('matching', requesters='a', providers='b')
    assert (matching.rule, matching.rule_params) == ('random-search', None)


def test_match_random_search_prices_at_the_midpoint_within_the_budget() -> None:
    """Test that random search matches at the midpoint of the reserves, as much as the cap affords."""
    clear = _clear
    assert clear('random-search', {'reserve': [10.0]}, {'reserve': [2.0]}) == [(10.0, 2.0, 0.0, 1.0, 6.0)]
    matches = clear('random-search', {'reserve': [10.0], 'cap': 3.0}, {'reserve': [2.0]}, rule_params={'tries': 2})
    assert matches[0][4] == 6.0
    assert np.allclose(matches[0][3], 0.5, rtol=1e-6, atol=1e-12)


def test_match_random_search_skips_limits_that_do_not_cross() -> None:
    """Test that a requester whose reserve is below the provider's reserve does not match."""
    clear = _clear
    assert clear('random-search', {'reserve': [1.0]}, {'reserve': [2.0]}, rule_params={'tries': 3}) == []


def test_match_partner_switch_settles_on_the_lowest_partner() -> None:
    """Test that a requester switches to the lower provider and then keeps it as its partner."""
    clear = _clear
    params = {'sample': 1, 'intensity': 100.0}
    requesters = {'reserve': [10.0], 'quantity': 100.0, 'cap': 4.0}
    matches = clear('partner-switch', requesters, {'reserve': [5.0, 4.0], 'quantity': 100.0}, 20, params)
    assert [provider for _, provider, _, _, _ in matches[-5:]] == [4.0] * 5


def test_match_partner_switch_prices_at_the_partner_limit() -> None:
    """Test that a requester matches at the reserve of its partner."""
    clear = _clear
    matches = clear('partner-switch', {'reserve': [10.0]}, {'reserve': [5.0, 4.0]}, rule_params={'sample': 2})
    assert matches == [(10.0, 4.0, 0.0, 1.0, 4.0)]


def test_match_queue_serves_the_highest_limits_at_the_lowest_providers() -> None:
    """Test that a queue by reserve serves the highest requesters at the reserves of the lowest providers."""
    clear = _clear
    params = {'order': 'reserve'}
    matches = clear('queue', {'reserve': [10.0, 9.0, 1.0]}, {'reserve': [4.0, 6.0]}, rule_params=params)
    assert [(requester, price) for requester, _, _, _, price in matches] == [(10.0, 4.0), (9.0, 6.0)]


def test_match_iterative_clearing_clears_at_a_price_between_the_limits() -> None:
    """Test that the tâtonnement matches every crossing pair at one price between the marginal reserves."""
    clear = _clear
    matches = clear('iterative', {'reserve': [10.0, 9.0, 1.0]}, {'reserve': [4.0, 6.0]})
    assert len(matches) == 2
    assert len({price for _, _, _, _, price in matches}) == 1
    assert all(6.0 <= price <= 9.0 for _, _, _, _, price in matches)


def test_match_iterative_clearing_matches_nothing_without_positive_limits() -> None:
    """Test that offers without a positive reserve do not match."""
    clear = _clear
    assert clear('iterative', {'reserve': [0.0]}, {'reserve': [0.0]}) == []


def test_match_continuous_clearing_gives_priority_to_the_earlier_offer() -> None:
    """Test that of two providers at the same reserve, the earlier one matches first."""
    clear = _clear
    providers = {'reserve': [10.0, 10.0], 'value': [0.0, 1.0]}
    matches = clear('continuous', {'reserve': [10.0]}, providers, rule_params={'arrival': 'sequential'})
    assert matches == [(10.0, 10.0, 0.0, 1.0, 10.0)]


def test_match_continuous_clearing_trades_at_the_resting_limits() -> None:
    """Test that an arriving request matches the lowest resting offers first, at their reserves."""
    clear = _clear
    requesters, params = {'reserve': [11.5], 'quantity': 3.0}, {'arrival': 'sequential'}
    matches = clear('continuous', requesters, {'reserve': [12.0, 9.0, 11.0]}, rule_params=params)
    assert [price for _, _, _, _, price in matches] == [9.0, 11.0]


def test_match_batch_clearing_pairs_the_crossing_offers_at_one_price() -> None:
    """Test that the highest requesters match the lowest providers at the midpoint of the last crossing pair."""
    clear = _clear
    matches = clear('batch', {'reserve': [10.0, 8.0, 3.0]}, {'reserve': [2.0, 5.0, 9.0]})
    assert len(matches) == 2
    assert {price for _, _, _, _, price in matches} == {6.5}


def test_match_batch_clearing_matches_nothing_without_crossing_limits() -> None:
    """Test that reserves that never cross give no matches."""
    clear = _clear
    assert clear('batch', {'reserve': [1.0]}, {'reserve': [2.0]}) == []


def _score(first, second):
    """Return the preference of a value for another, higher for a nearer and then a lower value."""
    return -abs(first - second) - 0.01 * second


def _closeness(first, second):
    """Return the preference of a participant for another by their values."""
    return _score(first.value, second.value)


def test_match_stable_gives_the_preferred_provider_to_its_preferred_requester() -> None:
    """Test that the lowest provider goes to the highest requester, which it prefers by default."""
    clear = _clear
    matches = clear('stable', {'reserve': [10.0, 12.0]}, {'reserve': [5.0, 7.0]})
    assert {(requester, provider) for requester, provider, _, _, _ in matches} == {(12.0, 5.0), (10.0, 7.0)}


def test_match_stable_leaves_no_blocking_pair() -> None:
    """Test that no unmatched requester and provider both prefer each other to their partners."""
    clear = _clear
    rng = np.random.default_rng(3)
    requesters, providers = rng.uniform(0, 10, 6), rng.uniform(0, 10, 6)
    params = {'requester_preference': _closeness, 'provider_preference': _closeness}
    reserves = 1.0 + np.arange(6)
    buyers, sellers = {'reserve': reserves, 'value': requesters}, {'reserve': np.zeros(6), 'value': providers}
    matches = clear('stable', buyers, sellers, rule_params=params)
    by_limit = dict(zip(reserves, requesters, strict=True))
    partners = {by_limit[requester]: value for requester, _, value, _, _ in matches}
    reverse = {value: requester for requester, value in partners.items()}
    assert len(partners) == 6

    for requester in requesters:
        for provider in providers:
            if partners[requester] == provider:
                continue
            requester_prefers = _score(requester, provider) > _score(requester, partners[requester])
            provider_prefers = _score(provider, requester) > _score(provider, reverse[provider])
            assert not (requester_prefers and provider_prefers)


def test_match_stable_keeps_the_pairs_of_its_reference() -> None:
    """Test that the pairs and their order keep values from the previous library, without what cannot match.

    The provider of reserve 20 is above every requester, the provider of reserve 6 has nothing left, and the requester
    of reserve 3 is below every provider. The requester of reserve 8 loses out to the others.
    """
    clear = _clear
    matches = clear(
        'stable',
        {'reserve': [10.0, 12.0, 8.0, 3.0, 9.0]},
        {'reserve': [5.0, 7.0, 20.0, 6.0], 'quantity': [2.0, 1.0, 1.0, 0.0]},
    )
    assert matches == [(12.0, 5.0, 0.0, 1.0, 5.0), (10.0, 5.0, 0.0, 1.0, 5.0), (9.0, 7.0, 0.0, 1.0, 7.0)]


def test_match_stable_keeps_the_pairs_of_its_reference_with_preferences() -> None:
    """Test that preferences and larger capacities keep the pairs and their order from the previous library."""
    clear = _clear
    matches = clear(
        'stable',
        {'reserve': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0], 'value': [1.0, 4.0, 9.0, 2.0, 7.0, 5.0]},
        {'reserve': [0.0, 1.0, 2.0], 'value': [3.0, 6.0, 8.0], 'quantity': [1.0, 3.0, 1.0]},
        rule_params={'requester_preference': _closeness, 'provider_preference': _closeness},
    )
    assert matches == [
        (13.0, 0.0, 3.0, 1.0, 0.0),
        (15.0, 1.0, 6.0, 1.0, 1.0),
        (14.0, 1.0, 6.0, 1.0, 1.0),
        (11.0, 1.0, 6.0, 1.0, 1.0),
        (12.0, 2.0, 8.0, 1.0, 2.0),
    ]


def _lowest_limit(requester, provider):
    """Return the score of a provider, higher for a lower reserve."""
    del requester
    return -provider.reserve


def test_match_partners_takes_the_lowest_feasible_limit() -> None:
    """Test that every requester takes the provider of the lowest reserve it accepts, at the provider's reserve."""
    clear = _clear
    matches = clear(
        'partner',
        {'reserve': [10.0, 10.0]},
        {'reserve': [3.0, 5.0, 12.0]},
        rule_params={'choice': 'score', 'score': _lowest_limit, 'value': 'provider'},
    )
    assert sorted((provider, value) for _, provider, _, _, value in matches) == [(3.0, 3.0), (5.0, 5.0)]


def test_match_partners_takes_the_provider_of_the_highest_score() -> None:
    """Test that requesters take the provider of the highest score instead of the lowest reserve."""
    clear = _clear
    params = {'choice': 'score', 'score': lambda requester, provider: provider.value, 'value': 'requester'}
    matches = clear('partner', {'reserve': [10.0]}, {'reserve': [3.0, 5.0], 'value': [1.0, 2.0]}, rule_params=params)
    assert [(provider, value) for _, provider, _, _, value in matches] == [(5.0, 10.0)]


def test_match_partners_respects_the_capacity_of_providers() -> None:
    """Test that a provider of capacity one takes one requester although it offers more."""
    clear = _clear
    params = {'choice': 'score', 'score': _lowest_limit, 'capacity': 'value', 'value': 'provider'}
    providers = {'reserve': [1.0, 2.0], 'quantity': 5.0, 'value': 1.0}
    matches = clear('partner', {'reserve': [10.0, 10.0, 10.0]}, providers, rule_params=params)
    assert sorted(provider for _, provider, _, _, _ in matches) == [1.0, 2.0]


def test_match_partners_considers_local_cells_and_distances_only() -> None:
    """Test that requesters match only with providers in their cell or around it, or within a distance."""
    for candidates, expected in (('local', 1.0), (1.5, 1.0), ('all', 2.0)):
        space = LatticeSpace((5, 5), metric='chebyshev', boundary='fixed')
        requesters = Element('requesters', values={'reserve': 10.0, 'x': [0, 4], 'y': [0, 4]}, n_members=2, space=space)
        providers = Element(
            'providers',
            values={'reserve': 1.0, 'quantity': 2.0, 'x': [1], 'y': [1]},
            n_members=1,
            space=space,
        )
        matching = MatchingInteraction(
            'matching',
            requesters='requesters',
            providers='providers',
            rule='partner',
            rule_params={'candidates': candidates},
        )
        system = System(elements=[requesters, providers], interactions=[matching], space=space, random_state=0)
        trajectory = system.prepare().simulate(horizon=1)
        assert np.allclose(trajectory.get_values('matching.volume')[-1], expected, rtol=1e-6, atol=1e-12)


def test_check_rejects_a_transfer_without_a_sign() -> None:
    """Test that a transfer whose sign is neither -1 nor 1 raises an error."""
    matching = MatchingInteraction('matching', requesters='a', providers='b', transfers=(('money', 2),))
    with expect_error(ValidationError, 'sign'):
        matching.prepare()


def test_check_rejects_a_rule_that_is_not_a_valid_named_rule() -> None:
    """Test that a rule that is no named rule, or one with an invalid setting, raises an error."""
    for rule, params, message in [(1.0, None, 'Unknown rule'), ('queue', {'order': 'bid'}, 'Unknown order')]:
        matching = MatchingInteraction('matching', requesters='a', providers='b', rule=rule, rule_params=params)
        with expect_error(ValidationError, message):
            matching.prepare()


def _reversed_pairs(requesters, providers, rng, capacity):
    """Return every requester paired with the provider at the mirrored position."""
    del rng, capacity
    return list(zip(requesters, reversed(providers), strict=True))


def test_match_custom_rule_settles_the_pairs_of_a_function_at_the_midpoint() -> None:
    """Test that a pairing function as the rule matches the pairs it returns at the midpoint of their reserves."""
    clear = _clear
    matches = clear(_reversed_pairs, {'reserve': [10.0, 8.0]}, {'reserve': [2.0, 4.0]})
    assert sorted(matches) == [(8.0, 2.0, 0.0, 1.0, 5.0), (10.0, 4.0, 0.0, 1.0, 7.0)]


def test_check_rejects_an_unknown_rule_naming_the_rules_and_functions() -> None:
    """Test that a rule that is neither a named rule nor a function raises an error naming the owner and both."""
    with expect_error(ValidationError, r"'matching'.*'random-search'.*'stable', a function"):
        MatchingInteraction('matching', requesters='a', providers='b', rule='greedy').prepare()


def test_match_rejects_a_misspelled_state_instead_of_defaulting_it() -> None:
    """Test that a cap state the requesters lack raises an error naming it instead of leaving them unbounded."""
    _, _, system = _auction(5, np.random.default_rng(1))
    system.set_params(auction__cap='mony')
    with expect_error(ValidationError, "no state 'mony'"):
        system.set_params(random_state=0).prepare().simulate(horizon=1)


def test_match_partner_rule_settles_the_pairs_at_the_midpoint() -> None:
    """Test that the partner rule pairs every requester and matches at the midpoint of the reserves by default."""
    clear = _clear
    matches = clear('partner', {'reserve': [10.0]}, {'reserve': [2.0]})
    assert matches == [(10.0, 2.0, 0.0, 1.0, 6.0)]


def test_match_partners_rejects_a_provider_above_the_limit_of_the_requester() -> None:
    """Test that the partner rule pairs no requester with a provider whose reserve it does not accept."""
    clear = _clear
    assert clear('partner', {'reserve': [1.0]}, {'reserve': [2.0]}) == []


def test_on_match_receives_every_match_as_keyword_arguments() -> None:
    """Test that `on_match` receives every match as keyword arguments.

    The keywords are the requester, the provider, the quantity, the value, and the system.
    """
    received = []
    matching = MatchingInteraction(
        'matching',
        requesters='requesters',
        providers='providers',
        rule='batch',
        on_match=lambda **match: received.append(sorted(match)),
    )
    system = System(
        elements=[
            ParticipantElement('providers', reserve=2.0, n_members=1),
            ParticipantElement('requesters', reserve=10.0, n_members=1),
        ],
        interactions=[matching],
        random_state=0,
    )
    system.prepare().simulate(horizon=1)
    assert received == [['provider', 'quantity', 'requester', 'system', 'value']]


def test_check_rejects_invalid_rule_params() -> None:
    """Test that an unknown key, an unknown option, and a bad partner setting raise an error naming the owner."""
    for rule, params, message in [
        ('random-search', {'value': 'bid'}, "Unknown value 'bid' in the rule_params of 'matching'"),
        ('continuous', {'arrival': 'bid'}, 'Unknown arrival'),
        ('stable', {'value': 'bid'}, 'Unknown value'),
        ('partner', {'value': 'bid'}, 'Unknown value'),
        ('partner', {'candidates': 0.0}, "'matching' hold invalid partner settings.*positive"),
        ('partner', {'choice': 'score'}, 'score'),
        ('batch', {'tries': 2}, "Unknown key 'tries' in the rule_params of 'matching'.*no settings"),
        ('queue', {'tries': 2}, "Unknown key 'tries'.*'queue' takes 'order'"),
        (_reversed_pairs, {'tries': 2}, "Unknown key 'tries'"),
        ('queue', [('order', 'reserve')], 'Give a dict'),
    ]:
        matching = MatchingInteraction('matching', requesters='a', providers='b', rule=rule, rule_params=params)
        with expect_error(ValidationError, message):
            matching.prepare()


def test_queue_in_a_fixed_order_draws_no_random_numbers() -> None:
    """Test that only a queue in a fixed order makes the matching deterministic."""
    fixed = MatchingInteraction('m', requesters='a', providers='b', rule='queue', rule_params={'order': 'reserve'})
    assert fixed.get_tags().system_tags.randomness != 'stochastic'
    queue = MatchingInteraction('m', requesters='a', providers='b', rule='queue')
    assert queue.get_tags().system_tags.randomness == 'stochastic'


def _count_fees(requester, provider, quantity, value, system):
    """Add the fee of the matching to the unused cap of the requester of a match."""
    requester.cap += system.get_parameter('fee')


def test_match_functions_read_the_parameters_of_the_interaction() -> None:
    """Test that a function run after every match reads the fee of the matching, which `set_params` sets."""
    for fee in [1.0, 2.0]:
        _, _, system = _auction(20, np.random.default_rng(1))
        system.elements[0].set_params(cap=np.zeros(20))
        system.interactions[-1].set_params(on_match=_count_fees, params={'fee': 0.0})
        trajectory = system.set_params(random_state=0, auction__fee=fee).prepare().simulate(horizon=5)
        caps = trajectory.get_agents('buyers', 5).values['cap']
        matches = np.nansum(trajectory.get_values('auction.volume'))
        assert matches > 0
        assert np.allclose(caps.sum(), fee * matches, rtol=1e-6, atol=1e-12)


# Former `test_types.py` of the general matching.


def test_match_is_a_tuple_of_both_sides_the_quantity_and_the_value() -> None:
    """Test that a match holds the requester, the provider, the quantity, and the value per unit."""
    assert typing.get_args(Match.__value__) == (object, object, float, float)


test_match_settles_transfers_and_realises_the_surplus()
test_match_reads_the_states_named_by_a_pair()
test_init_defaults_to_random_search()
test_match_random_search_prices_at_the_midpoint_within_the_budget()
test_match_random_search_skips_limits_that_do_not_cross()
test_match_partner_switch_settles_on_the_lowest_partner()
test_match_partner_switch_prices_at_the_partner_limit()
test_match_queue_serves_the_highest_limits_at_the_lowest_providers()
test_match_iterative_clearing_clears_at_a_price_between_the_limits()
test_match_iterative_clearing_matches_nothing_without_positive_limits()
test_match_continuous_clearing_gives_priority_to_the_earlier_offer()
test_match_continuous_clearing_trades_at_the_resting_limits()
test_match_batch_clearing_pairs_the_crossing_offers_at_one_price()
test_match_batch_clearing_matches_nothing_without_crossing_limits()
test_match_stable_gives_the_preferred_provider_to_its_preferred_requester()
test_match_stable_leaves_no_blocking_pair()
test_match_stable_keeps_the_pairs_of_its_reference()
test_match_stable_keeps_the_pairs_of_its_reference_with_preferences()
test_match_partners_takes_the_lowest_feasible_limit()
test_match_partners_takes_the_provider_of_the_highest_score()
test_match_partners_respects_the_capacity_of_providers()
test_match_partners_considers_local_cells_and_distances_only()
test_check_rejects_a_transfer_without_a_sign()
test_check_rejects_a_rule_that_is_not_a_valid_named_rule()
test_match_custom_rule_settles_the_pairs_of_a_function_at_the_midpoint()
test_check_rejects_an_unknown_rule_naming_the_rules_and_functions()
test_match_rejects_a_misspelled_state_instead_of_defaulting_it()
test_match_partner_rule_settles_the_pairs_at_the_midpoint()
test_match_partners_rejects_a_provider_above_the_limit_of_the_requester()
test_on_match_receives_every_match_as_keyword_arguments()
test_check_rejects_invalid_rule_params()
test_queue_in_a_fixed_order_draws_no_random_numbers()
test_match_functions_read_the_parameters_of_the_interaction()
test_match_is_a_tuple_of_both_sides_the_quantity_and_the_value()
