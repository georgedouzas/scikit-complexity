"""Markets systems: double auctions of zero-intelligence traders.

The traders trade with and without budget constraints.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ...general.matching import MatchingInteraction
from ..common.policy import PolicyRuleInteraction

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

    Examples:
        >>> from skcomplex.systems.economics.markets import ZeroIntelligenceBuyerElement
        >>> ZeroIntelligenceBuyerElement('buyers', bid=10.0, n_members=5).n_members
        5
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

    Examples:
        >>> from skcomplex.systems.economics.markets import ZeroIntelligenceSellerElement
        >>> ZeroIntelligenceSellerElement('sellers', ask=150.0, n_members=5).n_members
        5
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

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.economics.markets import maximum_surplus
        >>> maximum_surplus(np.array([10.0, 6.0, 2.0]), np.array([1.0, 4.0, 8.0]))
        11.0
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

    Examples:
        >>> from skcomplex.systems.economics.markets import QuotingInteraction
        >>> QuotingInteraction('quotes', buyers='buyers', sellers='sellers').phase
        'trade'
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

    Examples:
        >>> from skcomplex.systems.economics.markets import AuctionLedgerInteraction
        >>> AuctionLedgerInteraction('ledger', phase='close').quotes
        'quotes'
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

    `simulate()` runs to time 20 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.economics.markets import DoubleAuctionSystem
        >>> [group.n_members for group in DoubleAuctionSystem(n_buyers=10, n_sellers=8).prepare().system_.elements]
        [10, 8]
    """

    _horizon = 20.0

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
