"""Markets systems: Gooding's double auction.

Its buyers and sellers adapt their bids and asks after every meeting.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ..common.policy import PolicyRuleInteraction


class AdaptiveTraderView(AgentViewProtocol, Protocol):
    """Trader as the auction sees it.

    It holds its quote and the units it can still trade.
    """

    quote: float
    units: float


class AdaptiveTraderElement(Element):
    """Buyer or seller of a double auction.

    It holds its current bid or ask and its units left, and the auction holds its value or cost.

    Args:
        label:
            The label of the agent or group.

        quote:
            The current bid of a buyer or ask of a seller.

        units:
            The units a buyer still wants or a seller still holds.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import AdaptiveTraderElement
        >>> AdaptiveTraderElement('buyers', quote=20.0, n_members=3).n_members
        3
    """

    _visual = ('agents', {'color_by': 'quote'})

    def __init__(
        self,
        label: str,
        *,
        quote: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        units: Annotated[object, RealSet.closed_open(0, oo)] = 5.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.quote = quote
        self.units = units


class AdaptiveAuctionInteraction(PolicyRuleInteraction[SystemView]):
    """Double auction in which every buyer meets a random seller every iteration.

    Both adapt their quotes. Every iteration the buyers that still want units, in random order, meet a random seller
    that still holds units. When the bid reaches the ask, one unit trades at the ask, and afterwards the buyer lowers
    its bid and the seller raises its ask, to push the price their way. When it does not, the buyer raises its bid and
    the seller lowers its ask, to create trade, each change a uniform draw between 0 and `step`. Bids never exceed the
    values and asks never fall below the costs. With `unlimited` units, traders are resupplied and keep consuming, so
    trade goes on forever.

    Args:
        label:
            The label of the auction.

        phase:
            The phase the auction acts in, or `None` for the default phase.

        buyers:
            The path of the group of buyers.

        sellers:
            The path of the group of sellers.

        step:
            The change of a quote after a meeting.

        unlimited:
            Whether the units of the traders never run out.

        value:
            The value of a unit to every buyer, the most it bids.

        cost:
            The cost of a unit to every seller, the least it asks.

    Examples:
        >>> from skcomplex.systems.economics.markets import AdaptiveAuctionInteraction
        >>> AdaptiveAuctionInteraction('auction', buyers='buyers', sellers='sellers').label
        'auction'
    """

    _draws = True

    _reports: ClassVar[tuple[str, ...]] = ('price', 'volume', 'mean_bid', 'mean_ask')

    def __init__(
        self,
        label: str,
        *,
        phase: str | None = None,
        buyers: Role,
        sellers: Role,
        step: Annotated[float, RealSet.open(0, oo)] = 1.0,
        unlimited: bool = False,
        value: Annotated[npt.ArrayLike, PerMember('buyers'), RealSet.closed_open(0, oo)] = 0.0,
        cost: Annotated[npt.ArrayLike, PerMember('sellers'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label, phase=phase)
        self.buyers = buyers
        self.sellers = sellers
        self.step = step
        self.unlimited = unlimited
        self.value = value
        self.cost = cost

    def _act(self, system: SystemView) -> None:
        """Run the meetings of one iteration.

        Args:
            system:
                The system view of the auction.
        """
        rng, step = system.random_state, system.get_parameter('step')
        buyers = sorted(cast(list[AdaptiveTraderView], system.get_agents('buyers')), key=lambda trader: trader.id)
        sellers = sorted(cast(list[AdaptiveTraderView], system.get_agents('sellers')), key=lambda trader: trader.id)
        prices = []
        for buyer in (buyers[index] for index in rng.permutation(len(buyers))):
            stocked = [seller for seller in sellers if seller.units > 0]
            if buyer.units <= 0 or not stocked:
                continue
            seller = stocked[int(rng.integers(len(stocked)))]
            bid_step, ask_step = step * rng.random(), step * rng.random()
            if buyer.quote >= seller.quote:
                prices.append(seller.quote)
                if not self.unlimited:
                    buyer.units, seller.units = buyer.units - 1, seller.units - 1
                buyer.quote = max(buyer.quote - bid_step, 0.0)
                seller.quote += ask_step
            else:
                buyer.quote = min(buyer.quote + bid_step, system.get_parameter('value', buyer))
                seller.quote = max(seller.quote - ask_step, system.get_parameter('cost', seller))
        last = system.get_history('price', 1)
        price = prices[-1] if prices else (float(last[-1]) if len(last) else float('nan'))
        system.report('price', price)
        system.report('volume', float(len(prices)))
        system.report('mean_bid', float(np.mean([buyer.quote for buyer in buyers])))
        system.report('mean_ask', float(np.mean([seller.quote for seller in sellers])))


class GoodingDoubleAuctionSystem(BaseSystem):
    """Gooding's double auction.

    Its buyers and sellers move their quotes towards trade and then apart. Buyers value a unit near `value` and sellers
    can supply it near `cost`, each differing by up to `spread` of it. As in the experiments the model replicates,
    buyers start bidding near the sellers' cost and sellers start asking near the buyers' value, and both move their
    quotes towards one another until they trade, after which each tries to push the price its way (Gooding 2019, Section
    11.3 and the appendix). In the short run, with sellers of a few units and buyers that are satiated after a few, the
    price settles near the competitive price halfway between value and cost, 70 at the defaults. With unlimited supply
    and demand, the long-run price wanders between the cost and the value and the equilibrium disappears. The source
    describes the rules in prose, so the meetings and the fixed steps of the quotes are a reconstruction of them.

    The system has the groups `buyers` and `sellers` and the auction `auction`, which holds the value of every buyer
    and the cost of every seller, and whose reporters are the last traded price `auction.price`, the units traded
    `auction.volume`, and the mean quotes `auction.mean_bid` and `auction.mean_ask`.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
        n_buyers:
            The number of buyers.

        n_sellers:
            The number of sellers.

        value:
            The mean value of a unit to the buyers.

        cost:
            The mean cost of a unit to the sellers.

        spread:
            The largest relative difference of a trader's value or cost from the mean.

        units:
            The units every seller holds and every buyer wants.

        step:
            The change of a quote after a meeting.

        unlimited:
            Whether the units of the traders never run out.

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
        - Gooding 2019

    Examples:
        >>> from skcomplex.systems.economics.markets import GoodingDoubleAuctionSystem
        >>> system = GoodingDoubleAuctionSystem(n_buyers=4, n_sellers=3).prepare().system_
        >>> [group.n_members for group in system.elements]
        [4, 3]
    """

    _horizon = 300.0

    _topics = ('double auction', 'agents', 'price discovery', 'equilibrium', 'adaptive quotes')

    def __init__(
        self,
        *,
        n_buyers: int = 100,
        n_sellers: int = 100,
        value: float = 120.0,
        cost: float = 20.0,
        spread: float = 0.1,
        units: float = 5.0,
        step: float = 1.0,
        unlimited: bool = False,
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
        self.value = value
        self.cost = cost
        self.spread = spread
        self.units = units
        self.step = step
        self.unlimited = unlimited

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        values = self.value * (1 + self.spread * rng.uniform(-1, 1, self.n_buyers))
        costs = self.cost * (1 + self.spread * rng.uniform(-1, 1, self.n_sellers))
        buyers = AdaptiveTraderElement(
            'buyers',
            quote=self.cost * (1 + self.spread * rng.uniform(-1, 1, self.n_buyers)),
            units=self.units,
            n_members=self.n_buyers,
        )
        sellers = AdaptiveTraderElement(
            'sellers',
            quote=self.value * (1 + self.spread * rng.uniform(-1, 1, self.n_sellers)),
            units=self.units,
            n_members=self.n_sellers,
        )
        auction = AdaptiveAuctionInteraction(
            'auction',
            buyers='buyers',
            sellers='sellers',
            step=self.step,
            unlimited=self.unlimited,
            value=values,
            cost=costs,
        )
        return System(self.label, elements=[buyers, sellers], interactions=[auction])
