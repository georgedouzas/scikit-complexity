"""
# Gooding double auction

Buyers who value a good at about 120 start bidding near the sellers' cost of about 20, and sellers start asking near
the buyers' value. They move their quotes towards each other until they trade, and then try to push the price their
way. In the short run the price settles at the competitive level, halfway between value and cost.
"""

# %%
# A hundred sellers with five units each meet a hundred buyers who want five units each, for 300 iterations. The
# default blueprint shows the traded price, the volume, and the mean bid and ask.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.policy import PolicyRuleInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state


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
    """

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


SYSTEM = 'gooding_double_auction'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
short = GoodingDoubleAuctionSystem(random_state=0).prepare().simulate(horizon=300, observers=[observer])
long = (
    GoodingDoubleAuctionSystem(n_buyers=10, n_sellers=10, unlimited=True, random_state=0)
    .prepare()
    .simulate(horizon=5000)
)

# %%
# Short and long run
# ------------------
# The bid and the ask should meet near 70 and the 500 units should trade there, as in Fig. 11.6 of Gooding. With
# unlimited supply and demand, the price keeps moving between the cost and the value instead of resting at the
# equilibrium.

fig, (quotes, drift) = plt.subplots(1, 2, figsize=(10, 4))
times = np.asarray(short.times)
quotes.plot(times, short.get_values('auction.mean_bid'), label='mean bid')
quotes.plot(times, short.get_values('auction.mean_ask'), label='mean ask')
quotes.plot(times, short.get_values('auction.price'), label='last price')
quotes.axhline(70, color='black', linestyle=':', lw=0.8)
quotes.set_xlabel('iteration')
quotes.set_ylabel('price')
quotes.set_title('Short run with limited units')
quotes.legend()
drift.plot(np.asarray(long.times), long.get_values('auction.price'), lw=0.6)
drift.axhline(70, color='black', linestyle=':', lw=0.8)
drift.set_xlabel('iteration')
drift.set_ylabel('last price')
drift.set_title('Long run with unlimited units')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the 500 units trade near the competitive price once the quotes meet,
# unlimited traders trade on between the costs and the values, and the auction holds the value and cost of every
# trader.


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


def _run(system, until, dt=None, observables=()):
    """Return the run of a system with a fixed seed and the observables given."""
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


check_system(GoodingDoubleAuctionSystem(random_state=0))

run = _run(GoodingDoubleAuctionSystem(random_state=0), 300)
prices, volume = run.get_values('auction.price'), run.get_values('auction.volume')
assert np.nansum(volume) == 500
assert np.flatnonzero(volume > 0)[0] > 20
assert abs(np.nanmean(prices[volume > 0]) - 70) < 5

run = _run(GoodingDoubleAuctionSystem(n_buyers=5, n_sellers=5, unlimited=True, random_state=0), 3000)
prices, volume = run.get_values('auction.price')[200:], run.get_values('auction.volume')
assert volume[-100:].sum() > 0
assert np.nanmin(prices) > 18
assert np.nanmax(prices) < 132
assert np.nanmax(prices) - np.nanmin(prices) > 2

built = GoodingDoubleAuctionSystem(n_buyers=3, n_sellers=3, random_state=0).prepare().system_
built.set_params(auction__value=[50.0, 50.0, 50.0], auction__cost=[40.0, 40.0, 40.0])
run = built.prepare().simulate(horizon=30)
assert run.get_agents('buyers', 30).values['quote'].max() <= 50.0
assert run.get_agents('sellers', 30).values['quote'].min() >= 40.0
