"""
# Order book with gurus

Noise traders place market and limit orders around random forecasts in an order book, but every day each adopts the
forecast of the trader it follows, and it moves its link towards wealthier traders. Successful traders become gurus
with many followers, the forecasts synchronize, and the returns of the market get fat tails and bursts of volatility.
"""

# %%
# A hundred traders with cash 1000 and 100 stocks each make 100 intraday operations a day for 300 days. The default
# blueprint shows the price, the returns, and the followers of the guru.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from scipy.stats import kurtosis

from shared.checks import check_system
from shared.economics.policy import PolicyRuleInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

PRICE, QUANTITY, TRADER = 0, 1, 2
TINY = 1e-12
HOLDINGS = ('cash', 'stocks')
OBSERVABLES = tuple(
    [Observable(f'total_{name}', group='traders', variable=name, kind='sum') for name in HOLDINGS],
)
INVARIANTS = {f'total_{name}': 1e-6 for name in HOLDINGS}


class GuruTraderView(AgentViewProtocol, Protocol):
    """Trader as the market sees it.

    It holds its holdings, wealth, expectation, link, and followers.
    """

    cash: float
    stocks: float
    wealth: float
    expectation: float
    follows: float
    followers: float


class GuruTraderElement(Element):
    """Noise trader of an order-driven market.

    It follows the expectation of the trader it is linked to. The trader holds cash and stocks, has one outgoing link to
    the trader whose expected return it adopts. The market of the system holds the volatility of its expected returns,
    rewires its link, and runs its orders.

    Args:
        label:
            The label of the agent or group.

        cash:
            The cash of the trader, including the cash held by its limit orders.

        stocks:
            The stocks of the trader, including the stocks held by its limit orders.

        wealth:
            The cash plus the stocks at the price of the day.

        expectation:
            The expected return of the day after imitation.

        follows:
            The index of the trader whose expectation the trader adopts.

        followers:
            The number of traders that follow the trader, its in-degree.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'followers'})

    def __init__(
        self,
        label: str,
        *,
        cash: Annotated[object, RealSet.closed_open(0, oo)] = 1000.0,
        stocks: Annotated[object, RealSet.closed_open(0, oo)] = 100.0,
        wealth: Annotated[object, RealSet.closed_open(0, oo)] = 2000.0,
        expectation: object = 0.0,
        follows: Annotated[object, NN] = 0.0,
        followers: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.cash = cash
        self.stocks = stocks
        self.wealth = wealth
        self.expectation = expectation
        self.follows = follows
        self.followers = followers


class GuruMarketInteraction(PolicyRuleInteraction[SystemView]):
    """Order-driven market of noise traders who imitate the expectation of a guru.

    The network is rewired every day. Every step is a trading day. First every trader picks a random trader `j` and
    moves its link from the trader `k` it follows to `j` with probability `1 / (1 + exp(-beta (f_j - f_k)))`, where the
    fitness `f` is the wealth relative to the richest trader (Eqs. 3.4 and 3.5 of Caiani et al. 2016). The guru is the
    trader of the largest in-degree of the day before, and the intensity of choice `beta` grows by `beta_step` every day
    the guru survives and returns to 1 when it is replaced. Every trader draws its expected return `sigma_i eps` (Eq.
    3.3) and adopts the one of the trader it follows, except the guru.

    Then `tau` intraday operations run, each by a trader drawn at random. With the expected price
    `p_ref exp(sqrt(tau) r)` (Eq. 3.1), a trader expecting a rise bids `U(p (1 - gamma1), p_hat)` for a random share of
    its free cash, and a trader expecting a fall asks `U(p_hat, p (1 + gamma2))` for a random share of its free stocks
    (Eq. 3.2 and Table 3.1). An order that crosses the book is a market order that trades with the best quotes by price
    and time priority, and what is left rests as a limit order, whose cash or stocks stay tied in the book until it
    trades or expires at the end of the day. The price is the last traded price, the mid quote when an operation trades
    nothing, and the previous price when the book is empty.

    Args:
        label:
            The label of the market.

        rule:
            Unused, since the market overrides `_act`.

        phase:
            The phase the market acts in, or `None` for the default phase.

        traders:
            The path of the group of traders.

        tau:
            The intraday operations of a day.

        beta_step:
            The growth of the intensity of choice every day the guru survives.

        opening:
            The price before the first day.

        sigma:
            The volatility `sigma_i` of the expected returns of every trader.
    """

    _draws = True

    _reports: ClassVar[tuple[str, ...]] = ('price', 'log_return', 'volume', 'guru', 'beta', 'guru_followers')

    def __init__(
        self,
        label: str,
        *,
        rule: None = None,
        phase: str | None = None,
        traders: Role,
        tau: Annotated[float, RealSet.open(0, oo)] = 100.0,
        beta_step: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        opening: Annotated[float, RealSet.open(0, oo)] = 10.0,
        sigma: Annotated[npt.ArrayLike, PerMember('traders'), RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label, rule=rule, phase=phase)
        self.traders = traders
        self.tau = tau
        self.beta_step = beta_step
        self.opening = opening
        self.sigma = sigma

    @staticmethod
    def _get_stored(system: SystemView, name: str, default: float) -> float:
        """Return a number the market stored in an earlier step.

        Before it is stored, it is the default.
        """
        value = system.storage.get(name, default)
        return float(value) if isinstance(value, int | float | np.number) else default

    @staticmethod
    def _rewire(
        follows: Array,
        fitness: Array,
        beta: float,
        rng: np.random.Generator,
    ) -> Array:
        """Return the links after every trader considers a random other trader.

        The choice follows the logit of their fitnesses.
        """
        size = len(follows)
        candidates = rng.integers(size - 1, size=size)
        candidates += candidates >= np.arange(size)
        with np.errstate(over='ignore'):
            probability = 1 / (1 + np.exp(-beta * (fitness[candidates] - fitness[follows])))
        return np.where(rng.random(size) < probability, candidates, follows)

    @staticmethod
    def _fill(
        book: list[list[float]],
        *,
        trader: int,
        limit: float,
        size: float,
        buying: bool,
        holdings: dict[str, Array],
    ) -> tuple[float, float, float]:
        """Trade an incoming order against the opposite side of the book.

        It returns what is left and the last price.
        """
        volume, last = 0.0, math.nan
        while size > 0 and book and ((limit >= book[0][PRICE]) if buying else (limit <= book[0][PRICE])):
            quote = book[0]
            quantity = min(size, quote[QUANTITY])
            if buying:
                quantity = min(quantity, (holdings['cash'][trader] - holdings['tied_cash'][trader]) / quote[PRICE])
            if quantity <= TINY:
                break
            other = int(quote[TRADER])
            value = quantity * quote[PRICE]
            buyer, seller = (trader, other) if buying else (other, trader)
            holdings['cash'][buyer] -= value
            holdings['cash'][seller] += value
            holdings['stocks'][buyer] += quantity
            holdings['stocks'][seller] -= quantity
            if buying:
                holdings['tied_stocks'][other] -= quantity
            else:
                holdings['tied_cash'][other] -= value
            quote[QUANTITY] -= quantity
            if quote[QUANTITY] <= TINY:
                book.pop(0)
            size -= quantity
            volume += quantity
            last = quote[PRICE]
        return size, volume, last

    def _trade_day(
        self,
        system: SystemView,
        holdings: dict[str, Array],
        expectation: Array,
        price: float,
    ) -> tuple[float, float]:
        """Run the intraday operations of a day.

        It returns the closing price and the volume.
        """
        rng, tau = system.random_state, int(system.get_parameter('tau'))
        reference, volume = price, 0.0
        bids: list[list[float]] = []
        asks: list[list[float]] = []
        for _ in range(tau):
            trader = int(rng.integers(len(expectation)))
            expected = reference * math.exp(math.sqrt(tau) * expectation[trader])
            buying = expectation[trader] > 0
            if buying:
                low = price * (1 - rng.random())
                limit = low + (expected - low) * rng.random()
                free = holdings['cash'][trader] - holdings['tied_cash'][trader]
                crossing = bool(asks) and limit >= asks[0][PRICE]
                size = rng.random() * free / (asks[0][PRICE] if crossing else limit)
                left, traded, last = self._fill(
                    asks,
                    trader=trader,
                    limit=limit,
                    size=size,
                    buying=True,
                    holdings=holdings,
                )
                free = holdings['cash'][trader] - holdings['tied_cash'][trader]
                left = min(left, free / limit)
            else:
                high = price * (1 + rng.random())
                limit = expected + (high - expected) * rng.random()
                size = rng.random() * (holdings['stocks'][trader] - holdings['tied_stocks'][trader])
                left, traded, last = self._fill(
                    bids,
                    trader=trader,
                    limit=limit,
                    size=size,
                    buying=False,
                    holdings=holdings,
                )
            volume += traded
            if left > TINY:
                side = bids if buying else asks
                side.append([limit, left, float(trader)])
                side.sort(key=(lambda quote: -quote[PRICE]) if buying else (lambda quote: quote[PRICE]))
                holdings['tied_cash' if buying else 'tied_stocks'][trader] += left * limit if buying else left
            if math.isfinite(last):
                price = last
            elif bids and asks:
                price = (bids[0][PRICE] + asks[0][PRICE]) / 2
        return price, volume

    def _act(self, system: SystemView) -> None:
        """Rewire the network, form the expectations, and run the trading day.

        Args:
            system:
                The system view of the market.
        """
        traders = sorted(cast(list[GuruTraderView], system.get_agents('traders')), key=lambda trader: trader.id)
        rng, store = system.random_state, system.storage
        price = self._get_stored(system, 'price', system.get_parameter('opening'))
        beta = self._get_stored(system, 'beta', 1.0)
        cash = np.array([trader.cash for trader in traders])
        stocks = np.array([trader.stocks for trader in traders])
        follows = np.array([int(trader.follows) for trader in traders])
        sigma = np.array([system.get_parameter('sigma', trader) for trader in traders])
        guru = int(np.argmax(np.bincount(follows, minlength=len(traders))))
        beta = beta + system.get_parameter('beta_step') if guru == self._get_stored(system, 'guru', -1.0) else 1.0
        wealth = cash + price * stocks
        follows = self._rewire(follows, wealth / wealth.max(), beta, rng)
        own = sigma * rng.normal(size=len(traders))
        expectation = own[follows]
        expectation[guru] = own[guru]
        holdings = {
            'cash': cash,
            'stocks': stocks,
            'tied_cash': np.zeros_like(cash),
            'tied_stocks': np.zeros_like(cash),
        }
        closing, volume = self._trade_day(system, holdings, expectation, price)
        followers = np.bincount(follows.astype(int), minlength=len(traders))
        store.update(price=closing, beta=beta, guru=guru)
        for index, trader in enumerate(traders):
            trader.cash, trader.stocks = float(cash[index]), float(stocks[index])
            trader.wealth = float(cash[index] + closing * stocks[index])
            trader.expectation, trader.follows = float(expectation[index]), float(follows[index])
            trader.followers = float(followers[index])
        system.report('price', closing)
        system.report('log_return', math.log(closing / price))
        system.report('volume', volume)
        system.report('guru', float(guru))
        system.report('beta', beta)
        system.report('guru_followers', float(followers.max()))


class GuruOrderBookSystem(BaseSystem):
    """The order-driven market of Grilli and Tedeschi.

    Its noise traders imitate gurus they choose by wealth. Noise traders expect random returns of their own volatility,
    but every day each adopts the expectation of the trader it follows on a directed communication network. Every day
    each trader moves its link to a random trader with a logit probability of the difference of their wealths, whose
    intensity grows every day the guru, the most followed trader, keeps its place, so followers concentrate on
    successful traders and their expectations synchronize. The traders then place market and limit orders around a
    geometric Brownian forecast in an order book with price and time priority, within the day. This is the model of
    Caiani et al. (2016, Chapter 3, Sections 3.2 and 3.4). Imitation produces coordination periods in which most traders
    follow one guru, and the returns get fat tails and volatility clusters. The source leaves two choices open: the
    volatilities are uniform on `(0, sigma)`, and the intensity of choice grows by `beta_step` every day the guru
    survives. The cash and the stocks of the traders are conserved, which the default run checks as invariants.

    The system has the group `traders` and the market `market`, whose reporters are `market.price`, `market.log_return`,
    `market.volume`, `market.guru`, `market.beta`, and `market.guru_followers`. The observables of the system are the
    totals `total_cash` and `total_stocks`.

    Args:
        n_traders:
            The number of traders.

        tau:
            The intraday operations of a day.

        beta_step:
            The growth of the intensity of choice every day the guru survives.

        sigma:
            The largest volatility of the expected returns of a trader.

        cash:
            The initial cash of every trader.

        stocks:
            The initial stocks of every trader.

        opening:
            The price before the first day.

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
        - Caiani et al. 2016 §3.2
    """

    _topics = ('stock market', 'agents', 'order book', 'imitation', 'network', 'gurus', 'noise traders')

    def __init__(
        self,
        *,
        n_traders: int = 100,
        tau: int = 100,
        beta_step: float = 1.5,
        sigma: float = 0.01,
        cash: float = 1000.0,
        stocks: float = 100.0,
        opening: float = 10.0,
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
        self.n_traders = n_traders
        self.tau = tau
        self.beta_step = beta_step
        self.sigma = sigma
        self.cash = cash
        self.stocks = stocks
        self.opening = opening

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        links = rng.integers(self.n_traders - 1, size=self.n_traders)
        links += links >= np.arange(self.n_traders)
        traders = GuruTraderElement(
            'traders',
            cash=self.cash,
            stocks=self.stocks,
            wealth=self.cash + self.opening * self.stocks,
            follows=links.astype(float),
            n_members=self.n_traders,
        )
        market = GuruMarketInteraction(
            'market',
            traders='traders',
            tau=self.tau,
            beta_step=self.beta_step,
            opening=self.opening,
            sigma=rng.uniform(0.0, self.sigma, self.n_traders),
        )
        return System(self.label, elements=[traders], interactions=[market])


SYSTEM = 'guru_order_book'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
GuruOrderBookSystem(random_state=0).prepare().simulate(horizon=300, observers=[observer])
trajectory = GuruOrderBookSystem(random_state=0).prepare().simulate(horizon=1000)

# %%
# Coordination and fat tails
# --------------------------
# Periods in which the guru gathers many followers should come with large returns, and the distribution of the daily
# returns should have a much larger kurtosis than a Gaussian, as Caiani et al. find for coordination periods.

returns = trajectory.get_values('market.log_return')[1:]
followers = trajectory.get_values('market.guru_followers')[1:]
fig, (series, tails) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times[1:], returns, lw=0.6, label='log return')
series.plot(trajectory.times[1:], followers / 1000, lw=0.8, label='followers of the guru / 1000')
series.set_xlabel('day')
series.set_title('Returns and coordination')
series.legend()
standardized = (returns - returns.mean()) / returns.std()
tails.hist(standardized, bins=60, density=True, log=True, label=f'excess kurtosis {kurtosis(returns):.0f}')
grid = np.linspace(standardized.min(), standardized.max(), 200)
tails.plot(grid, np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi), 'k--', lw=0.8, label='Gaussian')
tails.set_xlabel('standardized daily return')
tails.set_ylabel('density')
tails.set_title('Fat tails of the returns')
tails.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. Holdings are conserved, a guru gathers most followers, returns have fat tails,
# and the volatilities are parameters of the market.


check_system(GuruOrderBookSystem(random_state=0))

built = GuruOrderBookSystem(random_state=0).prepare().system_
built.set_params(
    observables=GuruOrderBookSystem(random_state=0).prepare().observables_,
    invariants={'total_cash': 1e-6, 'total_stocks': 1e-6},
    random_state=0,
)
book = built.prepare().simulate(1000)
returns = book.get_values('market.log_return')[1:]
assert book.get_values('market.guru_followers')[1:].max() > 40
assert kurtosis(returns) > 3
beta = book.get_values('market.beta')[1:]
assert beta.max() > 2
assert np.any(np.isclose(beta[1:], 1.0) & (beta[:-1] > 1.0))

built = GuruOrderBookSystem(n_traders=20, random_state=0).prepare().system_
assert np.shape(built.get_params()['market__sigma']) == (20,)
calm = built.set_params(market__sigma=np.zeros(20)).prepare().simulate(horizon=5)
assert np.all(calm.get_values('market.volume')[1:] == 0)
