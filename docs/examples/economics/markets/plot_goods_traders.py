"""
# Goods traders

Two hundred traders wander a grid and barter sugar, spice, and salt with their neighbours, each trade at the geometric
mean of the two traders' marginal rates of substitution. No auctioneer sets a price, yet the prices of different
trades converge, and the spread of the price of spice in sugar falls by more than a factor of ten.
"""

# %%
# Every trader holds random amounts of the three goods and values them with random Cobb-Douglas weights. Every step the
# traders wander to a random neighbouring cell, a matching law pairs every trader with a neighbour, and every pair
# trades small quantities while both gain. The blueprint shows the standard deviation of the logarithm of the price of
# spice in sugar over the trades of every step, and the traders on the grid, coloured by their sugar.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.exchange import GOODS, ExchangeInteraction, cobb_douglas
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MesaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

INVARIANTS = dict.fromkeys(GOODS, 1e-6)


def _get_utility(s: SimpleNamespace) -> float:
    """Return the logarithm of the Cobb-Douglas utility of a trader, with its weights held by the exchange."""
    exchange = s.exchange
    return cobb_douglas(s, GOODS, (exchange.first_weight, exchange.second_weight, exchange.third_weight))


OBSERVABLES = (
    Observable('utility', _get_utility, group='traders', kind='mean'),
    *(Observable(good, group='traders', variable=good, kind='sum') for good in GOODS),
)


class GoodsTraderElement(Element):
    """Trader who holds goods and values them with Cobb-Douglas weights.

    The exchange holds the weights of every trader.

    Args:
        label:
            The label of the agent or group.

        sugar:
            The holding of sugar.

        spice:
            The holding of spice.

        salt:
            The holding of salt.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'sugar'})

    def __init__(
        self,
        label: str,
        *,
        sugar: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        spice: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        salt: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.sugar = sugar
        self.spice = spice
        self.salt = salt


class GoodsTradersSystem(BaseSystem):
    """Traders who wander a grid and barter two or three goods with their neighbours.

    Every trader holds random amounts of the goods and values them with random Cobb-Douglas weights. Every step the
    traders wander to a random neighbouring cell, then every trader is paired with a neighbour, and the pairs barter
    while both gain, at the geometric mean of their marginal rates of substitution. Trades only move goods between the
    traders, so the total of every good is unchanged, while the mean utility rises and the prices of different trades
    converge, so the dispersion of the logarithm of the price falls.

    The trade rule is the bilateral barter of sugar and spice of Epstein and Axtell (1996), and salt extends it to a
    third good. The Toy Trader of Gooding (2019), with money, posted prices, and imitation of price rules, is a
    different model. The system has the group `traders`, their random walk `wander`, and the exchange `exchange`, whose
    reporters are `exchange.price`, `exchange.dispersion`, and `exchange.volume`.

    Args:
        n_traders:
            The number of traders.

        n_goods:
            The number of goods, 2 for sugar and spice or 3 with salt.

        shape:
            The number of columns and rows of the grid.

        quantity:
            The quantity of the bought good in every trade.

        mobility:
            The probability that a trader moves in a step.

        low:
            The smallest initial holding of a good.

        high:
            The largest initial holding of a good.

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
            The number of goods is not 2 or 3.

    References:
        - Epstein and Axtell 1996
    """

    _topics = ('market', 'agents', 'barter', 'price convergence', 'grid')

    def __init__(
        self,
        *,
        n_traders: int = 200,
        n_goods: int = 3,
        shape: Sequence[int] = (20, 20),
        quantity: float = 0.1,
        mobility: float = 0.5,
        low: float = 1.0,
        high: float = 20.0,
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
        self.n_goods = n_goods
        self.shape = shape
        self.quantity = quantity
        self.mobility = mobility
        self.low = low
        self.high = high

    def _check(self) -> None:
        """Raise an error for a number of goods the system cannot take.

        Raises:
            ValidationError:
                The number of goods is neither 2 nor 3, named in the message.
        """
        super()._check()
        if self.n_goods not in (2, 3):
            error_msg = f'The n_goods of the system {self.label!r} must be 2 or 3 goods, not {self.n_goods!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        locations = [cells[index] for index in rng.integers(len(cells), size=self.n_traders)]
        weights = rng.dirichlet(np.ones(self.n_goods), size=self.n_traders)
        holdings = rng.uniform(self.low, self.high, (self.n_traders, self.n_goods))
        values: dict[str, Array] = {GOODS[index]: holdings[:, index] for index in range(self.n_goods)}
        space = LatticeSpace(tuple(self.shape), boundary='periodic', metric='chebyshev')
        x, y = np.array(locations).T
        traders = GoodsTraderElement(
            'traders',
            values={**values, 'x': x, 'y': y},
            n_members=self.n_traders,
            space=space,
        )
        return System(
            self.label,
            elements=[traders],
            interactions=[
                MovementInteraction('wander', target='traders', probability=self.mobility, phase='move'),
                ExchangeInteraction(
                    'exchange',
                    target='traders',
                    goods=GOODS[: self.n_goods],
                    pairing='neighbor-pairs',
                    quantity=self.quantity,
                    first_weight=weights[:, 0],
                    second_weight=weights[:, 1],
                    third_weight=weights[:, 2] if self.n_goods == len(GOODS) else 0.0,
                ),
            ],
            space=space,
            solver=MesaSolver(phases={'move': {}, 'trade': {}}),
        )


SYSTEM = 'goods_traders'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
dispersion = rrb.TimeSeriesView(
    origin='/reporters/exchange.dispersion',
    name='spread of log price',
    axis_x=rrb.TimeAxis(view_range=whole_run),
)
grid = rrb.Spatial2DView(origin='/traders', name='traders')
blueprint = rrb.Blueprint(
    rrb.Horizontal(dispersion, grid, column_shares=[3, 2]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = GoodsTradersSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(horizon=50, observers=[observer])

# %%
# Prices converge while every good is conserved
# ---------------------------------------------
# Bilateral barter at the geometric mean of the marginal rates of substitution moves every pair toward equal rates,
# so the rates of all traders, and with them the prices, should converge (Epstein and Axtell 1996). The spread of the
# logarithm of the price should fall steadily, for two goods as for three, the mean utility should rise and level off,
# and the totals of the goods, which the invariants of the exchange check every step, should stay exactly at their
# first values.

fig, (spread, utility, totals) = plt.subplots(1, 3, figsize=(14, 4))
for goods in (2, 3):
    run = GoodsTradersSystem(n_goods=goods, random_state=0).prepare().simulate(horizon=50)
    spread.semilogy(run.times[1:], run.get_values('exchange.dispersion')[1:], label=f'{goods} goods')
spread.set_xlabel('step')
spread.set_ylabel('standard deviation of log price')
spread.set_title('The prices of the trades converge')
spread.legend()
utility.plot(trajectory.times, trajectory.get_values('utility'))
utility.set_xlabel('step')
utility.set_ylabel('mean log utility')
utility.set_title('Barter raises the mean utility')
for good in ('sugar', 'spice', 'salt'):
    totals.plot(trajectory.times, trajectory.get_values(good) / trajectory.get_values(good)[0] - 1, label=good)
totals.set_ylim(-1e-9, 1e-9)
totals.set_xlabel('step')
totals.set_ylabel('relative change of the total')
totals.set_title(
    'Totals conserved, largest change '
    f'{np.max(np.abs(trajectory.get_values("sugar") - trajectory.get_values("sugar")[0])):.0e}',
)
totals.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, barter keeps every good while utility rises and prices converge, two goods
# hold no salt, other numbers of goods are rejected, and the weights live on the exchange.

check_system(GoodsTradersSystem(random_state=0))

run = GoodsTradersSystem(random_state=0).prepare().simulate(horizon=50)
for good in ('sugar', 'spice', 'salt'):
    np.testing.assert_allclose(run.get_values(good), run.get_values(good)[0], rtol=1e-9)
dispersion = run.get_values('exchange.dispersion')
assert np.nanmean(dispersion[-10:]) < 0.25 * np.nanmean(dispersion[1:6])
assert run.get_values('utility')[-1] > run.get_values('utility')[0]

run = GoodsTradersSystem(n_goods=2, random_state=0).prepare().simulate(horizon=5)
assert np.all(run.get_values('salt') == 0)
assert np.nansum(run.get_values('exchange.volume')) > 0

with expect_error(ValueError, '2 or 3 goods'):
    GoodsTradersSystem(n_goods=4, random_state=0).prepare()

built = GoodsTradersSystem(n_traders=10, n_goods=2, low=5.0, high=5.0, random_state=0).prepare().system_
assert np.shape(built.get_params()['exchange__first_weight']) == (10,)
run = built.set_params(exchange__first_weight=0.5, exchange__second_weight=0.5).prepare().simulate(horizon=3)
assert np.nansum(run.get_values('exchange.volume')) == 0
