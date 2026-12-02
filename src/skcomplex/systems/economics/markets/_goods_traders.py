"""Markets systems: traders who wander a grid and barter goods.

They barter two or three goods with their neighbours.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, check_random_state
from ...general.agents import MovementInteraction
from ..common.exchange import ExchangeInteraction, cobb_douglas
from ..common.exchange._exchange_interaction import GOODS

WEIGHTS = tuple(f'{good}_weight' for good in GOODS)
INVARIANTS = dict.fromkeys(GOODS, 1e-6)


class GoodsTraderElement(Element):
    """Trader who holds goods and values them with Cobb-Douglas weights.

    Args:
        label:
            The label of the agent or group.

        sugar:
            The holding of sugar.

        spice:
            The holding of spice.

        salt:
            The holding of salt.

        sugar_weight:
            The Cobb-Douglas weight of sugar.

        spice_weight:
            The Cobb-Douglas weight of spice.

        salt_weight:
            The Cobb-Douglas weight of salt, zero when salt is not traded.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.markets import GoodsTraderElement
        >>> GoodsTraderElement('traders', sugar=5.0, n_members=4).n_members
        4
    """

    _visual = ('agents', {'color_by': 'sugar_weight', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        sugar: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        spice: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        salt: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        sugar_weight: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        spice_weight: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        salt_weight: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.sugar = sugar
        self.spice = spice
        self.salt = salt
        self.sugar_weight = sugar_weight
        self.spice_weight = spice_weight
        self.salt_weight = salt_weight


def _get_utility(agent: object) -> float:
    """Return the logarithm of the Cobb-Douglas utility of a trader."""
    return cobb_douglas(agent, GOODS, WEIGHTS)


OBSERVABLES = (
    Observable('utility', _get_utility, group='traders', kind='mean'),
    *(Observable(good, group='traders', variable=good, kind='sum') for good in GOODS),
)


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

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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

    Examples:
        >>> from skcomplex.systems.economics.markets import GoodsTradersSystem
        >>> GoodsTradersSystem(n_traders=20, n_goods=2).prepare().system_.elements[0].n_members
        20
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
        until: float | None = 50.0,
        dt: float | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = INVARIANTS,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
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

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        locations = [cells[index] for index in rng.integers(len(cells), size=self.n_traders)]
        weights = rng.dirichlet(np.ones(self.n_goods), size=self.n_traders)
        holdings = rng.uniform(self.low, self.high, (self.n_traders, self.n_goods))
        values: dict[str, Array] = {GOODS[index]: holdings[:, index] for index in range(self.n_goods)}
        values |= {WEIGHTS[index]: weights[:, index] for index in range(self.n_goods)}
        space = LatticeSpace(tuple(self.shape), boundary='periodic', metric='chebyshev')
        x, y = np.array(locations).T
        traders = GoodsTraderElement(
            'traders',
            values={**values, 'x': x, 'y': y},
            n_members=self.n_traders,
            space=space,
        )
        self.system_ = System(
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
                ),
            ],
            space=space,
            solver=MesaSolver(phases={'move': {}, 'trade': {}}),
        )
