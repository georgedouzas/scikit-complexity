"""Bilateral barter between paired traders.

It is a transfer whose trades repeat while both traders gain.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from .....core.components.interactions import Interaction
from .....core.components.laws import BaseLaw, UpdateLaw
from .....core.components.laws.utils import pairs
from .....core.components.types import AgentViewProtocol, SystemViewProtocol
from .....core.types import PerMember, Role
from ._exchange import cobb_douglas, trade_goods

GOODS = ('sugar', 'spice', 'salt')
WEIGHTS = ('first_weight', 'second_weight', 'third_weight')
PAIRINGS = {
    'pairs': 'all',
    'neighbor-pairs': 'neighbors',
}


class TraderView(AgentViewProtocol, Protocol):
    """Trader as the exchange sees it, with the logarithm of its `utility`."""

    utility: float


class ExchangeInteraction(Interaction):
    """Bilateral barter between paired traders.

    Its trades repeat while both traders gain. Every step the exchange pairs the traders, and every
    pair barters small quantities of every pair of goods at the geometric mean of their marginal rates of substitution
    while both gain. A trader holds every good in the state of its name and the logarithm of its Cobb-Douglas utility
    in the state `utility`, which the exchange sets at the end of every step, and the exchange holds the Cobb-Douglas
    weights of the goods of every trader. Every trade moves goods between the two traders, so the total of every good
    stays the same, which the default run checks as invariants. The exchange reports the mean `price` of the second
    good in units of the first, the standard deviation `dispersion` of its logarithm over the trades of the step, and
    the number of trades `volume`.

    Args:
        label:
            The label of the exchange.

        target:
            The path of the group of traders.

        goods:
            The names of the traded goods.

        pairing:
            How the exchange pairs the traders, `'neighbor-pairs'` for disjoint pairs of neighbours or `'pairs'` for
            disjoint random pairs.

        quantity:
            The quantity of the bought good in every trade.

        phase:
            The phase the trades run in.

        first_weight:
            The Cobb-Douglas weight of the first good of every trader.

        second_weight:
            The Cobb-Douglas weight of the second good of every trader.

        third_weight:
            The Cobb-Douglas weight of the third good of every trader, read when three goods are traded.

    Examples:
        >>> from skcomplex.systems.economics.common.exchange import ExchangeInteraction
        >>> ExchangeInteraction('exchange', target='traders').label
        'exchange'
    """

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('price', 'dispersion', 'volume')

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        goods: tuple[str, ...] = GOODS,
        pairing: str = 'pairs',
        quantity: float = 0.1,
        phase: str = 'trade',
        first_weight: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.5,
        second_weight: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.5,
        third_weight: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.goods = goods
        self.pairing = pairing
        self.quantity = quantity
        self.phase = phase
        self.first_weight = first_weight
        self.second_weight = second_weight
        self.third_weight = third_weight

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the barter of every pair of traders and then the report of the trades as rules of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context, self._trade, phase=self.phase),
            UpdateLaw(context, self._report_trades, phase=self.phase),
        ]

    def _get_weights(self, system: SystemViewProtocol) -> dict[int, tuple[float, ...]]:
        """Return the weights of the goods of every trader, by the id of the trader.

        The traders keep their places in the group, since none joins or leaves it, so the place of a trader is the
        index of its weights.
        """
        names = WEIGHTS[: len(self.goods)]
        return {
            trader.id: tuple(system.get_parameter(f'{name}[{index}]') for name in names)
            for index, trader in enumerate(system.get_agents('target'))
        }

    def _trade(self, system: SystemViewProtocol) -> None:
        """Pair the traders and let every pair barter, in random order.

        Args:
            system:
                The system view of the exchange.
        """
        traders = system.get_agents('target')
        weights = self._get_weights(system)
        found = list(
            pairs(traders, traders, system.random_state, 'partners', candidates=PAIRINGS[self.pairing], capacity=1),
        )
        for index in system.random_state.permutation(len(found)):
            first, second = found[int(index)]
            if first.alive and second.alive:
                self._transfer(first, second, (weights[first.id], weights[second.id]), system)

    def _transfer(
        self,
        source: AgentViewProtocol,
        target: AgentViewProtocol,
        weights: tuple[tuple[float, ...], tuple[float, ...]],
        system: SystemViewProtocol,
    ) -> bool:
        """Barter between two traders while both gain.

        It keeps the trades of the step for its report.

        Args:
            source:
                The first trader.

            target:
                The second trader.

            weights:
                The weights of the goods of the two traders.

            system:
                The system view of the exchange.

        Returns:
            traded:
                Whether the traders made a trade.
        """
        trades = trade_goods(source, target, self.goods, weights, quantity=self.quantity)
        logs = system.storage.setdefault('trades', [])
        if isinstance(logs, list):
            logs.extend(trades)
        return bool(trades)

    def _report_trades(self, system: SystemViewProtocol) -> None:
        """Set the utility of every trader and report the mean price of the second good in the first, and the trades.

        It also reports the dispersion of the price, and the trades are those of the step.

        Args:
            system:
                The system view of the exchange.
        """
        weights = self._get_weights(system)
        for trader in cast(list[TraderView], system.get_agents('target')):
            trader.utility = cobb_douglas(trader, self.goods, weights[trader.id])
        trades = system.storage.pop('trades', [])
        trades = trades if isinstance(trades, list) else []
        logs = [math.log(price) for bought, paid, price in trades if (bought, paid) == (0, 1)]
        system.report('price', math.exp(float(np.mean(logs))) if logs else math.nan)
        system.report('dispersion', float(np.std(logs)) if len(logs) > 1 else math.nan)
        system.report('volume', len(trades))
