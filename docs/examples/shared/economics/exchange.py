"""Exchange of goods shared by the economics packages.

They are Cobb-Douglas utilities, marginal rates of substitution, and trades of goods between agents.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import pairs, transfer
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.types import PerMember, Role


def cobb_douglas(agent: object, goods: Sequence[str], weights: Sequence[float]) -> float:
    """Return the logarithm of the Cobb-Douglas utility of an agent.

    It is `sum_i a_i log x_i`.

    Args:
        agent:
            The agent, with a state for the holding of every good.

        goods:
            The names of the states that hold the goods.

        weights:
            The weights of the goods of the agent, in the order of `goods`.

    Returns:
        utility:
            The logarithm of the utility, minus infinity when a weighted good runs out.
    """
    total = 0.0
    for good, share in zip(goods, weights, strict=True):
        holding = float(getattr(agent, good))
        if share == 0:
            continue
        if holding <= 0:
            return -math.inf
        total += share * math.log(holding)
    return total


def marginal_rate(agent: object, good: str, numeraire: str, weights: tuple[float, float]) -> float:
    """Return the marginal rate of substitution of a good for a numeraire.

    It is the units of numeraire one unit is worth.

    Args:
        agent:
            The agent.

        good:
            The name of the state that holds the good.

        numeraire:
            The name of the state that holds the numeraire.

        weights:
            The weights of the good and of the numeraire of the agent.

    Returns:
        rate:
            The ratio of the marginal utilities, `(a_good / x_good) / (a_numeraire / x_numeraire)`.
    """
    good_weight, numeraire_weight = weights
    return (good_weight / float(getattr(agent, good))) / (numeraire_weight / float(getattr(agent, numeraire)))


def _trade_once(
    first: object,
    second: object,
    pair: tuple[int, int],
    *,
    goods: Sequence[str],
    weights: tuple[Sequence[float], Sequence[float]],
    quantity: float,
) -> float | None:
    """Trade a quantity of one good for its price in another.

    The trade happens when both traders gain, and it returns the price.
    """
    good, numeraire = goods[pair[0]], goods[pair[1]]
    shares = [(own[pair[0]], own[pair[1]]) for own in weights]
    if not all(share > 0 for own in shares for share in own):
        return None
    rates = [marginal_rate(agent, good, numeraire, own) for agent, own in zip((first, second), shares, strict=True)]
    if math.isclose(rates[0], rates[1]):
        return None
    buy, sell = (0, 1) if rates[0] > rates[1] else (1, 0)
    buyer, seller = (first, second)[buy], (first, second)[sell]
    buyer_weights, seller_weights = weights[buy], weights[sell]
    price = math.sqrt(rates[0] * rates[1])
    payment = price * quantity
    if float(getattr(seller, good)) <= quantity or float(getattr(buyer, numeraire)) <= payment:
        return None
    before = (cobb_douglas(buyer, goods, buyer_weights), cobb_douglas(seller, goods, seller_weights))
    transfer(seller, buyer, quantity, good)
    transfer(buyer, seller, payment, numeraire)
    if (
        cobb_douglas(buyer, goods, buyer_weights) > before[0]
        and cobb_douglas(seller, goods, seller_weights) > before[1]
    ):
        return price
    transfer(buyer, seller, quantity, good)
    transfer(seller, buyer, payment, numeraire)
    return None


def trade_goods(
    first: object,
    second: object,
    goods: Sequence[str],
    weights: tuple[Sequence[float], Sequence[float]],
    *,
    quantity: float = 0.1,
    limit: int = 1000,
) -> list[tuple[int, int, float]]:
    """Barter small quantities of goods between two agents while both gain.

    It returns the trades. For every pair of goods in turn, the agent that values the first good more in units of the
    second buys `quantity` of it from the other at the geometric mean of their marginal rates of substitution, as in the
    Sugarscape trade of Epstein and Axtell (1996). A trade happens only when it raises the Cobb-Douglas utility of both
    agents, and every trade is two transfers, so the total of every good is unchanged. The agents trade until a round
    over all pairs of goods makes no trade, or until `limit` trades.

    Args:
        first:
            The first agent, with a state for the holding and for the weight of every good.

        second:
            The second agent.

        goods:
            The names of the states that hold the goods.

        weights:
            The weights of the goods of the first and of the second agent, each in the order of `goods`.

        quantity:
            The quantity of the bought good in every trade.

        limit:
            The largest number of trades.

    Returns:
        trades:
            The index of the bought good, the index of the good paid with, and the price of every trade.
    """
    trades: list[tuple[int, int, float]] = []
    pairs = list(itertools.combinations(range(len(goods)), 2))
    while len(trades) < limit:
        traded = False
        for pair in pairs:
            price = _trade_once(first, second, pair, goods=goods, weights=weights, quantity=quantity)
            if price is not None:
                trades.append((pair[0], pair[1], price))
                traded = True
        if not traded:
            break
    return trades


GOODS = ('sugar', 'spice', 'salt')
WEIGHTS = ('first_weight', 'second_weight', 'third_weight')
PAIRINGS = {
    'pairs': 'all',
    'neighbor-pairs': 'neighbors',
}


class ExchangeInteraction(Interaction):
    """Bilateral barter between paired traders.

    Its trades repeat while both traders gain. Every step the exchange pairs the traders, and every
    pair barters small quantities of every pair of goods at the geometric mean of their marginal rates of substitution
    while both gain. A trader holds every good in the state of its name, and the exchange holds the Cobb-Douglas
    weights of the goods of every trader, which an observable of the traders reads as `s.<label>.first_weight`. Every
    trade moves goods between the two traders, so the total of every good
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
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context, update=self._trade, label=self.phase),
            DynamicLaw(target=context, update=self._report_trades, label=self.phase),
        ]

    def _get_weights(self, trader: AgentViewProtocol, system: SystemViewProtocol) -> tuple[float, ...]:
        """Return the weights of the goods of one trader, in the order of the goods."""
        return tuple(system.get_parameter(name, trader) for name in WEIGHTS[: len(self.goods)])

    def _trade(self, system: SystemViewProtocol) -> None:
        """Pair the traders and let every pair barter, in random order.

        Args:
            system:
                The system view of the exchange.
        """
        traders = system.get_agents('target')
        found = list(
            pairs(traders, traders, system.random_state, 'partners', candidates=PAIRINGS[self.pairing], capacity=1),
        )
        for index in system.random_state.permutation(len(found)):
            first, second = found[int(index)]
            if first.alive and second.alive:
                weights = (self._get_weights(first, system), self._get_weights(second, system))
                self._transfer(first, second, weights, system)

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
        """Report the mean price of the second good in the first, its dispersion, and the number of trades.

        The trades are those of the step.

        Args:
            system:
                The system view of the exchange.
        """
        trades = system.storage.pop('trades', [])
        trades = trades if isinstance(trades, list) else []
        logs = [math.log(price) for bought, paid, price in trades if (bought, paid) == (0, 1)]
        system.report('price', math.exp(float(np.mean(logs))) if logs else math.nan)
        system.report('dispersion', float(np.std(logs)) if len(logs) > 1 else math.nan)
        system.report('volume', len(trades))


__all__: list[str] = [
    'ExchangeInteraction',
    'cobb_douglas',
    'marginal_rate',
    'trade_goods',
]
