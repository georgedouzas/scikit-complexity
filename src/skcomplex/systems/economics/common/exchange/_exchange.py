"""Define bilateral exchange of goods between agents with Cobb-Douglas preferences."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import math
from collections.abc import Sequence

from .....core.components.laws.utils import transfer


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

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.systems.economics.common.exchange import cobb_douglas
        >>> agent = SimpleNamespace(x=4.0, y=1.0)
        >>> round(cobb_douglas(agent, ('x', 'y'), (0.5, 0.5)), 6)
        0.693147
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

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.systems.economics.common.exchange import marginal_rate
        >>> agent = SimpleNamespace(x=2.0, y=6.0)
        >>> marginal_rate(agent, 'x', 'y', (0.5, 0.5))
        3.0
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

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.systems.economics.common.exchange import trade_goods
        >>> first, second = SimpleNamespace(x=9.0, y=1.0), SimpleNamespace(x=1.0, y=9.0)
        >>> trades = trade_goods(first, second, ('x', 'y'), ((0.5, 0.5), (0.5, 0.5)), quantity=0.5)
        >>> first.x + second.x, len(trades) > 0
        (10.0, True)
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
