"""Test the `_produce` module of `skcomplex.systems.economics.markets`."""

import numpy as np

from skcomplex.systems.economics.markets import (
    ProduceMarketSystem,
)

from ..conftest import _agents, _run


def test_produce_market_lists_shrink_until_every_shopper_is_done():
    """Test that shopping lists only shrink, and that stalls selling everything serve every list at their markups."""
    trajectory = _run(
        ProduceMarketSystem(n_shoppers=30, n_stalls=5, n_items_stocked=4, random_state=1).prepare().system_,
        6,
        observables=ProduceMarketSystem(random_state=0).prepare().observables_,
    )
    assert np.all(np.diff(trajectory.get_values('items_left')) <= 0)
    assert trajectory.get_values('items_left')[-1] == 0
    complete = _run(
        ProduceMarketSystem(n_shoppers=30, n_stalls=5, n_items_stocked=12, random_state=1).prepare().system_,
        1,
        observables=ProduceMarketSystem(random_state=0).prepare().observables_,
    )
    assert complete.get_values('items_left')[-1] == 0
    initial = (
        ProduceMarketSystem(n_shoppers=30, n_stalls=5, n_items_stocked=12, random_state=1)
        .prepare()
        .system_.elements[1]
        .wanted
    )
    prices = (0.6, 0.5, 0.7, 0.9, 1.2, 1.5, 0.8, 0.4, 0.5, 0.3, 0.6, 1.0)
    costs = np.array([sum(price for item, price in enumerate(prices) if int(mask) >> item & 1) for mask in initial])
    ratio = _agents(complete, 'shoppers', 1)['spent'] / costs
    assert np.all((ratio >= 1.01 - 1e-9) & (ratio <= 1.3 + 1e-9))


def test_produce_shopping_holds_the_stock_and_markup_of_every_stall():
    """Test that the shopping holds the stock and markup of every stall, so empty stalls leave every list whole."""
    system = ProduceMarketSystem(n_shoppers=10, n_stalls=4, random_state=0).prepare().system_
    assert np.shape(system.get_params()['shopping__markup']) == (4,)
    trajectory = system.set_params(shopping__stock=np.zeros(4), random_state=0).prepare().simulate(horizon=5)
    assert _agents(trajectory, 'shoppers', 5)['spent'].sum() == 0
