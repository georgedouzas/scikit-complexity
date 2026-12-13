"""Test the `_adaptive_auction` module of `skcomplex.systems.economics.markets`."""

import numpy as np

from skcomplex.systems.economics.markets import GoodingDoubleAuctionSystem

from ..conftest import _run


def test_gooding_double_auction_settles_near_the_competitive_price_in_the_short_run():
    """Test that the 500 units trade, after the quotes meet, at prices near 70, halfway between value and cost."""
    trajectory = _run(GoodingDoubleAuctionSystem(random_state=0), 300)
    prices, volume = trajectory.get_values('auction.price'), trajectory.get_values('auction.volume')
    assert np.nansum(volume) == 500
    assert np.flatnonzero(volume > 0)[0] > 20
    assert abs(np.nanmean(prices[volume > 0]) - 70) < 5


def test_gooding_double_auction_keeps_trading_between_cost_and_value_without_limits():
    """Test that unlimited traders trade on, at prices that stay between the costs and the values but wander."""
    trajectory = _run(GoodingDoubleAuctionSystem(n_buyers=5, n_sellers=5, unlimited=True, random_state=0), 3000)
    prices, volume = trajectory.get_values('auction.price')[200:], trajectory.get_values('auction.volume')
    assert volume[-100:].sum() > 0
    assert np.nanmin(prices) > 18
    assert np.nanmax(prices) < 132
    assert np.nanmax(prices) - np.nanmin(prices) > 2


def test_gooding_double_auction_holds_the_value_and_cost_of_every_trader():
    """Test that the auction holds the values and costs per trader, which bound the quotes after `set_params`."""
    system = GoodingDoubleAuctionSystem(n_buyers=3, n_sellers=3, random_state=0).prepare().system_
    system.set_params(auction__value=[50.0, 50.0, 50.0], auction__cost=[40.0, 40.0, 40.0])
    trajectory = system.prepare().simulate(horizon=30)
    assert trajectory.get_agents('buyers', 30).values['quote'].max() <= 50.0
    assert trajectory.get_agents('sellers', 30).values['quote'].min() >= 40.0
