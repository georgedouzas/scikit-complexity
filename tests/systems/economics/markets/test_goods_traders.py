"""Test the `_goods_traders` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.systems.economics.markets import GoodsTradersSystem


def test_goods_traders_trades_conserve_goods():
    """Test that 50 steps of barter keep the total of every good while utility rises and prices converge."""
    trajectory = GoodsTradersSystem(random_state=0).prepare().simulate(horizon=50)
    for good in ('sugar', 'spice', 'salt'):
        np.testing.assert_allclose(trajectory.get_values(good), trajectory.get_values(good)[0], rtol=1e-9)
    dispersion = trajectory.get_values('exchange.dispersion')
    assert np.nanmean(dispersion[-10:]) < 0.25 * np.nanmean(dispersion[1:6])
    assert trajectory.get_values('utility')[-1] > trajectory.get_values('utility')[0]


def test_goods_traders_of_two_goods_trade_no_salt():
    """Test that toy traders of two goods hold no salt and still trade."""
    trajectory = GoodsTradersSystem(n_goods=2, random_state=0).prepare().simulate(horizon=5)
    assert np.all(trajectory.get_values('salt') == 0)
    assert np.nansum(trajectory.get_values('exchange.volume')) > 0


def test_goods_traders_reject_other_numbers_of_goods():
    """Test that the traders barter two or three goods only."""
    with pytest.raises(ValueError, match='2 or 3 goods'):
        GoodsTradersSystem(n_goods=4, random_state=0).prepare()


def test_goods_traders_hold_the_weights_on_the_exchange():
    """Test that traders with the same weights after `set_params` have no reason to trade at the same holdings."""
    system = GoodsTradersSystem(n_traders=10, n_goods=2, low=5.0, high=5.0, random_state=0).prepare().system_
    assert np.shape(system.get_params()['exchange__first_weight']) == (10,)
    trajectory = (
        system.set_params(exchange__first_weight=0.5, exchange__second_weight=0.5).prepare().simulate(horizon=3)
    )
    assert np.nansum(trajectory.get_values('exchange.volume')) == 0
