"""Test the `_supply_chains` module of `skcomplex.systems.economics.markets`."""

from itertools import pairwise

import numpy as np

from skcomplex.systems.economics.markets import BeerGameSystem

from ....conftest import _horizon
from ...conftest import _run_seeded


def test_beer_game_amplifies_orders_upstream():
    """Test that the chain rests until demand steps up, and the order amplitude grows from retailer to factory."""
    trajectory = _run_seeded(BeerGameSystem().prepare().system_, 36.0, 0.5, BeerGameSystem())
    echelons = ('retailer', 'wholesaler', 'distributor', 'factory')
    for echelon in echelons:
        assert np.allclose(trajectory.get_values(f'{echelon}.orders')[:11], 4.0)
    peaks = [trajectory.get_values(f'{echelon}.orders').max() for echelon in echelons]
    assert all(upstream > downstream for downstream, upstream in pairwise(peaks))
    assert peaks[-1] > 3 * peaks[0]


def test_beer_game_holds_the_rules_of_every_echelon_on_its_interactions():
    """Test that the expectation rate and the delays are parameters of the interactions, which set_params reaches."""
    system = BeerGameSystem(theta=0.5).prepare().system_
    params = system.get_params()
    assert params['retailer_shipping__theta'] == params['wholesaler_expected__theta'] == 0.5
    assert params['brewery__production_delay'] == 3.0
    assert 'retailer__theta' not in params
    flat = {'retailer_backlog__demand_step': 0.0, 'retailer_expected__demand_step': 0.0}
    still = system.set_params(**flat).prepare().simulate(horizon=_horizon(20, 0.5))
    assert np.allclose(still.get_values('customers.orders'), 4.0)
    assert np.allclose(still.get_values('factory.orders'), 4.0)


def test_beer_game_holds_the_dispatch_time_and_the_mail_delay_on_the_timing():
    """Test that the timing alone holds the dispatch time and the mail delay, which every echelon reads."""
    system = BeerGameSystem().prepare().system_
    params = system.get_params()
    assert (params['timing__dispatch_time'], params['timing__mail_delay']) == (1.0, 2.0)
    assert params['retailer_shipping__dispatch_time'] == params['customers__dispatch_time'] == 'timing.dispatch_time'
    assert not any(name.endswith('__mail_delay') for name in params if not name.startswith('timing'))
    slow = system.set_params(timing__mail_delay=4.0).prepare().simulate(horizon=_horizon(36, 0.5))
    fast = BeerGameSystem().prepare().simulate(horizon=_horizon(36, 0.5))
    assert slow.get_values('factory.orders').max() > fast.get_values('factory.orders').max()
