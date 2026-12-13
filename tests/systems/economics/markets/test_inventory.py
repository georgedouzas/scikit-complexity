"""Test the `_inventory` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.systems.economics.markets import (
    CarDealerSystem,
)

from ...conftest import _run_seeded
from ..conftest import _run


def test_car_dealer_oscillates_with_a_short_response_delay():
    """Test that the inventory stays at 200 cars until demand steps up, then oscillates unless the response is slow."""
    fast = _run(CarDealerSystem(), 100.0, dt=1.0).get_values('dealer.inventory')
    slow = _run(CarDealerSystem(response_delay=6.0), 100.0, dt=1.0).get_values('dealer.inventory')
    assert np.allclose(fast[:26], 200.0)
    assert fast[25:].min() < 195.0
    assert np.ptp(slow[60:]) < np.ptp(fast[60:]) / 5


def test_car_dealer_inventory_oscillates_before_settling_after_a_demand_step():
    """Test that a 10% step in demand makes the inventory oscillate about its new level and then settle there."""
    trajectory = _run_seeded(CarDealerSystem().prepare().system_, 150.0, 1.0)
    inventory, sales = trajectory.get_values('dealer.inventory'), trajectory.get_values('dealer.sales')
    assert np.allclose(inventory[:26], 200.0)
    assert sales[30] == pytest.approx(22.0)
    settled = 10.0 * 22.0
    signs = np.sign(inventory[26:] - settled)
    assert np.count_nonzero(np.diff(signs[signs != 0])) >= 3
    assert inventory[-1] == pytest.approx(settled, abs=1.0)


def test_car_dealer_delays_shape_the_oscillation():
    """Test that a longer response delay damps the oscillation and a shorter perception delay barely changes it."""
    amplitudes = {}
    for name, settings in {'base': {}, 'slow': {'response_delay': 6.0}, 'alert': {'perception_delay': 2.0}}.items():
        inventory = _run_seeded(CarDealerSystem(**settings).prepare().system_, 100.0, 1.0).get_values(
            'dealer.inventory',
        )[25:]
        amplitudes[name] = np.ptp(inventory)
    assert amplitudes['slow'] < amplitudes['base']
    assert amplitudes['alert'] == pytest.approx(amplitudes['base'], rel=0.15)


def test_car_dealer_holds_its_delivery_delay_on_the_flows():
    """Test that the delivery delay is a parameter of the flows of cars, set by name in the built system."""
    built = CarDealerSystem(delivery_delay=4.0).prepare().system_
    params = built.get_params()
    assert params['cars__delivery_delay'] == 4.0
    assert 'dealer__delivery_delay' not in params
    slower = built.set_params(cars__delivery_delay=10.0).prepare().simulate(horizon=np.arange(101.0))
    faster = CarDealerSystem(delivery_delay=4.0).prepare().simulate(horizon=np.arange(101.0))
    assert np.ptp(slower.get_values('dealer.inventory')) > np.ptp(faster.get_values('dealer.inventory'))


def test_car_dealer_desired_inventory_reads_the_coverage_of_the_flows():
    """Test that the desired inventory reads the coverage of the flows of cars, after `set_params` too."""
    built = CarDealerSystem().prepare().system_
    assert built.get_params()['cars__coverage'] == 10.0
    desired = _run_seeded(built.set_params(cars__coverage=20.0), 1.0, 1.0, CarDealerSystem())
    assert desired.get_values('dealer.desired_inventory')[0] == pytest.approx(20.0 * 20.0)
