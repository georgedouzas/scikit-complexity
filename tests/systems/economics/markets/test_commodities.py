"""Test the `_commodities` module of `skcomplex.systems.economics.markets`."""

import numpy as np

from skcomplex.systems.economics.markets import CommodityCycleSystem

from ...conftest import _run_seeded


def _peaks(values):
    """Return the indices of the local maxima of a series."""
    return np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])) + 1


def test_commodity_cycle_oscillates_after_a_demand_step():
    """Test that the market rests until demand steps up, then the capacity and the price cycle."""
    trajectory = _run_seeded(CommodityCycleSystem().prepare().system_, 40.0, 0.5, CommodityCycleSystem())
    capacity, price = trajectory.get_values('market.capacity'), trajectory.get_values('market.price')
    assert np.allclose(price[:4], 1.0)
    assert len(_peaks(capacity)) >= 2
    assert price.max() > 1.2
    assert price.min() < 0.7


def test_commodity_cycle_holds_its_elasticities_and_delay_on_the_flows():
    """Test that the elasticities and the construction delay are parameters of the flows, not of the market."""
    built = CommodityCycleSystem(supply_elasticity=0.2, construction_delay=4.0).prepare().system_
    params = built.get_params()
    assert (params['commodity__supply_elasticity'], params['capacity_flows__construction_delay']) == (0.2, 4.0)
    assert 'market__supply_elasticity' not in params
    rigid = built.set_params(commodity__demand_elasticity=0.0).prepare().simulate(until=1.0, dt=1.0)
    assert np.all(np.isfinite(rigid.get_values('market.inventory')))
