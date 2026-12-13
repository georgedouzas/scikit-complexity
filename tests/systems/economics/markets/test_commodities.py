"""Test the `_commodities` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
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
    rigid = built.set_params(commodity__demand_elasticity=0.0).prepare().simulate(horizon=np.arange(2.0))
    assert np.all(np.isfinite(rigid.get_values('market.inventory')))


def test_commodity_price_reads_the_reference_price_of_the_flows():
    """Test that the reference price lives on the commodity flows alone, and the price follows its `set_params`."""
    built = CommodityCycleSystem().prepare().system_
    assert built.get_params()['commodity__reference_price'] == 1.0
    assert 'capacity_flows__reference_price' not in built.get_params()
    built.set_params(commodity__reference_price=2.0)
    price = _run_seeded(built, 1.0, 0.5, CommodityCycleSystem()).get_values('market.price')
    assert np.allclose(price, 2.0)


def test_commodity_cycle_rejects_a_lifetime_that_is_not_positive():
    """Test that a lifetime that is not positive raises a validation error."""
    with pytest.raises(ValidationError, match='lifetime'):
        CommodityCycleSystem(lifetime=0.0).prepare()
