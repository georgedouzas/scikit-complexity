"""Test the `_fire_sales` module of `skcomplex.systems.economics.finance`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.finance import OverlappingPortfolioFireSalesSystem

from ..conftest import _agents, _run


def test_fire_sales_market_impact_spreads_defaults_beyond_the_shocked_holders():
    """Test that a small shock stays absorbed, and that market impact carries a large one past the direct holders."""
    assert _run(OverlappingPortfolioFireSalesSystem(random_state=0), 30).get_values('sales.defaults')[-1] == 0
    direct = _run(OverlappingPortfolioFireSalesSystem(shock=0.6, alpha=0.0, random_state=0), 30).get_values(
        'sales.defaults',
    )[-1]
    system = OverlappingPortfolioFireSalesSystem(shock=0.6, random_state=0).prepare().system_
    holders = np.count_nonzero(np.asarray(system.interactions[0].holdings)[:, 0])
    assert direct == holders
    assert _run(system, 30).get_values('sales.defaults')[-1] > 2 * holders


def test_fire_sales_leverage_targeting_sells_where_thresholds_stay_passive():
    """Test that leverage targeting sells and lowers prices after a shock that threshold banks absorb."""
    passive = _run(OverlappingPortfolioFireSalesSystem(alpha=0.02, random_state=0), 30)
    active = _run(OverlappingPortfolioFireSalesSystem(alpha=0.02, selling='leverage', random_state=0), 30)
    assert np.nansum(passive.get_values('sales.sold')) == 0
    assert np.nansum(active.get_values('sales.sold')) > 0
    assert _agents(active, 'assets', 30)['price'].mean() < _agents(passive, 'assets', 30)['price'].mean()


def test_overlappingportfoliofiresales_system_rejects_an_unknown_selling():
    """Test that an unknown selling fails at prepare, naming the system and the parameter."""
    with pytest.raises(ValidationError, match="selling of the system 'model'"):
        OverlappingPortfolioFireSalesSystem(selling='panic', label='model', random_state=0).prepare()
