"""Test the `_assets` module of `skcomplex.systems.economics.finance`."""

import numpy as np

from skcomplex.core.systems import System
from skcomplex.systems.economics.common.assets import AssetElement, GeometricBrownianMotionInteraction

from ....conftest import _horizon


def test_asset_price_stays_positive_and_reproducible():
    """Test that geometric Brownian motion stays positive and is reproducible."""
    system = System(
        elements=[AssetElement('stock', price=100.0)],
        interactions=[GeometricBrownianMotionInteraction('gbm', target='stock', mu=0.05, sigma=0.2)],
        random_state=7,
    )
    first = system.prepare().simulate(horizon=_horizon(5, 0.1)).get_values('stock.price')
    second = system.prepare().simulate(horizon=_horizon(5, 0.1)).get_values('stock.price')
    assert np.all(first > 0)
    assert np.array_equal(first, second)
