"""Test the `_kolkata` module of `skcomplex.systems.economics.econophysics`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.econophysics import (
    KolkataRestaurantSystem,
)


def test_kolkata_utilization():
    """Random choice uses `1 - 1/e` of the restaurants and stochastic crowd avoidance about 0.8."""
    utilization = {}
    for strategy in ('random', 'crowd_avoiding'):
        system = KolkataRestaurantSystem(n_agents=200, strategy=strategy, random_state=0).prepare().system_
        values = system.set_params(random_state=0).prepare().simulate(horizon=60).get_values('restaurants.utilization')
        utilization[strategy] = np.mean(values[20:])
    assert utilization['random'] == pytest.approx(1 - 1 / np.e, abs=0.02)
    assert utilization['crowd_avoiding'] == pytest.approx(0.8, abs=0.04)


def test_kolkatarestaurant_system_rejects_an_unknown_strategy():
    """Test that an unknown strategy fails at prepare, naming the system and the parameter."""
    with pytest.raises(ValidationError, match="strategy of the system 'model'"):
        KolkataRestaurantSystem(strategy='greedy', label='model', random_state=0).prepare()
