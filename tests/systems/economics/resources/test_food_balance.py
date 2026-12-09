"""Test the `_food_balance` module of `skcomplex.systems.economics.resources`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.resources import RiceFoodBalanceSystem

from ....conftest import _horizon
from ..conftest import _run, _simulate


def test_rice_food_balance_rises_then_falls_as_the_land_fills():
    """Test that the area approaches its balance with the land lost and that the food security peaks and then falls."""
    system = RiceFoodBalanceSystem().prepare().system_
    trajectory = _run(system, 100.0, 0.25, observables=RiceFoodBalanceSystem().prepare().observables_)
    area, security, times = (
        trajectory.get_values('region.area_cultivated'),
        trajectory.get_values('region.food_security'),
        np.asarray(trajectory.times),
    )
    assert area[-1] == pytest.approx(120000.0 / (1 + 15.0 * 0.00085), rel=0.01)
    assert security[0] == pytest.approx(68000.0 * 3.2 / (2800000.0 * 0.18))
    assert 10 < times[np.argmax(security)] < 35
    assert security[-1] < security[0]
    assert trajectory.get_values('region.population')[-1] == pytest.approx(
        2800000.0 * np.exp((0.025 - 1 / 65.0) * 100.0),
        rel=0.01,
    )


def test_rice_food_balance_holds_its_rates_on_the_flows():
    """Test that the land and population rates are parameters of the flows, set by name in the built system."""
    built = RiceFoodBalanceSystem(birth_fraction=0.03).prepare().system_
    params = built.get_params()
    assert (params['people__birth_fraction'], params['land__planning_time']) == (0.03, 15.0)
    assert 'region__birth_fraction' not in params
    trajectory = built.set_params(people__birth_fraction=0.0).prepare().simulate(horizon=_horizon(10, 10))
    assert np.isclose(trajectory.get_values('region.population')[-1], 2.8e6 * np.exp(-10.0 / 65.0), rtol=1e-3)


def test_rice_food_balance_observes_the_yield_of_the_land():
    """Test that the food available reads the yield of the flows of the land, after `set_params` too."""
    built = RiceFoodBalanceSystem().prepare().system_
    observables = RiceFoodBalanceSystem().prepare().observables_
    available = _simulate(built, until=0.0, observables=observables).get_values('region.food_available')[0]
    built.set_params(land__crop_yield=6.4).prepare()
    doubled = _simulate(built, until=0.0, observables=observables).get_values('region.food_available')[0]
    assert doubled == pytest.approx(2 * available)
    with pytest.raises(ValidationError, match='food_per_capita'):
        RiceFoodBalanceSystem(food_per_capita=0.0).prepare()
