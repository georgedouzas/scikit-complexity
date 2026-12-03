"""Test the `_metaphoria` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.systems.economics.macroeconomics import MetaphoriaSystem

from ..conftest import _run_observed


def _metaphoria(until, invariants=None, **arguments):
    """Return the trajectory of Metaphoria with its standard observables."""
    system = MetaphoriaSystem(n_people=100, random_state=0, **arguments)
    return _run_observed(system.prepare().system_, until, system.prepare().observables_, invariants)


def test_metaphoria_hunter_gatherers_thrive_where_money_dies_out():
    """Hunter-gatherers keep a stable population on land where the monetary population dies out, as in Gooding."""
    gatherers = _metaphoria(150).get_values('population')
    monetary = _metaphoria(150, economy='monetary').get_values('population')
    assert gatherers[100:].min() > 50
    assert monetary[-1] < gatherers[-1] / 4


def test_metaphoria_monetary_money_is_stock_flow_consistent():
    """With abundant food the monetary economy lives with starvation, and all money held is matched by loans."""
    trajectory = _metaphoria(100, {'bank_balance': 1e-6}, economy='monetary', max_food=50.0, max_resistance=0.0)
    assert trajectory.get_values('population')[-1] > 100
    assert np.nansum(trajectory.get_values('census.starvations')) > 0
    assert trajectory.get_values('money_gini')[-1] > 0.3
    holders = [trajectory.get_agents(group, 100).values for group in ('people', 'businesses', 'bank')]
    money = sum(np.sum(values['money']) for values in holders)
    loans = sum(np.sum(values['loans']) for values in holders)
    assert abs(money) < 1e-6 * np.sum(holders[2]['loans'])
    assert abs(loans) < 1e-6 * np.sum(holders[2]['loans'])
    assert np.sum(holders[2]['loans']) > 0


def test_metaphoria_rejects_unknown_economy():
    """An unknown economy raises an error."""
    with pytest.raises(ValueError, match='economy'):
        MetaphoriaSystem(economy='barter', random_state=0).prepare()


def test_metaphoria_holds_the_need_on_the_living_and_the_land_on_the_regrowth_and_production():
    """Test that the need lives on the living alone, which the production and the shops read, and the land values on
    the regrowth and the production, so a change of the need moves the wages of the workers."""
    system = MetaphoriaSystem(n_people=100, economy='monetary', random_state=0).prepare().system_
    params = system.get_params()
    assert (params['production__need'], params['shops__need'], params['jobs__maturity']) == (
        'living.need',
        'living.need',
        'living.maturity',
    )
    assert params['regrowth__capacity'].shape == params['production__resistance'].shape == (400,)
    harvested = system.set_params(living__need=3.0).prepare().simulate(until=5).get_agents('people', 5)
    employed = harvested.values['employer'] >= 0
    assert set(harvested.values['harvested'][employed].tolist()) <= {0.0, 3.0}
