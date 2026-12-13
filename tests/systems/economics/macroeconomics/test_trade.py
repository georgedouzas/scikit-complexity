"""Test the `_trade` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.systems.economics.macroeconomics import ExchangeRatesSystem

from ..conftest import _run


def test_exchange_rates_reproduce_the_floating_and_fixed_stories():
    """Test the stages of a 10 percent rise of home prices under a floating and a fixed exchange rate."""
    floating = _run(
        ExchangeRatesSystem().prepare().system_,
        2,
        dt=1,
        observables=ExchangeRatesSystem().prepare().observables_,
    )
    assert floating.get_values('home.E')[-1] == pytest.approx(0.805, abs=1e-3)
    assert floating.get_values('home.M')[-1] == pytest.approx(30.6)
    assert floating.get_values('balance')[-1] == pytest.approx(4.2, abs=0.05)
    assert floating.get_values('real_rate')[-1] == pytest.approx(floating.get_values('real_rate')[0])
    assert floating.get_values('output')[-1] == pytest.approx(103.4)
    fixed = _run(
        ExchangeRatesSystem(floating=False).prepare().system_,
        2,
        dt=1,
        observables=ExchangeRatesSystem().prepare().observables_,
    )
    assert set(fixed.get_values('home.E').round(9)) == {round(34 / (32 * 1.2), 9)}
    assert fixed.get_values('home.X')[-1] == pytest.approx(0.9 * 32)
    assert fixed.get_values('real_rate')[-1] > fixed.get_values('real_rate')[0]


def test_exchange_rates_hold_the_rise_and_the_elasticities_on_the_adjustments():
    """Test that the rise of prices and the elasticities are parameters of the adjustments, not of the economy."""
    built = ExchangeRatesSystem(inflation=0.2, export_elasticity=-0.5).prepare().system_
    params = built.get_params()
    assert (params['PH_adjustment__inflation'], params['X_adjustment__export_elasticity']) == (0.2, -0.5)
    assert 'home__inflation' not in params
    steady = built.set_params(PH_adjustment__inflation=0.0).prepare().simulate(horizon=2.0).get_values('home.PH')
    assert steady[-1] == pytest.approx(steady[0])


def test_exchange_rates_observe_the_spending():
    """Test that the output reads the demand and the government spending of the spending, after `set_params` too."""
    built = ExchangeRatesSystem().prepare().system_
    assert built.get_params()['spending__government'] == 50.0
    output = built.prepare().simulate(horizon=0.0).get_values('output')[0]
    raised = built.set_params(spending__government=60.0).prepare().simulate(horizon=0.0).get_values('output')[0]
    assert raised == pytest.approx(output + 10.0)


def test_exchange_rates_read_the_world_price_of_the_imports():
    """Test that the world price lives on the imports alone, and the floating rate follows its `set_params`."""
    built = ExchangeRatesSystem().prepare().system_
    params = built.get_params()
    assert 'M_adjustment__world_price' in params
    assert 'E_adjustment__world_price' not in params
    rate = built.prepare().simulate(horizon=np.arange(2.0)).get_values('home.E')[1]
    doubled = built.set_params(M_adjustment__world_price=2 * params['M_adjustment__world_price'])
    assert doubled.prepare().simulate(horizon=np.arange(2.0)).get_values('home.E')[1] == pytest.approx(2 * rate)
