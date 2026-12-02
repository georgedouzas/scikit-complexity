"""Test the `_monetary` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np

from skcomplex.systems.economics.macroeconomics import StockFlowConsistentEconomySystem


def test_stock_flow_consistent_economy_conserves_money():
    """Test that the money of the sectors changes only by the net lending of the environment."""
    trajectory = StockFlowConsistentEconomySystem(until=20.0).prepare().simulate()
    money = sum(trajectory.get_values(f'{sector}.deposits') for sector in ('households', 'firms', 'bank'))
    loans = trajectory.get_values('firms.loans')
    np.testing.assert_allclose(np.diff(money), np.diff(loans), rtol=1e-9, atol=1e-9)


def test_stock_flow_consistent_economy_holds_its_shares_on_the_interactions():
    """Test that the shares and rates are parameters of the circuit and the updates, not of the sectors."""
    built = StockFlowConsistentEconomySystem(credit=0.2, alpha_income=0.7).prepare().system_
    params = built.get_params()
    assert (params['circuit__credit'], params['loans__credit'], params['sales__alpha_income']) == (0.2, 0.2, 0.7)
    assert 'bank__credit' not in params
    trajectory = built.set_params(circuit__credit=0.0, loans__credit=0.0).prepare().simulate(until=5.0)
    loans = trajectory.get_values('firms.loans')
    assert np.all(np.diff(loans) < 0)
