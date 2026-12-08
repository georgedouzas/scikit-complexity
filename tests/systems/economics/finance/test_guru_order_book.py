"""Test the `_guru_order_book` module of `skcomplex.systems.economics.finance`."""

import numpy as np
from scipy.stats import kurtosis

from skcomplex.systems.economics.finance import GuruOrderBookSystem

from ..conftest import _run_observed


def test_guru_order_book_coordinates_on_gurus_with_fat_tailed_returns():
    """Test that holdings are conserved, that a guru gathers most followers, and that returns have fat tails."""
    system = GuruOrderBookSystem(random_state=0).prepare().system_
    trajectory = _run_observed(
        system,
        1000,
        observables=GuruOrderBookSystem(random_state=0).prepare().observables_,
        invariants={'total_cash': 1e-6, 'total_stocks': 1e-6},
    )
    returns = trajectory.get_values('market.log_return')[1:]
    assert trajectory.get_values('market.guru_followers')[1:].max() > 40
    assert kurtosis(returns) > 3
    beta = trajectory.get_values('market.beta')[1:]
    assert beta.max() > 2
    assert np.any(np.isclose(beta[1:], 1.0) & (beta[:-1] > 1.0))


def test_guru_order_book_holds_the_volatilities_on_the_market():
    """Test that the volatility of every trader is a parameter of the market, so traders without one never bid."""
    system = GuruOrderBookSystem(n_traders=20, random_state=0).prepare().system_
    assert np.shape(system.get_params()['market__sigma']) == (20,)
    calm = system.set_params(market__sigma=np.zeros(20)).prepare().simulate(horizon=5)
    assert np.all(calm.get_values('market.volume')[1:] == 0)
