"""Test the `_oligopoly` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.markets import OligopolyEquilibriaSystem

from ...conftest import _run_seeded


def _distribution(prices: np.ndarray, alpha: float, beta: float, n_firms: int) -> np.ndarray:
    """Return the equilibrium price distribution of Forrest (2018 Lemma 20.1)."""
    return 1 - (alpha * (1 - prices) / (beta * prices)) ** (1 / (n_firms - 1))


@pytest.mark.parametrize(('n_firms', 'alpha'), [(2, 0.25), (3, 0.2)])
def test_oligopoly_equilibria_mixed_price(n_firms: int, alpha: float) -> None:
    """Test that the static system gives the equilibrium distribution on its support, at the profit `alpha`."""
    trajectory = OligopolyEquilibriaSystem(n_firms=n_firms, alpha=alpha).prepare().simulate(horizon=1.0)
    beta = 1 - n_firms * alpha
    prices = trajectory.get_values('prices.price')[0]
    assert prices[0] == pytest.approx(alpha / (alpha + beta))
    assert prices[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(
        trajectory.get_values('prices.distribution')[0],
        _distribution(prices, alpha, beta, n_firms),
        atol=1e-6,
    )
    assert trajectory.get_values('lowest_profit')[0] == pytest.approx(alpha)
    assert trajectory.get_values('highest_profit')[0] == pytest.approx(alpha)


def test_oligopoly_equilibria_cournot_quantities() -> None:
    """Test that the Cournot quantities are the solution of equation 21.6 of Forrest (2018)."""
    system = OligopolyEquilibriaSystem(demand=10.0, c_i=1.0, c_j=2.0, lambda_i=0.5, lambda_j=0.0).prepare()
    trajectory = system.simulate(horizon=1.0)
    assert trajectory.get_values('cournot.q_i')[0] == pytest.approx((10.0 - 2 * 1.0 / 1.5 + 2.0) / 3)
    assert trajectory.get_values('cournot.q_j')[0] == pytest.approx((10.0 - 2 * 2.0 + 1.0 / 1.5) / 3)


def test_oligopoly_equilibria_fictitious_play() -> None:
    """Test that the prices of fictitious play are distributed near the equilibrium in the Kolmogorov distance."""
    distances = []
    for seed in range(5):
        system = OligopolyEquilibriaSystem(dynamics='fictitious-play', random_state=seed).prepare()
        trajectory = system.simulate(horizon=2000)
        charged = np.concatenate([trajectory.get_values('lower_price')[1:], trajectory.get_values('higher_price')[1:]])
        grid = np.unique(charged)
        empirical = np.array([np.mean(charged <= price) for price in grid])
        distances.append(np.abs(empirical - _distribution(grid, 0.25, 0.5, 2)).max())
    assert max(distances) < 0.2


def test_oligopoly_equilibria_unknown_dynamics() -> None:
    """Test that unknown dynamics and fictitious play of other than two firms are refused."""
    with pytest.raises(ValidationError, match='dynamics'):
        OligopolyEquilibriaSystem(dynamics='best-reply').prepare()
    with pytest.raises(ValidationError, match='dynamics'):
        OligopolyEquilibriaSystem(n_firms=3, alpha=0.2, dynamics='fictitious-play').prepare()


def test_oligopoly_interactions_hold_the_demand_and_the_shares() -> None:
    """Test that the best responses hold the demand and the profit reads the loyal share, after `set_params` too."""
    system = OligopolyEquilibriaSystem().prepare().system_
    params = system.get_params()
    assert (params['best_responses__demand'], params['indifference__alpha']) == (10.0, 0.25)
    system.set_params(best_responses__demand=13.0, indifference__alpha=0.2, indifference__beta=0.55)
    trajectory = _run_seeded(system, 1.0, 1.0, OligopolyEquilibriaSystem())
    assert trajectory.get_values('cournot.q_i')[0] == pytest.approx((13.0 - 2 * 1.0 + 2.0) / 3)
    assert trajectory.get_values('lowest_profit')[0] == pytest.approx(0.2)
