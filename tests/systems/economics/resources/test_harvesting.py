"""Test the `_harvesting` module of `skcomplex.systems.economics.resources`."""

import pytest

from skcomplex.systems.economics.resources import HarvestingSystem


def test_high_effort_collapses_the_stock():
    """Test that an effort above the growth rate per farmer drives the stock to zero."""
    trajectory = HarvestingSystem(n_farmers=10, effort=0.15).prepare().simulate(horizon=100)
    assert trajectory.get_values('land/stock.n')[-1] < 1e-3


def test_sustainable_effort_reaches_equilibrium():
    """Test that a sustainable effort settles at the equilibrium `K (1 - effort farmers / r)`."""
    trajectory = HarvestingSystem(n_farmers=10, effort=0.05).prepare().simulate(horizon=100)
    assert trajectory.get_values('land/stock.n')[-1] == pytest.approx(500.0, rel=1e-3)
    assert trajectory.get_agents('village/farmers', 100).values['wealth'].min() > 0


def test_growth_holds_the_rate_and_the_capacity():
    """Test that the growth of the stock holds `r` and `K`, and the equilibrium follows `K` after `set_params`."""
    system = HarvestingSystem(n_farmers=10, effort=0.05).prepare().system_
    assert system.get_params()['land__growth__K'] == 1000.0
    trajectory = system.set_params(land__growth__K=2000.0).prepare().simulate(horizon=100)
    assert trajectory.get_values('land/stock.n')[-1] == pytest.approx(1000.0, rel=1e-3)
