"""Test the `_firms` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.systems.economics.macroeconomics import ToyFirmInvestmentSystem

from ..conftest import _agents, _run


def test_toy_firm_investment_keeps_its_accounting_identities():
    """Test that every firm produces in proportion to its capital, stays solvent, and sums to aggregate production."""
    trajectory = _run(
        ToyFirmInvestmentSystem(n_firms=50, random_state=0).prepare().system_,
        100,
        observables=ToyFirmInvestmentSystem(random_state=0).prepare().observables_,
    )
    for frame in (1, 50, 100):
        firms = _agents(trajectory, 'firms', frame)
        assert np.allclose(firms['Y'], 0.1 * firms['K'])
        assert np.all(firms['A'] >= 0)
        assert np.all(firms['B'] >= 0)
        assert trajectory.get_values('production')[frame] == pytest.approx(firms['Y'].sum())


def test_investment_holds_the_productivity():
    """Test that the investment holds `phi`, and production follows it after `set_params`."""
    system = ToyFirmInvestmentSystem(n_firms=10, random_state=0).prepare().system_
    assert system.get_params()['investment__phi'] == 0.1
    firms = _agents(_run(system.set_params(investment__phi=0.3), 3), 'firms', 3)
    assert np.allclose(firms['Y'], 0.3 * firms['K'])
