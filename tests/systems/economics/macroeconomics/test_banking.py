"""Test the `_banking` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.systems.economics.macroeconomics import FractionalReserveBankingSystem

from ..conftest import _run_observed


def test_fractional_reserve_money_multiplier():
    """Broad money settles at base money over the reserve ratio, and moves to the new multiplier when it changes."""
    trajectory = _run_observed(
        FractionalReserveBankingSystem(ratio=0.1, new_ratio=0.2, change_at=100.0, random_state=0).prepare().system_,
        200,
        observables=FractionalReserveBankingSystem(random_state=0).prepare().observables_,
    )
    np.testing.assert_allclose(trajectory.get_values('reserves'), 1000.0)
    assert trajectory.get_values('broad_money')[90:100].mean() == pytest.approx(10_000.0, rel=0.05)
    assert trajectory.get_values('broad_money')[190:].mean() == pytest.approx(5_000.0, rel=0.05)
    ratio = trajectory.get_values('reserve_ratio')
    assert ratio[99] == pytest.approx(0.1)
    assert ratio[-1] == pytest.approx(0.2)


def test_payments_hold_the_shares_of_payment():
    """Test that the payments hold `spending` and `repayment`, and that without repayments broad money never falls."""
    system = FractionalReserveBankingSystem(n_banks=2, n_customers=20, random_state=0).prepare().system_
    params = system.get_params()
    assert (params['payments__spending'], params['payments__repayment']) == (0.1, 0.05)
    system.set_params(payments__spending=0.0, payments__repayment=0.0)
    observables = FractionalReserveBankingSystem(random_state=0).prepare().observables_
    trajectory = _run_observed(system, 5, observables=observables)
    assert (np.diff(trajectory.get_values('broad_money')) >= -1e-9).all()
