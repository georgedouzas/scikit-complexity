"""Test the `_household_demand` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.markets import HouseholdDemandSystem

from ..conftest import _run


def _totals(demand):
    """Return the total demand, expenditure, budgets, and utilities of a run of one price rise of 10 percent."""
    system = HouseholdDemandSystem(demand=demand, random_state=0).prepare().system_
    trajectory = _run(system, 1, observables=HouseholdDemandSystem(random_state=0).prepare().observables_)
    return trajectory


def test_household_demand_cobb_douglas_keeps_expenditure_and_hurts_the_poorest():
    """Test unit elasticity, constant expenditure, and the budget share of food.

    The poorest households also have the larger utility loss.
    """
    trajectory = _totals('cobb-douglas')
    demand, expenditure = trajectory.get_values('total_demand'), trajectory.get_values('total_expenditure')
    budgets = trajectory.get_values('demand.budget')[0]
    assert demand[1] / demand[0] == pytest.approx(1 / 1.1)
    assert expenditure[1] == pytest.approx(expenditure[0])
    assert expenditure[0] / budgets.sum() == pytest.approx(0.103, abs=0.005)
    loss = 1 - trajectory.get_values('households.utility')[1] / trajectory.get_values('households.utility')[0]
    poorest, richest = budgets < np.quantile(budgets, 0.2), budgets > np.quantile(budgets, 0.8)
    assert loss[poorest].mean() > loss[richest].mean()


def test_household_demand_elasticities_match_box_3_6():
    """Test that a price rise of 10 percent lowers demand by about 4 percent and raises expenditure by about 5."""
    trajectory = _totals('elasticity')
    demand, expenditure = trajectory.get_values('total_demand'), trajectory.get_values('total_expenditure')
    assert -0.05 < demand[1] / demand[0] - 1 < -0.035
    assert 0.045 < expenditure[1] / expenditure[0] - 1 < 0.06


def test_householddemand_system_rejects_an_unknown_demand():
    """Test that an unknown demand fails at prepare, naming the system and the parameter."""
    with pytest.raises(ValidationError, match="demand of the system 'model'"):
        HouseholdDemandSystem(demand='linear', label='model', random_state=0).prepare()


def test_household_demand_holds_the_change_of_the_price():
    """Test that the demand holds the change of the price, and the price follows it after `set_params`."""
    system = HouseholdDemandSystem(random_state=0).prepare().system_
    assert system.get_params()['demand__change'] == 0.1
    trajectory = _run(system.set_params(demand__change=0.5), 1)
    assert trajectory.get_values('households.price')[-1] == pytest.approx(1.5)


def test_household_demand_holds_the_budgets_of_the_households():
    """Test that the budgets and shares are parameters of the demand, which a new budget changes."""
    system = HouseholdDemandSystem(n_households=4, random_state=0).prepare().system_
    assert np.shape(system.get_params()['demand__budget']) == (4,)
    trajectory = _run(system.set_params(demand__budget=200.0, demand__alpha=0.5), 1)
    assert trajectory.get_values('households.expenditure')[-1] == pytest.approx(np.full(4, 100.0))
