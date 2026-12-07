"""Test the `_labour` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.markets import LabourMarketSystem


def test_labour_market_flow_balance():
    """Unemployment settles at s / (s + f) and every hire takes an offer of the same step."""
    separation = 0.05
    trajectory = (
        LabourMarketSystem(n_workers=150, n_firms=30, separation=separation, random_state=0)
        .prepare()
        .simulate(
            until=150,
        )
    )
    window = slice(50, None)
    finding = np.nansum(trajectory.get_values('labour.volume')[window]) / np.nansum(
        trajectory.get_values('searching')[window],
    )
    unemployment = trajectory.get_values('unemployment')[window].mean()
    assert 0.05 < finding < 0.95
    assert abs(unemployment - separation / (separation + finding)) < 0.03
    workers = trajectory.get_agents('workers', 150)
    hired = workers.values['hired'] >= 0
    assert hired.sum() > 50
    np.testing.assert_array_equal(workers.values['hired'][hired], workers.values['offer'][hired])


def test_offers_hold_the_parameters_of_firms_and_workers():
    """Test that the offers hold the wage range and the separation rate, and that without separations no job is
    lost.
    """
    system = LabourMarketSystem(n_workers=40, n_firms=10, random_state=0).prepare().system_
    params = system.get_params()
    assert (params['offers__low_wage'], params['offers__separation']) == (0.5, 0.05)
    trajectory = system.set_params(offers__separation=0.0).prepare().simulate(until=20)
    assert (np.diff(trajectory.get_values('unemployment')) <= 1e-12).all()


def test_offers_reject_a_wage_range_that_is_reversed():
    """Test that a lowest wage offer above the highest raises a validation error."""
    with pytest.raises(ValidationError, match='low_wage <= high_wage'):
        LabourMarketSystem(low_wage=2.0, high_wage=1.0).prepare()
