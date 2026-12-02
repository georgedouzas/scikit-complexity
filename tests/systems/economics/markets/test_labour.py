"""Test the `_labour` module of `skcomplex.systems.economics.markets`."""

import numpy as np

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
