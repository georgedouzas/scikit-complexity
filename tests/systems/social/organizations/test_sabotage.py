"""Test the `_sabotage` module of `skcomplex.systems.social.organizations`."""

import numpy as np

from skcomplex.systems.social.organizations import (
    InsiderSabotageSystem,
)

from ..conftest import _run, _values


def test_insider_risk_falls_with_turnover():
    """Test that a higher turnover keeps the mean risk of sabotage lower after one year."""
    risks = [
        _values(_run(InsiderSabotageSystem(turnover=turnover, random_state=0), 365), 'employees', 'risk').mean()
        for turnover in (0.1, 3.0)
    ]
    assert risks[1] < risks[0]


def test_insider_risk_holds_the_affect_of_every_employee():
    """Test that the risk holds the affect of every employee, which raises every risk by as much after `set_params`."""
    system = InsiderSabotageSystem(n_employees=8, random_state=0).prepare().system_
    assert np.shape(system.get_params()['risk__affect']) == (8,)
    calm = _values(
        system.set_params(risk__affect=np.zeros(8), random_state=0).prepare().simulate(horizon=1),
        'employees',
        'risk',
    )
    upset = _values(
        system.set_params(risk__affect=np.ones(8), random_state=0).prepare().simulate(horizon=1),
        'employees',
        'risk',
    )
    np.testing.assert_allclose(upset - calm, 1.0)
