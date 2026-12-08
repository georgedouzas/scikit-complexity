"""Test the `_contagion` module of `skcomplex.systems.economics.finance`."""

import numpy as np
import pytest

from skcomplex.systems.economics.finance import (
    DebtrankSystem,
)

from ..conftest import _agents, _run


def test_debtrank_spreads_distress_once_through_the_loans():
    """Test DebtRank on two banks by hand, and that every bank ends inactive or undistressed in a random network."""
    pair = _run(
        DebtrankSystem(liabilities=[[0.0, 5.0], [0.0, 0.0]], capital=[10.0, 10.0], random_state=0).prepare().system_,
        5,
        observables=DebtrankSystem(random_state=0).prepare().observables_,
    )
    assert np.allclose(_agents(pair, 'banks', 5)['h'], [1.0, 0.5])
    assert pair.get_values('value_at_risk')[-1] - pair.get_values('value_at_risk')[0] == pytest.approx(0.5)
    network = _run(
        DebtrankSystem(random_state=0).prepare().system_,
        10,
        observables=DebtrankSystem(random_state=0).prepare().observables_,
    )
    assert np.all(np.diff(network.get_values('value_at_risk')) >= 0)
    assert network.get_values('value_at_risk')[-1] <= 1.0
    assert set(_agents(network, 'banks', 10)['status'].tolist()) <= {0.0, 2.0}


def test_debtrank_exposes_the_drawn_exposures_that_reproduce_its_cascade():
    """Test that `liabilities_` and `capital_` given back to DebtRank give the same distress at every frame."""
    drawn = DebtrankSystem(random_state=1).prepare()
    assert drawn.liabilities_.shape == (10, 10)
    assert drawn.capital_.shape == (10,)
    given = DebtrankSystem(
        liabilities=drawn.liabilities_.tolist(),
        capital=drawn.capital_.tolist(),
        random_state=1,
    ).prepare()
    first, second = drawn.simulate(horizon=10), given.simulate(horizon=10)
    for frame in range(len(first.times)):
        np.testing.assert_array_equal(_agents(first, 'banks', frame)['h'], _agents(second, 'banks', frame)['h'])
