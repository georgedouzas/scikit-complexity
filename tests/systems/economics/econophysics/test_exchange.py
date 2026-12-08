"""Test the `_exchange` module of `skcomplex.systems.economics.econophysics`."""

import json
from importlib.resources import files

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.econophysics import BoltzmannWealthSystem

from ..conftest import _agents, _run

RECORDED_SWEEPS = 'recorded_boltzmann_wealth_sweeps.json'


def _wealth(trajectory, frames):
    """Return the wealth of the traders at each frame, one row per frame."""
    return np.array([trajectory.get_agents('traders', frame).values['wealth'] for frame in frames])


@pytest.mark.parametrize('update', ['random-sequential', 'random-site'])
def test_boltzmann_wealth_stays_constant(update):
    """Test that the total wealth of all traders equals its initial value at every frame under both updates."""
    trajectory = BoltzmannWealthSystem(n_agents=100, update=update, random_state=0).prepare().simulate(horizon=50)
    totals = {float(total) for total in _wealth(trajectory, range(51)).sum(axis=1)}
    assert totals == {100.0}


def test_kinetic_wealth_exchange_conserves_money_and_approaches_an_exponential():
    """Test that random money exchange keeps the total constant and approaches the exponential distribution."""
    trajectory = _run(BoltzmannWealthSystem(n_agents=200), 200)
    totals = {float(_agents(trajectory, 'traders', frame)['wealth'].sum()) for frame in range(201)}
    assert totals == {200.0}
    wealth = np.concatenate([_agents(trajectory, 'traders', frame)['wealth'] for frame in range(100, 201, 10)])
    for k in (1, 2, 3):
        assert np.mean(wealth >= k) == pytest.approx(0.5**k, abs=0.06)
    assert np.var(wealth) == pytest.approx(2.0, rel=0.25)


def test_boltzmann_wealth_sweeps_keep_the_recorded_run():
    """Test that the default sweep repeats the wealth trajectory recorded before the pair exchange was added."""
    recorded = np.array(json.loads((files(__package__) / RECORDED_SWEEPS).read_text()))
    trajectory = BoltzmannWealthSystem(n_agents=50, random_state=0).prepare().simulate(horizon=100)
    np.testing.assert_array_equal(_wealth(trajectory, range(101)), recorded)


def test_boltzmann_wealth_pair_exchange_reaches_the_geometric_law():
    """Test that the pair exchange leaves half the agents broke and a quarter with one unit, the geometric law."""
    system = BoltzmannWealthSystem(n_agents=500, update='random-site', random_state=0)
    wealth = _wealth(system.prepare().simulate(horizon=2000), range(1000, 2001))
    assert np.mean(wealth == 0) == pytest.approx(0.5, abs=0.02)
    assert np.mean(wealth == 1) == pytest.approx(0.25, abs=0.02)


def test_boltzmann_wealth_rejects_an_unknown_update():
    """Test that an unknown update raises an error that names the two updates."""
    with pytest.raises(ValidationError, match=r"'random-sequential'.*'random-site'"):
        BoltzmannWealthSystem(update='pair').prepare()
