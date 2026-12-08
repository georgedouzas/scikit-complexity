"""Test the `_wealth` module of `skcomplex.systems.economics.finance`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.systems.economics.finance import (
    BouchaudMezardWealthSystem,
)

from ..conftest import _run


def test_bouchaud_mezard_exchange_conserves_and_equalizes_wealth():
    """Test that exchange without returns conserves and equalizes the wealth.

    The total is conserved and the wealth relaxes to the mean at rate `J N / (N - 1)`.
    """
    wealth = np.linspace(0.5, 1.5, 20)
    trajectory = _run(
        BouchaudMezardWealthSystem(n_agents=20, sigma=0.0, wealth=wealth).prepare().system_,
        1.0,
        dt=0.1,
        observables=BouchaudMezardWealthSystem().prepare().observables_,
    )
    final = trajectory.get_values('agents.W')[-1]
    assert final.sum() == pytest.approx(20.0)
    assert np.allclose(final - 1.0, (wealth - 1.0) * np.exp(-20 / 19), atol=2e-3)
    noisy = _run(
        BouchaudMezardWealthSystem(n_agents=20).prepare().system_,
        1.0,
        dt=0.1,
        observables=BouchaudMezardWealthSystem().prepare().observables_,
    ).get_values('agents.W')
    assert np.all(noisy > 0)


def test_bouchaud_mezard_exchanges_with_the_mean():
    """Test that the agents exchange with the group mean as with the complete-graph Laplacian, conserving wealth."""
    wealth = np.random.default_rng(0).uniform(0.5, 1.5, 50)
    built = BouchaudMezardWealthSystem(n_agents=50, sigma=0.0, wealth=wealth).prepare().system_
    observables = BouchaudMezardWealthSystem().prepare().observables_
    mean_field = PassCompiler(observables=observables).prepare(built).apply().problem_
    built = (
        BouchaudMezardWealthSystem(n_agents=50, graph=nx.complete_graph(50), sigma=0.0, wealth=wealth).prepare().system_
    )
    observables = BouchaudMezardWealthSystem().prepare().observables_
    complete = PassCompiler(observables=observables).prepare(built).apply().problem_
    exchange = mean_field.drift(0.0, mean_field.initial_state, mean_field.initial_parameters)
    np.testing.assert_allclose(
        exchange,
        complete.drift(0.0, complete.initial_state, complete.initial_parameters),
        atol=1e-12,
    )
    assert abs(exchange.sum()) < 1e-12


def test_bouchaud_mezard_holds_its_rates_on_the_returns_and_the_exchange():
    """Test that the volatility and the exchange rate are parameters of the interactions, not of the savers."""
    built = BouchaudMezardWealthSystem(n_agents=5, J=2.0, sigma=0.0, random_state=0).prepare().system_
    params = built.get_params()
    assert (params['returns__sigma'], params['exchange__J'], params['exchange__degree']) == (0.0, 2.0, 4)
    assert 'agents__J' not in params
    still = built.set_params(exchange__J=0.0).prepare().simulate(horizon=np.arange(2.0)).get_values('agents.W')
    assert np.allclose(still[-1], still[0])
