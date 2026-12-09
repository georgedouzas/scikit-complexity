"""Test the `_reactors` module of `skcomplex.systems.chemistry.kinetics`."""

import numpy as np

from skcomplex.systems.chemistry.kinetics import CatalystPelletSystem, PulsedElectrochemicalReactorSystem

from ....conftest import _horizon
from .conftest import _run


def test_catalyst_pellet_is_bistable():
    """Test that a catalyst pellet settles on a reacting or an inhibited state depending on its start."""
    reacting = _run(CatalystPelletSystem(c=0.0), until=200.0, dt=10.0)
    inhibited = _run(CatalystPelletSystem(c=1.0), until=200.0, dt=10.0)
    for trajectory in (reacting, inhibited):
        c = trajectory.get_values('pellet.c')[-1]
        assert abs(0.1 * (1 - c) - 10.0 * c / (1 + 20.0 * c) ** 2) < 1e-6
    assert reacting.get_values('pellet.c')[-1] < 0.05
    assert inhibited.get_values('pellet.c')[-1] > 0.5


def test_pulsed_electrochemical_reactor_follows_the_pulses():
    """Test that every pulse raises the overpotential and depletes the reactant, and the response becomes periodic."""
    trajectory = _run(PulsedElectrochemicalReactorSystem(), until=100.0, dt=0.5)
    times, eta, c = trajectory.times, trajectory.get_values('electrode.eta'), trajectory.get_values('electrode.c')
    starts, ends, recovered = (np.isin(times, 10.0 * np.arange(6) + phase) for phase in (0.0, 2.0, 9.5))
    assert (eta[ends] > eta[starts]).all()
    assert (c[ends] < c[starts]).all()
    assert (c[recovered] > c[ends]).all()
    assert np.isclose(c[times == 99.5][0], c[times == 89.5][0], atol=1e-3)


def test_catalyst_pellet_holds_its_constants_on_the_transfer_and_the_reaction():
    """Test that the constants are parameters of the transfer and the reaction, set by name in the built system."""
    built = CatalystPelletSystem(h=0.2, k=5.0, K=10.0).prepare().system_
    params = built.get_params()
    assert (params['transfer__h'], params['reaction__k'], params['reaction__K']) == (0.2, 5.0, 10.0)
    assert 'pellet__k' not in params
    unreacted = built.set_params(reaction__k=0.0).prepare().simulate(horizon=_horizon(100, 100))
    assert np.isclose(unreacted.get_values('pellet.c')[-1], 1.0, atol=1e-3)
