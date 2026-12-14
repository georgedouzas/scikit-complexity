"""Test the `_echo_state` module of `skcomplex.systems.computer_science.neural_networks`."""

import numpy as np
import pytest

from skcomplex.systems.computer_science.neural_networks import EchoStateNetworkSystem

pytestmark = pytest.mark.extra('learning')


def test_echo_state_network_forgets_its_initial_state():
    """Test that two runs of the reservoir from different initial states converge, the echo state property."""
    system = EchoStateNetworkSystem(n_units=100, spectral_radius=0.9, random_state=0)
    first = system.prepare().simulate(horizon=200).get_values('units.r')
    other = np.random.default_rng(1).uniform(-1.0, 1.0, 100)
    second = system.prepare({'units.r': other}).simulate(horizon=200).get_values('units.r')
    distance = np.linalg.norm(first - second, axis=1)
    assert distance[-1] < 1e-6 * distance[0]
    assert np.all(np.diff(distance[::20]) < 0)


def test_echo_state_network_holds_its_leak_and_input_on_the_reservoir():
    """Test that the leak and the input are parameters of the reservoir map, set by nested name."""
    built = EchoStateNetworkSystem(n_units=20, leak=0.5, amplitude=2.0, random_state=0).prepare().system_
    params = built.get_params()
    assert (params['reservoir__leak'], params['reservoir__amplitude'], params['reservoir__frequency']) == (
        0.5,
        2.0,
        0.2,
    )
    assert 'units__leak' not in params
    frozen = built.set_params(reservoir__leak=1e-12).prepare().simulate(horizon=5).get_values('units.r')
    assert np.allclose(frozen[-1], frozen[0], atol=1e-9)


def test_echo_state_network_holds_the_input_weight_of_every_unit_on_the_reservoir():
    """Test that the reservoir holds the input weight of every unit, and units of no input weight stay silent."""
    built = EchoStateNetworkSystem(n_units=20, random_state=0).prepare().system_
    assert np.shape(built.get_params()['reservoir__w_in']) == (20,)
    built.set_params(reservoir__w_in=np.zeros(20), reservoir__weights=None)
    silent = built.prepare().simulate(horizon=30).get_values('units.r')
    assert np.abs(silent[-1]).max() < np.abs(silent[0]).max()
