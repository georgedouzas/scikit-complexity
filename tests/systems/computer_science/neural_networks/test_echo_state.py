"""Test the `_echo_state` module of `skcomplex.systems.computer_science.neural_networks`."""

import numpy as np

from skcomplex.systems.computer_science.neural_networks import EchoStateNetworkSystem


def test_echo_state_network_forgets_its_initial_state():
    """Test that two runs of the reservoir from different initial states converge, the echo state property."""
    system = EchoStateNetworkSystem(n_units=100, spectral_radius=0.9, random_state=0)
    first = system.prepare().simulate(until=200).get_values('units.r')
    other = np.random.default_rng(1).uniform(-1.0, 1.0, 100)
    second = system.prepare().simulate(until=200, initial_state={'units.r': other}).get_values('units.r')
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
    frozen = built.set_params(reservoir__leak=1e-12).prepare().simulate(until=5).get_values('units.r')
    assert np.allclose(frozen[-1], frozen[0], atol=1e-9)
