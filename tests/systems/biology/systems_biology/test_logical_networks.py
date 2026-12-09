"""Test the `_logical_networks` module of `skcomplex.systems.biology.systems_biology`."""

import numpy as np

from skcomplex.systems.biology.systems_biology import GeneralizedLogicalNetworkSystem, PetriNetSystem
from skcomplex.systems.biology.systems_biology._logical_networks import POSITIVE_CIRCUIT

from ....conftest import _horizon


def test_negative_circuit_cycles_and_positive_circuit_settles():
    """Test Thomas's rules: a negative circuit keeps cycling through its states, a positive one stops in a state."""
    cycle = GeneralizedLogicalNetworkSystem().set_params(random_state=0).prepare().simulate(horizon=_horizon(100, 0.5))
    levels = np.c_[cycle.get_values('x.level'), cycle.get_values('y.level')]
    assert levels.min() == 0
    assert levels[:, 0].max() == 2
    assert levels[:, 1].max() == 1
    assert len({tuple(state) for state in levels[100:]}) >= 3
    switch = (
        GeneralizedLogicalNetworkSystem(regulations=POSITIVE_CIRCUIT)
        .prepare()
        .system_.set_params(random_state=0)
        .prepare()
        .simulate(horizon=_horizon(50, 0.5))
    )
    final = switch
    assert (final.get_values('x.level')[-20:] == final.get_values('x.level')[-1]).all()
    assert (final.get_values('x.level')[-1], final.get_values('y.level')[-1]) in {(0.0, 1.0), (2.0, 0.0)}


def test_petri_net_keeps_its_place_invariant_and_integer_tokens():
    """Test that the gene of the Petri net is on or off, never both, and tokens stay nonnegative integers."""
    trajectory = PetriNetSystem().set_params(random_state=0).prepare().simulate(horizon=_horizon(100, 0.5))
    np.testing.assert_array_equal(trajectory.get_values('gene_on.x') + trajectory.get_values('gene_off.x'), 1.0)
    for place in ('mRNA', 'protein'):
        tokens = trajectory.get_values(f'{place}.x')
        assert np.all(tokens >= 0)
        np.testing.assert_array_equal(tokens, np.round(tokens))
