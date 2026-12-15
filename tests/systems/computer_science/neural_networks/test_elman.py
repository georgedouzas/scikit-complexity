"""Test the `_elman` module of `skcomplex.systems.computer_science.neural_networks`."""

import numpy as np
import pytest
import xarray as xr

from skcomplex.systems.computer_science.neural_networks import ElmanNetworkSystem


@pytest.mark.extra('learning')
@pytest.mark.slow
def test_elman_network_learns_the_temporal_xor():
    """Test that 200 epochs on the default stream predict the XOR bits and leave the random bits unpredictable."""
    system = ElmanNetworkSystem(random_state=0).prepare()
    trajectory = system.simulate(horizon=np.arange(201))
    np.testing.assert_allclose(trajectory.times, np.arange(201.0))
    assert set(system.bindings_) == {'net.inputs.x', 'net.outputs.target', 'solver/xor_error', 'solver/random_error'}
    assert trajectory.get_values('solver/xor_error')[-1] < 0.05
    assert trajectory.get_values('solver/random_error')[-1] > 0.2
    loss = trajectory.get_values('solver/loss')
    assert loss[-1] < loss[0]


@pytest.mark.extra('learning')
@pytest.mark.slow
def test_elman_network_with_elman_original_rule():
    """Test that a truncation of one step, Elman's original rule, still predicts the XOR bits better."""
    trajectory = ElmanNetworkSystem(truncation=1, random_state=0).prepare().simulate(horizon=500)
    assert trajectory.get_values('solver/xor_error')[-1] < trajectory.get_values('solver/random_error')[-1]


@pytest.mark.extra('learning')
def test_get_default_data_holds_one_window_per_third_bit():
    """Test that the default data hold the 996 windows of 12 bits that start at every third bit of 3000 bits."""
    data = ElmanNetworkSystem(random_state=0).prepare()._get_default_data()
    assert dict(data['net.inputs.x'].sizes) == {'sample': 996, 'step': 12, 'member': 1}
    assert dict(data['net.outputs.target'].sizes) == {'sample': 996, 'step': 12, 'member': 1}
    np.testing.assert_array_equal(data['net.outputs.target'][:, :-1], data['net.inputs.x'][:, 1:])


@pytest.mark.extra('learning')
def test_prepare_trains_on_the_data_of_the_user():
    """Test that windows the user gives, whose next bit is always 1, replace the stream, so every bit is predicted."""
    default = ElmanNetworkSystem(random_state=0).prepare()._get_default_data().isel(sample=slice(0, 300))
    data = default.assign({'net.outputs.target': xr.ones_like(default['net.outputs.target'])})
    system = ElmanNetworkSystem(random_state=0).prepare(data)
    trajectory = system.simulate(horizon=30)
    assert system.bindings_['net.outputs.target'][1] == 'drive'
    assert trajectory.get_values('solver/random_error')[-1] < 0.05
    assert trajectory.get_values('solver/xor_error')[-1] < 0.05
