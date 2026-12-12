"""Test the `_fully_connected_spins` module of `skcomplex.systems.physics.statistical_mechanics`."""

import numpy as np
import pytest
from scipy.optimize import brentq

from skcomplex.systems.physics.statistical_mechanics import CurieWeissSystem, SherringtonKirkpatrickSystem


def spontaneous_magnetization(temperature):
    """Return the positive root of `m = tanh(m / T)`, the Curie-Weiss magnetization for `J = 1`."""
    return brentq(lambda m: m - np.tanh(m / temperature), 1e-6, 1.0)


@pytest.mark.parametrize('temperature', [0.5, 2.0])
def test_curie_weiss_magnetization(temperature):
    """Test that 2000 spins order at `T = 0.5 J` as `m = tanh(m J / T)` predicts and stay disordered at `T = 2 J`."""
    system = CurieWeissSystem(n_spins=2000, temperature=temperature, random_state=1).prepare()
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(31.0))
    magnetization = np.abs(trajectory.get_values('magnetization')[10:]).mean()
    if temperature < 1:
        assert abs(magnetization - spontaneous_magnetization(temperature)) < 0.02
    else:
        assert magnetization < 0.05


def test_sherrington_kirkpatrick_energy_and_freezing():
    """Test that the energy above `T_c` is `-1 / (2 T)` and that below `T_c` the spins freeze with no magnetization."""
    frozen = []
    for temperature in (2.0, 0.3):
        system = SherringtonKirkpatrickSystem(n_spins=200, temperature=temperature, random_state=0).prepare()
        couplings = system.system_.interactions[0].couplings
        trajectory = system.simulate(horizon=np.arange(101.0))
        spins = trajectory.get_values('spins.spin')[50:]
        energy = -0.5 * np.einsum('ti,ij,tj->t', spins, couplings, spins).mean() / 200
        frozen.append(np.mean(spins.mean(axis=0) ** 2))
        if temperature > 1:
            assert abs(energy + 1 / (2 * temperature)) < 0.03
        else:
            assert energy < -0.65
    assert frozen[0] < 0.1
    assert frozen[1] > 0.6


def test_curie_weiss_records_one_frame_per_sweep():
    """Test that a Curie-Weiss run over whole times records one frame per unit of time, one sweep."""
    trajectory = CurieWeissSystem(n_spins=10, random_state=0).prepare().simulate(horizon=np.arange(31))
    np.testing.assert_allclose(trajectory.times, np.arange(31.0))
