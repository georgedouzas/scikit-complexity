"""Test the `_gyres` module of `skcomplex.systems.physics.oceanography`."""

import numpy as np
import scipy.fft

from skcomplex.core.engine.backends import NumpyBackend
from skcomplex.systems.physics.oceanography import DoubleGyreSystem


def test_double_gyre_forms_western_intensified_gyres_in_sverdrup_balance():
    """Test that the wind spins up two gyres of opposite sign with western extrema and a Sverdrup interior."""
    trajectory = DoubleGyreSystem(random_state=0).prepare().simulate(horizon=np.arange(1001) * 0.4)
    frames = np.asarray(trajectory.get_values('psi'))
    psi, earlier = frames[-1].reshape(64, 64), frames[-11].reshape(64, 64)
    positions = (np.arange(64) + 0.5) / 64
    south, north = psi[:, :32], psi[:, 32:]
    assert south.max() > 0 > north.min()
    assert np.abs(south).max() == south.max()
    assert np.abs(north).max() == -north.min()
    for half in (south, north):
        column, _ = np.unravel_index(np.argmax(np.abs(half)), half.shape)
        assert positions[column] < 0.2
    interior = (positions > 0.4) & (positions < 0.8)
    for row in (16, 48):
        sverdrup = 1e-5 * 2 * np.pi * np.sin(2 * np.pi * positions[row]) * (1 - positions)
        error = np.abs(psi[interior, row] - sverdrup[interior]).max() / np.abs(sverdrup[interior]).max()
        assert error < 0.1
    assert np.abs(psi - earlier).max() < 1e-3 * np.abs(psi).max()


def test_double_gyre_inverts_its_vorticity_once_per_rate(monkeypatch):
    """Test that a rate of the gyres solves for the streamfunction once, however many stencils read it."""
    solves = []
    transform = scipy.fft.dstn
    monkeypatch.setattr(scipy.fft, 'dstn', lambda *args, **kwargs: solves.append(1) or transform(*args, **kwargs))
    problem = DoubleGyreSystem(n_sites=16, backend=NumpyBackend()).prepare().system_._problem
    problem.drift(0.0, problem.initial_state, problem.initial_parameters)
    assert len(solves) == 1


def test_double_gyre_wind_drives_the_vorticity_at_its_curl_per_site_after_set_params():
    """Test that the vorticity at rest grows at the curl of the wind, one value per site, set after the build."""
    built = DoubleGyreSystem(n_sites=4, backend=NumpyBackend()).prepare().system_
    curl = np.arange(16.0)
    problem = built.set_params(wind__curl=curl).prepare()._problem
    rates = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
    entry = problem.states.get_entry('basin.zeta')
    np.testing.assert_allclose(rates[entry.start : entry.start + 16], curl, atol=1e-12)
