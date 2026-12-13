"""Test the `_continuum` module of `skcomplex.systems.engineering.traffic`."""

import numpy as np
import pytest

from skcomplex.systems.engineering.traffic import (
    GktTrafficSystem,
    KernerKonhauserSystem,
    LighthillWhithamRichardsSystem,
    PayneSystem,
)

from ....conftest import _horizon


def test_lighthill_whitham_richards_shock_speed():
    """Test that the shock between free and queued traffic moves at the Rankine-Hugoniot speed."""
    trajectory = LighthillWhithamRichardsSystem().prepare().simulate(horizon=_horizon(1, 0.05))
    density = trajectory.get_values('road.rho')[-1]
    centers = (np.arange(200) + 0.5) / 200
    assert centers[np.argmax(np.diff(density))] == pytest.approx(0.5 + (1 - 1.1), abs=0.01)


def test_payne_conserves_cars_and_keeps_equilibrium():
    """Test that the Payne system conserves the cars and keeps uniform flow at the equilibrium speed."""
    trajectory = PayneSystem(n_cells=50).prepare().simulate(horizon=_horizon(0.5, 0.1))
    assert trajectory.get_values('road.rho').sum(axis=1) == pytest.approx(
        np.full(6, trajectory.get_values('road.rho')[0].sum()),
    )
    uniform = PayneSystem(n_cells=50, bump=0.0).prepare().simulate(horizon=_horizon(0.5, 0.1))
    assert np.ptp(uniform.get_values('road.q')[-1]) < 1e-12


def test_kerner_konhauser_forms_a_cluster():
    """Test that a small bump of density grows into a dense cluster while the cars are conserved."""
    trajectory = KernerKonhauserSystem().prepare().simulate(horizon=_horizon(40, 10))
    density = trajectory.get_values('road.rho')
    assert density[-1].max() > 0.35
    assert density.sum(axis=1)[-1] == pytest.approx(density.sum(axis=1)[0])


@pytest.mark.slow
def test_gkt_traffic_forms_stop_and_go_waves_at_unstable_densities():
    """Test that a perturbation decays in light traffic and grows into clusters with upstream-moving fronts."""
    light = np.asarray(
        GktTrafficSystem(density=15.0, amplitude=10.0)
        .prepare()
        .simulate(horizon=np.arange(61) * 0.016666666667)
        .get_values('road.rho'),
    )
    assert np.ptp(light[-1]) < 0.5 * np.ptp(light[0])
    density = np.asarray(
        GktTrafficSystem().prepare().simulate(horizon=np.arange(61) * 0.016666666667).get_values('road.rho'),
    )
    assert np.ptp(density[-1]) > 20.0
    assert density.sum(axis=1)[-1] == pytest.approx(density.sum(axis=1)[0])
    spacing, lag = 10.0 / 200, 10
    shifts = []
    for earlier, later in zip(density[30:-lag], density[30 + lag :], strict=True):
        correlation = np.fft.irfft(np.conj(np.fft.rfft(earlier - earlier.mean())) * np.fft.rfft(later - later.mean()))
        shift = int(np.argmax(correlation))
        shifts.append((shift - 200 if shift > 100 else shift) * spacing)
    velocity = np.mean(shifts) / (lag / 60)
    assert -25.0 <= velocity <= -10.0


def test_continuum_roads_hold_their_parameters_on_the_interactions():
    """Test that the speeds, densities, and times are parameters of the interactions, set by nested name."""
    lighthill = LighthillWhithamRichardsSystem(n_cells=20, vmax=2.0).prepare().system_
    assert lighthill.get_params()['density__vmax'] == 2.0
    assert 'road__vmax' not in lighthill.get_params()
    payne = PayneSystem(n_cells=20, tau=0.25).prepare().system_.get_params()
    assert (payne['flow__tau'], payne['flow__rho_max']) == (0.25, 1.0)
    kerner = KernerKonhauserSystem(n_cells=20, c0=0.5).prepare().system_.get_params()
    assert (kerner['flow__c0'], kerner['relaxation__V0'], kerner['viscosity__mu']) == (0.5, 1.0, 0.2)
    gkt = GktTrafficSystem(n_cells=20, gamma=1.0).prepare().system_
    assert gkt.get_params()['flow__gamma'] == 1.0
    still = (
        lighthill.set_params(density__vmax=0.0).prepare().simulate(horizon=_horizon(0.2, 0.1)).get_values('road.rho')
    )
    np.testing.assert_allclose(still[-1], still[0])
