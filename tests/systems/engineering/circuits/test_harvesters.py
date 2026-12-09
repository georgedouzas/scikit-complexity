"""Test the `_harvesters` module of `skcomplex.systems.engineering.circuits`."""

import numpy as np
import pytest

from skcomplex.core.errors import LabelError
from skcomplex.systems.engineering.circuits import VibrationEnergyHarvesterSystem

from ....conftest import _horizon


def test_vibration_energy_harvester_steady_response():
    """Test that the sprung mass settles on the amplitude of the linear response.

    The voltage follows the stroke.
    """
    trajectory = VibrationEnergyHarvesterSystem().prepare().simulate(horizon=_horizon(30, 0.01))
    m1, m2, k1, k2, b, A, omega = 40.0, 400.0, 2.0e5, 2.0e4, 1500.0, 0.01, 9.42
    stiffness = np.array(
        [
            [k1 + k2 - m1 * omega**2 + 1j * omega * b, -k2 - 1j * omega * b],
            [-k2 - 1j * omega * b, k2 - m2 * omega**2 + 1j * omega * b],
        ],
    )
    amplitude = abs(np.linalg.solve(stiffness, [k1 * A, 0.0])[1])
    sprung = trajectory.get_values('harvester.y2')[-1000:]
    assert np.ptp(sprung) / 2 == pytest.approx(amplitude, rel=0.01)
    stroke = trajectory.get_values('harvester.y2') - trajectory.get_values('harvester.y1')
    assert trajectory.get_values('voltage') == pytest.approx(10.0 * 4.0e-10 * 2.0e4 * stroke / 1.0e-8)


@pytest.mark.parametrize(
    ('mass', 'message'),
    [('suspension.m9', "no parameter 'm9'"), ('suspensions.m1', 's.suspensions'), ('m1', "'<interaction>.<name>'")],
)
def test_vibrationenergyharvestersystem_forces_check_the_parameter_of_their_mass(mass, message):
    """Test that a force naming an unknown label or parameter for its mass raises a `LabelError` at `prepare`."""
    system = VibrationEnergyHarvesterSystem().prepare().system_
    with pytest.raises(LabelError, match=message):
        system.set_params(road__mass=mass).prepare()
