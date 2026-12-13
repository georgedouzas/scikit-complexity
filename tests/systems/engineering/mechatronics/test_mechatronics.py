"""Test the `_mechatronics` module of `skcomplex.systems.engineering.mechatronics`."""

import numpy as np
import pytest

from skcomplex.core.errors import LabelError
from skcomplex.systems.engineering.mechatronics import DcMotorSystem, QuarterCarSystem

from ....conftest import _horizon


def test_dc_motor_settles_at_its_closed_form_speed():
    """Test that the angular velocity settles within 1% of `k V / (R b + k^2)`."""
    V, R, k, b = 12.0, 1.0, 0.5, 0.2
    trajectory = DcMotorSystem(V=V, R=R, k=k, b=b).prepare().simulate(horizon=_horizon(40, 0.05))
    speed = k * V / (R * b + k**2)
    assert trajectory.get_values("rotor.phi'")[-1] == pytest.approx(speed, rel=0.01)
    assert trajectory.get_values('winding.i')[-1] == pytest.approx(b * speed / k, rel=0.01)


def test_dc_motor_records_its_observables():
    """Test that the catalog entry of the motor records its speed and its current."""
    trajectory = DcMotorSystem().prepare().simulate(horizon=_horizon(20, 0.1))
    assert trajectory.get_values('speed')[-1] == pytest.approx(trajectory.get_values("rotor.phi'")[-1])
    assert trajectory.get_values('current')[-1] == pytest.approx(trajectory.get_values('winding.i')[-1])
    assert DcMotorSystem.get_field() == 'engineering/mechatronics'


def test_quarter_car_settles_at_the_step_height():
    """Test that the body and the wheel settle at the step height and the energy of the springs decays."""
    trajectory = QuarterCarSystem(height=0.05).prepare().simulate(horizon=_horizon(10, 0.01))
    assert trajectory.get_values('car.y1')[-1] == pytest.approx(0.05, abs=1e-4)
    assert trajectory.get_values('car.y2')[-1] == pytest.approx(0.05, abs=1e-4)
    settled = trajectory.times > 0.5
    suspension = 16000.0 * (trajectory.get_values('car.y1') - trajectory.get_values('car.y2')).ravel() ** 2 / 2
    tire = 160000.0 * (trajectory.get_values('car.y2').ravel() - 0.05) ** 2 / 2
    energy = (suspension + tire)[settled]
    assert energy[-1] < 1e-3 * energy[:100].max()
    assert np.mean(energy[-100:]) < np.mean(energy[:100])


def test_quarter_car_tire_reads_the_mass_of_the_wheel_on_the_suspension():
    """Test that a heavier wheel set on the suspension rises more slowly after the step of the road."""
    system = QuarterCarSystem().prepare().system_
    light = system.prepare().simulate(horizon=_horizon(0.52, 0.02)).get_values('car.y2')[-1]
    heavy = system.set_params(suspension__m2=10 * system.get_params()['suspension__m2'])
    assert heavy.prepare().simulate(horizon=_horizon(0.52, 0.02)).get_values('car.y2')[-1] < light


def test_quarter_car_records_its_energy():
    """Test that the catalog entry of the quarter car records the energy of its springs."""
    energy = QuarterCarSystem().prepare().simulate(horizon=_horizon(5, 0.05)).get_values('energy').ravel()
    assert energy[0] == 0.0
    assert energy[-1] < 1e-3 * energy.max()


@pytest.mark.parametrize(
    ('mass', 'message'),
    [('suspension.m9', "no parameter 'm9'"), ('suspensions.m2', 's.suspensions'), ('m2', "'<interaction>.<name>'")],
)
def test_quartercarsystem_forces_check_the_parameter_of_their_mass(mass, message):
    """Test that a force naming an unknown label or parameter for its mass raises a `LabelError` at `prepare`."""
    system = QuarterCarSystem().prepare().system_
    with pytest.raises(LabelError, match=message):
        system.set_params(tire__mass=mass).prepare()
