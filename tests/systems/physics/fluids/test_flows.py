"""Test the `_flows` module of `skcomplex.systems.physics.fluids`."""

import numpy as np

from skcomplex.systems.physics.fluids import RayleighBenardSystem, ShallowWaterSystem

from ....conftest import _horizon


def test_shallow_water_holds_gravity_on_the_momentum():
    """Test that gravity is a parameter of the momentum, so water without it stays still."""
    built = ShallowWaterSystem(n_cells=20, g=9.81).prepare().system_
    assert built.get_params()['momentum__g'] == 9.81
    still = built.set_params(momentum__g=0.0).prepare().simulate(horizon=_horizon(0.1, 0.05)).get_values('channel.h')
    np.testing.assert_allclose(still[-1], still[0])


def test_rayleigh_benard_holds_its_numbers_on_the_buoyancy():
    """Test that the Rayleigh and Prandtl numbers are parameters of the buoyancy, set by nested name."""
    params = RayleighBenardSystem(shape=(8, 8), Ra=800.0, random_state=0).prepare().system_.get_params()
    assert (params['buoyancy__Ra'], params['buoyancy__Pr'], params['viscosity__coefficient']) == (800.0, 1.0, 1.0)
