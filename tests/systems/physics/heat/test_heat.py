"""Test the `_heat` module of `skcomplex.systems.physics.heat`."""

import numpy as np
import pytest

from skcomplex.systems.physics.heat import HeatDiffusionSystem, HeatLShapeSystem, harmonic

from ....conftest import _horizon


@pytest.mark.parametrize(('boundary', 'kept'), [('zero-flux', True), ('periodic', True), ('fixed', False)])
def test_heat_diffusion_keeps_its_heat_unless_the_edges_are_held_cold(boundary, kept):
    """Test that insulated and periodic plates keep their total heat and a plate with cold edges loses it."""
    trajectory = HeatDiffusionSystem(shape=(16, 16), boundary=boundary).prepare().simulate(horizon=_horizon(20, 10))
    totals = trajectory.get_values('plate.u').sum(axis=1)
    assert bool(totals[-1] == pytest.approx(totals[0])) is kept


@pytest.mark.extra('finite-elements')
def test_heat_on_the_l_shape_relaxes_to_the_harmonic_temperature():
    """Test that the temperature of the L-shaped plate approaches the harmonic temperature of its edges."""
    system = HeatLShapeSystem(refine=2).prepare()
    trajectory = system.simulate(horizon=_horizon(4, 4))
    nodes = system.system_.elements[0].space.prepare().positions_
    exact = harmonic(nodes[:, 0], nodes[:, 1])
    assert np.abs(trajectory.get_values('plate.u')[-1] - exact).max() < 0.05


def test_heat_diffusion_reads_its_diffusivity_as_a_parameter():
    """Test that the compiled equation names the diffusivity of the conduction, which the built system sets."""
    built = HeatDiffusionSystem(D=0.5).prepare().system_
    assert built.get_params()['conduction__coefficient'] == 0.5
    assert 'coefficient_conduction' in str(built.prepare().simulate(horizon=0).problem.linear[0].coefficient)
