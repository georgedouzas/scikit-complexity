"""Test the `_net_energy` module of `skcomplex.systems.physics.climate`."""

import numpy as np

from skcomplex.systems.physics.climate import EnergyReturnSystem

from ...conftest import _peak, _run_monitored


def test_energy_return_net_energy_peaks_before_gross_energy():
    """Test that the net energy per person peaks before the net energy, which peaks before the gross energy."""
    trajectory = _run_monitored(EnergyReturnSystem().prepare().system_, 1.0, 250, EnergyReturnSystem())
    gross = _peak(trajectory, 'energy.gross_energy')
    net = _peak(trajectory, 'energy.net_energy')
    per_capita = _peak(trajectory, 'energy.net_per_capita')
    assert per_capita < net < gross
    np.testing.assert_allclose(
        trajectory.get_values('energy.energy_cost') + trajectory.get_values('energy.net_energy'),
        trajectory.get_values('energy.gross_energy'),
    )
    assert trajectory.get_values('energy.eroi')[-1] < trajectory.get_values('energy.eroi')[0] / 2


def test_energy_return_holds_its_rates_on_the_flows():
    """Test that the reinvestment and the birth rate are parameters of the flows, set by nested name."""
    built = EnergyReturnSystem(reinvestment=0.2, birth_rate=0.02).prepare().system_
    params = built.get_params()
    assert (params['flows__reinvestment'], params['flows__birth_rate']) == (0.2, 0.02)
    assert 'energy__reinvestment' not in params
    idle = (
        built.set_params(flows__reinvestment=0.0)
        .prepare()
        .simulate(horizon=np.arange(11.0))
        .get_values('energy.capacity')
    )
    assert np.all(np.diff(idle) < 0)
