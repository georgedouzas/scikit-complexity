"""Test the `_antiangiogenic` module of `skcomplex.systems.biology.oncology`."""

import numpy as np

from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.systems.biology.oncology import HahnfeldtSystem, VascularCorePeripherySystem

from ....conftest import _horizon

STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-8)


def _run(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF).prepare().simulate(np.arange(round(until / dt) + 1) * dt)


def test_hahnfeldt_approaches_the_equilibrium_volume():
    """Test that the untreated tumour and carrying capacity approach `(b/d)^(3/2)` within 1%."""
    trajectory = _run(HahnfeldtSystem(A=200.0, Vb=625.0, dose=0.0), until=100.0, dt=1.0)
    equilibrium = (5.85 / 0.00873) ** 1.5
    assert abs(trajectory.get_values('tumour.A')[-1] / equilibrium - 1) < 1e-2
    assert abs(trajectory.get_values('tumour.Vb')[-1] / equilibrium - 1) < 1e-2


def test_hahnfeldt_regresses_under_continuous_infusion():
    """Test that the inhibitor settles at `dose / dU` and that the vasculature and then the tumour regress."""
    trajectory = _run(HahnfeldtSystem(), until=30.0, dt=0.5)
    assert np.isclose(trajectory.get_values('tumour.U')[-1], 20.0 / 1.3, rtol=1e-4)
    assert np.all(np.diff(trajectory.get_values('tumour.Vb')) < 0)
    assert trajectory.get_values('tumour.A')[-1] < 0.05 * trajectory.get_values('tumour.A')[0]


def test_hahnfeldt_holds_its_rates_on_the_interactions():
    """Test that the rates are parameters of the interactions, which the built system sets by nested name."""
    built = HahnfeldtSystem(lambda1=0.2, xi_s=6.0, xi_i=0.01, a=0.5, du=1.0).prepare().system_
    params = built.get_params()
    assert (params['tumour_growth__lambda1'], params['stimulation__xi_s'], params['inhibition__xi_i']) == (
        0.2,
        6.0,
        0.01,
    )
    assert (params['pruning__k'], params['clearance__k']) == (0.5, 1.0)
    assert 'tumour__xi_s' not in params
    faster = built.set_params(clearance__k=2.0).prepare().simulate(horizon=_horizon(30, 0.5))
    assert np.isclose(faster.get_values('tumour.U')[-1], 20.0 / 2.0, rtol=1e-3)


def test_vascular_core_periphery_inhibitor_restrains_the_tumour():
    """Test that necrosis only accumulates and that the inhibitor keeps the radius, cells, and vessels far lower."""
    untreated = _run(VascularCorePeripherySystem(dose=0.0), until=60.0, dt=1.0)
    treated = _run(VascularCorePeripherySystem(), until=60.0, dt=1.0)
    assert np.all(np.diff(untreated.get_values('tumour.An')) >= 0)
    for column in ('tumour.Ar', 'tumour.Ap', 'tumour.Vbp'):
        assert treated.get_values(column)[-1] < 0.5 * untreated.get_values(column)[-1]
    assert (
        treated.get_values('tumour.Ap')[-1] + treated.get_values('tumour.Ac')[-1]
        < 1e-3 * untreated.get_values('tumour.Ap')[-1]
    )
