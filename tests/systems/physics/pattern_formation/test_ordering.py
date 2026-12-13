"""Test the `_ordering` module of `skcomplex.systems.physics.pattern_formation`."""

import numpy as np
import pytest

from skcomplex.core.analysis import spectrum
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.solvers import SDESolver, SplitSolver
from skcomplex.core.systems import System
from skcomplex.systems.physics.pattern_formation import AllenCahnSystem, CahnHilliardSystem
from skcomplex.systems.physics.pattern_formation._ordering import LandauEnergyInteraction, PhaseFieldElement

from ....conftest import _horizon


def test_phase_field_holds_its_order_parameter_without_interactions():
    """Test that a phase field without interactions keeps its order parameter."""
    phi = np.linspace(-1.0, 1.0, 8)
    field = PhaseFieldElement('mixture', phi=phi, space=LatticeSpace((8,)))
    trajectory = System(elements=[field]).prepare().simulate(horizon=_horizon(1, 0.5))
    np.testing.assert_allclose(trajectory.get_values('mixture.phi')[-1], phi)


def _run(conserved):
    """Return the order parameter of a periodic line relaxing in the Landau free energy."""
    phi = 0.1 * np.sin(2 * np.pi * np.arange(32) / 32) + 0.2
    field = PhaseFieldElement('mixture', phi=phi, space=LatticeSpace((32,), spacing=0.5))
    energy = LandauEnergyInteraction('energy', target='mixture', kappa=0.5, conserved=conserved)
    system = System(elements=[field], interactions=[energy])
    return system.prepare().simulate(horizon=np.arange(41.0)).get_values('mixture.phi')


def test_non_conserved_field_falls_into_the_nearer_well():
    """Test that a non-conserved field everywhere positive relaxes to the well at 1."""
    np.testing.assert_allclose(_run(conserved=False)[-1], 1.0, atol=1e-3)


def test_conserved_field_keeps_its_mean():
    """Test that a conserved field keeps the mean of the order parameter while it relaxes."""
    phi = _run(conserved=True)
    assert phi[-1].mean() == pytest.approx(phi[0].mean(), rel=1e-9)


def _mean_domain_size(field):
    """Return the domain size `2 pi / <k>` of a field from the mean wavenumber of its structure factor."""
    factor = spectrum(field - field.mean(), kind='structure-factor')
    return 2 * np.pi * factor.power.sum() / (factor.wavenumbers * factor.power).sum()


def test_allen_cahn_does_not_conserve_the_order_parameter():
    """Test that System A from an off-critical mean relaxes to the uniform phase of its sign."""
    system = AllenCahnSystem(
        shape=(32, 32),
        length=32.0,
        mean=0.1,
        solver=SplitSolver(method='etdrk4', dt=0.2),
        random_state=0,
    )
    phi = system.prepare().simulate(horizon=_horizon(100, 20)).get_lattice('mixture.phi')
    np.testing.assert_allclose(phi[-1], 1.0, atol=1e-3)


@pytest.mark.slow
def test_cahn_hilliard_conserves_the_mean_and_coarsens_as_t_one_third():
    """Test that System B keeps the mean of the order parameter and its domains grow as t^(1/3)."""
    system = CahnHilliardSystem(shape=(64, 64), length=64.0, mean=0.1, random_state=0)
    trajectory = system.prepare().simulate(_horizon(1000, 100))
    phi = trajectory.get_lattice('mixture.phi')
    np.testing.assert_allclose(phi.mean(axis=(1, 2)), phi[0].mean(), atol=1e-10)
    assert np.abs(phi[-1]).max() > 0.9
    sizes = [_mean_domain_size(field) for field in phi[1:]]
    exponent = np.polyfit(np.log(trajectory.times[1:]), np.log(sizes), 1)[0]
    assert exponent == pytest.approx(1 / 3, abs=0.08)


def test_cahn_hilliard_with_temperature_keeps_the_mean_under_conserved_noise():
    """Test that thermal System B keeps the mean of the order parameter while its noise roughens the field."""
    system = CahnHilliardSystem(
        shape=(16, 16),
        length=16.0,
        mean=0.2,
        temperature=0.05,
        solver=SDESolver(dt=0.02),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=_horizon(20, 5))
    phi = trajectory.get_lattice('mixture.phi')
    np.testing.assert_allclose(phi.mean(axis=(1, 2)), phi[0].mean(), rtol=1e-9)
    assert system.system_.elements[0].space.discretization == 'finite-difference'
    deterministic = CahnHilliardSystem(shape=(16, 16), length=16.0, mean=0.2, random_state=0).prepare().system_
    assert deterministic.elements[0].space.discretization == 'spectral'
    assert np.abs(phi[-1] - phi[0]).max() > 0.1


def test_cahn_hilliard_holds_its_temperature_on_the_noise():
    """Test that the temperature is a parameter of the thermal noise, set by nested name."""
    built = CahnHilliardSystem(shape=(8, 8), temperature=0.01, random_state=0).prepare().system_
    assert built.get_params()['noise__temperature'] == 0.01
