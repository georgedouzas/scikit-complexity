"""Test the `_collective` module of `skcomplex.systems.physics.active_matter`."""

import numpy as np
import pytest

from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.solvers import LammpsSolver, SDESolver, SymplecticSolver
from skcomplex.core.systems import System
from skcomplex.systems.general.elements import PointElement
from skcomplex.systems.physics.active_matter import (
    CuckerSmaleFlockingSystem,
    LivingCrystalsSystem,
    MotilityInducedPhaseSeparationSystem,
    TonerTuSystem,
)
from skcomplex.systems.physics.active_matter._collective import SoftSphereInteraction
from skcomplex.systems.physics.common.particles import LAMMPS_FIXES, LAMMPS_PAIRS

from ....conftest import _horizon


def _pair(interaction, distance, solver):
    """Return a system of two particles at a distance with one pair interaction."""
    return System(
        elements=[PointElement('pair', x=np.array([[0.0, 0.0], [distance, 0.0]]), n_members=2)],
        interactions=[interaction],
        space=ContinuousSpace(n_dim=2),
        solver=solver,
    )


@pytest.mark.parametrize(
    'solver',
    [
        SymplecticSolver(dt=0.001),
        pytest.param(
            LammpsSolver(dt=0.001, pairs=LAMMPS_PAIRS, fixes=LAMMPS_FIXES),
            marks=pytest.mark.extra('physics-particles'),
        ),
    ],
    ids=['native', 'lammps'],
)
def test_soft_spheres_repel_inside_contact(solver):
    """Test that overlapping soft spheres move apart and stop interacting beyond contact."""
    soft = SoftSphereInteraction('soft', target='pair', cutoff=1.0, k=50.0, inertia=True)
    trajectory = _pair(soft, 0.8, solver).prepare().simulate(horizon=1)
    separation = np.linalg.norm(trajectory.get_values('pair.x')[:, 1] - trajectory.get_values('pair.x')[:, 0], axis=1)
    assert separation[-1] > 1.0
    assert np.allclose(np.diff(separation[-3:]), np.diff(separation[-3:])[0])


def test_soft_spheres_with_inertia_divide_the_push_by_the_mass():
    """Test that spheres of mass 2 separate as spheres of no mass under half the stiffness."""

    def separation(k, values):
        pair = PointElement('pair', x=np.array([[0.0, 0.0], [0.8, 0.0]]), values=values, n_members=2)
        soft = SoftSphereInteraction('soft', target='pair', cutoff=1.0, k=k, inertia=True)
        system = System(elements=[pair], interactions=[soft], space=ContinuousSpace(n_dim=2))
        x = (
            system.set_params(solver=SymplecticSolver(dt=0.001))
            .prepare()
            .simulate(horizon=_horizon(0.5, 0.001))
            .get_values('pair.x')
        )
        return x[:, 1, 0] - x[:, 0, 0]

    np.testing.assert_allclose(separation(50.0, {'m': 2.0}), separation(25.0, None))


def _mean_neighbors(positions, size, radius):
    """Return the mean number of neighbours closer than a radius in a periodic box."""
    separations = positions[:, None] - positions[None]
    separations -= size * np.rint(separations / size)
    distances = np.linalg.norm(separations, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return (distances < radius).sum(axis=1).mean()


def test_motility_induced_phase_separation_gathers_disks():
    """Test that fast repulsive swimmers gather into clusters without passing through each other."""
    system = MotilityInducedPhaseSeparationSystem(n_particles=200, solver=SDESolver(dt=0.005), random_state=0).prepare()
    size = system.system_.elements[0].space.prepare().extent_[0]
    trajectory = system.simulate(horizon=_horizon(5, 0.5))
    positions = trajectory.get_values('swimmers.x')
    assert _mean_neighbors(positions[-1], size, 1.1) > 3 * _mean_neighbors(positions[0], size, 1.1)
    distances = np.linalg.norm(positions[-1][:, None] - positions[-1][None], axis=-1)
    assert distances[np.triu_indices(len(distances), 1)].min() > 0.8


def test_living_crystals_form_only_with_phoretic_attraction():
    """Test that active colloids gather into clusters with phoretic attraction and stay apart without it."""
    neighbors = {}
    for v0 in (0.0, 50.0):
        system = LivingCrystalsSystem(n_particles=50, size=30.0, v0=v0, solver=SDESolver(dt=0.002), random_state=0)
        trajectory = system.prepare().simulate(horizon=_horizon(5, 0.5))
        neighbors[v0] = _mean_neighbors(trajectory.get_values('swimmers.x')[-1], 30.0, 2.5)
    assert neighbors[50.0] > 4 * neighbors[0.0]


def test_cucker_smale_flock_aligns_and_keeps_momentum():
    """Test that Cucker-Smale velocities converge to their conserved mean."""
    trajectory = CuckerSmaleFlockingSystem(random_state=0).prepare().simulate(np.arange(21.0))
    velocities = trajectory.get_values("birds.x'")
    assert np.allclose(velocities[-1].mean(axis=0), velocities[0].mean(axis=0), atol=1e-6)
    assert velocities[-1].std(axis=0).max() < 1e-2 * velocities[0].std(axis=0).min()


def test_toner_tu_flock_orders_at_the_mean_field_speed():
    """Test that the polar fluid conserves its mass and moves together at `sqrt(a (rho0 - rho_c) / beta)`."""
    system = TonerTuSystem(shape=(16, 16), solver=SDESolver(dt=0.02), random_state=0)
    trajectory = system.prepare().simulate(horizon=np.arange(31.0))
    vx, vy, rho = (
        trajectory.get_values('flock.vx')[-1],
        trajectory.get_values('flock.vy')[-1],
        trajectory.get_values('flock.rho'),
    )
    assert rho[-1].sum() == pytest.approx(rho[0].sum())
    assert np.hypot(vx.mean(), vy.mean()) == pytest.approx(np.sqrt(0.5), rel=0.02)
