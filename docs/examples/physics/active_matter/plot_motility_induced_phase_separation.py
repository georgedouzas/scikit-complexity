"""
# Motility-induced phase separation

Self-propelled disks that only repel each other still separate into a dense and a dilute phase. A swimmer that runs
into a crowd is blocked until its heading turns away, which takes the long persistence time `1 / D_r`, and more
swimmers pile up behind it meanwhile. Fast, persistent swimmers therefore collect into dense clusters surrounded by
a dilute gas. The view shows 600 disks at packing fraction 0.5 that have gathered into clusters.
"""

# %%
# The example builds `MotilityInducedPhaseSeparationSystem` with 600 disks of unit diameter, packing fraction 0.5, speed
# `v = 1`, and rotational diffusion `D_r = 0.01`, a Péclet number `v / (D_r sigma) = 100`. The Euler-Maruyama stepper
# takes steps of 0.005 and the observer saves every frame of 0.5 with the default blueprint, whose primary view shows
# the disks.

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from shared.checks import check_system
from shared.general.elements import PointElement
from shared.physics.collective import (
    MotilityInducedPhaseSeparationSystem,
    SoftSphereInteraction,
)
from shared.physics.particles import LAMMPS_FIXES, LAMMPS_PAIRS
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.solvers import LammpsSolver, SDESolver, SymplecticSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System

SYSTEM = 'motility_induced_phase_separation'

system = MotilityInducedPhaseSeparationSystem(n_particles=600, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.005)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(241) * 0.5)

# %%
# Bimodal local density
# ---------------------
# The local packing fraction around each disk is the area of the disks within a distance 2.5, the disk itself
# included, over the area of that circle. The disks start uniformly spread, with local packing fractions around the
# mean 0.5. Once the phases have separated the distribution should split into a dilute peak and a dense peak near
# close packing.

side = np.sqrt(600 * np.pi / 4 / 0.5)
radius = 2.5


def local_packing(positions):
    """Return the local packing fraction around every disk of a periodic box."""
    tree = cKDTree(np.mod(positions, side), boxsize=side)
    counts = np.array([len(item) for item in tree.query_ball_point(np.mod(positions, side), radius)])
    return counts * (np.pi / 4) / (np.pi * radius**2)


positions = trajectory.get_values('swimmers.x')
fig, ax = plt.subplots(figsize=(7, 4))
bins = (np.arange(27) + 0.5) * (np.pi / 4) / (np.pi * radius**2)
ax.hist(local_packing(positions[0]), bins=bins, density=True, alpha=0.5, label='start, uniform disks')
late = np.concatenate([local_packing(frame) for frame in positions[-20:]])
ax.hist(late, bins=bins, density=True, alpha=0.5, label='end, separated phases')
ax.axvline(0.5, color='gray', linestyle='--', label='mean packing fraction')
ax.set_xlabel('local packing fraction')
ax.set_ylabel('probability density')
ax.set_title('The local density splits into a gas and a dense phase')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Overlapping soft spheres move apart and stop interacting beyond
# contact, natively and in LAMMPS, spheres of mass 2 separate as spheres of no mass under half the stiffness, and fast
# repulsive swimmers gather into clusters without passing through each other.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


def _mean_neighbors(positions, size, radius):
    """Return the mean number of neighbours closer than a radius in a periodic box."""
    separations = positions[:, None] - positions[None]
    separations -= size * np.rint(separations / size)
    distances = np.linalg.norm(separations, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return (distances < radius).sum(axis=1).mean()


def _pair(interaction, distance, pair_solver):
    """Return a system of two particles at a distance with one pair interaction."""
    return System(
        elements=[PointElement('pair', x=np.array([[0.0, 0.0], [distance, 0.0]]), n_members=2)],
        interactions=[interaction],
        space=ContinuousSpace(n_dim=2),
        solver=pair_solver,
    )


def _separation(k, values):
    """Return the separation of two spheres of given values under a stiffness."""
    pair = PointElement('pair', x=np.array([[0.0, 0.0], [0.8, 0.0]]), values=values, n_members=2)
    soft = SoftSphereInteraction('soft', target='pair', cutoff=1.0, k=k, inertia=True)
    spheres = System(elements=[pair], interactions=[soft], space=ContinuousSpace(n_dim=2))
    x = spheres.set_params(solver=SymplecticSolver(dt=0.001)).prepare().simulate(horizon=_horizon(0.5, 0.001))
    x = x.get_values('pair.x')
    return x[:, 1, 0] - x[:, 0, 0]


check_system(MotilityInducedPhaseSeparationSystem(n_particles=600, random_state=0).set_params(solver=solver))
for pair_solver in (SymplecticSolver(dt=0.001), LammpsSolver(dt=0.001, pairs=LAMMPS_PAIRS, fixes=LAMMPS_FIXES)):
    soft = SoftSphereInteraction('soft', target='pair', cutoff=1.0, k=50.0, inertia=True)
    run = _pair(soft, 0.8, pair_solver).prepare().simulate(horizon=1)
    separation = np.linalg.norm(run.get_values('pair.x')[:, 1] - run.get_values('pair.x')[:, 0], axis=1)
    assert separation[-1] > 1.0
    assert np.allclose(np.diff(separation[-3:]), np.diff(separation[-3:])[0])
np.testing.assert_allclose(_separation(50.0, {'m': 2.0}), _separation(25.0, None))

swimmers = MotilityInducedPhaseSeparationSystem(n_particles=200, solver=SDESolver(dt=0.005), random_state=0).prepare()
size = swimmers.system_.elements[0].space.prepare().extent_[0]
positions = swimmers.simulate(horizon=_horizon(5, 0.5)).get_values('swimmers.x')
assert _mean_neighbors(positions[-1], size, 1.1) > 3 * _mean_neighbors(positions[0], size, 1.1)
distances = np.linalg.norm(positions[-1][:, None] - positions[-1][None], axis=-1)
assert distances[np.triu_indices(len(distances), 1)].min() > 0.8
