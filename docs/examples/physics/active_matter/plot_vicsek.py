"""
# Vicsek system

Particles move at one speed and turn towards the mean heading of their neighbours, with a little noise. From random
headings they align into a flock that crosses the box together: the points take one color, which shows the heading.
Variants align with the nearest neighbours only, see only within a vision cone, or react to delayed headings.
"""

# %%
# Four hundred particles move `v0 = 0.5` per step in a periodic box of side 10, at density 4 and noise `eta = 0.1`.
# The blueprint shows the whole box and draws the particles larger than the system's visual does, so they read in the
# gallery thumbnail.

import math

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from shared.physics.flocks import (
    HeadingAlignmentInteraction,
    VicsekParticleElement,
    VicsekSystem,
)
from shared.physics.particles import PropulsionStepInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ParameterError
from skcomplex.core.systems import System

SYSTEM = 'vicsek'

box = rrb.Spatial2DView(
    origin='/flock',
    name='flock',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 10.0), y_range=(-10.0, 0.0)),
    overrides={'flock': rr.Points2D.from_fields(radii=0.15).visualizer()},
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = VicsekSystem(n_particles=400, eta=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=150)

# %%
# Order against noise
# -------------------
# The Vicsek system orders at low noise and disorders at high noise. The stationary polar order parameter
# `|<exp(i theta)>|` should fall from near one at small `eta` towards the finite-size level `1 / sqrt(N)` as the noise
# grows, with the transition near `eta = 0.6` at this density.

noises = np.linspace(0.05, 0.95, 10)
orders = []
for noise in noises:
    system_system = VicsekSystem(n_particles=400, eta=noise, random_state=1)
    run = system_system.set_params(random_state=1).prepare().simulate(horizon=np.arange(31) * 5.0)
    orders.append(np.mean(np.asarray(run.get_values('polarization'), dtype=float)[-10:]))
fig, (series, transition) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, np.asarray(trajectory.get_values('polarization'), dtype=float))
series.set_ylim(0, 1)
series.set_xlabel('step')
series.set_ylabel('polar order')
series.set_title('Ordering at eta = 0.1')
transition.plot(noises, orders, 'o-', label='simulation')
transition.axhline(1 / np.sqrt(400), color='grey', linestyle=':', label='1 / sqrt(N)')
transition.set_ylim(0, 1)
transition.set_xlabel('noise eta')
transition.set_ylabel('stationary polar order')
transition.set_title('Order-disorder transition')
transition.legend()
fig.tight_layout()
plt.show()

# %%
# Nearest neighbours and delays
# -----------------------------
# Aligning with the `k` nearest particles at any distance, a sparse flock should order better as `k` grows, as in
# Fig. 8.10 of Argun et al. With a sensory delay, the particles react to the headings their neighbours had some steps
# ago, or to headings predicted ahead for a negative delay, and a long or negative delay should leave fewer neighbours
# around every particle than no delay, the clustering of Figs. 8.8 and 8.9.


def neighbours(positions, size):
    """Return the mean number of other particles within the unit distance."""
    gaps = np.abs(positions[:, None, :] - positions[None, :, :])
    distances = np.hypot(*np.moveaxis(np.minimum(gaps, size - gaps), -1, 0))
    return ((distances < 1).sum(axis=1) - 1).mean()


ks = [1, 2, 4, 8]
topological = []
for k in ks:
    system_system = VicsekSystem(n_particles=100, size=100.0, v0=1.0, neighbors=k, random_state=0)
    run = system_system.set_params(random_state=0).prepare().simulate(horizon=np.arange(31) * 10.0)
    topological.append(np.mean(np.asarray(run.get_values('polarization'))[-5:]))
delays = [-4, -2, 0, 2, 5, 10, 25]
clustering = []
for delay in delays:
    system_system = VicsekSystem(n_particles=100, size=50.0, v0=0.15, eta=0.2 / np.pi, delay=delay, random_state=0)
    positions = np.asarray(
        system_system.prepare().simulate(horizon=np.arange(21) * 100.0).get_values('flock.x'),
    )
    clustering.append(np.mean([neighbours(frame, 50.0) for frame in positions[-5:]]))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(ks, topological, 'o-')
left.set_xlabel('nearest neighbours k')
left.set_ylabel('stationary polar order')
left.set_title('Topological alignment')
right.plot(delays, clustering, 'o-')
right.set_xlabel('delay h (negative: prediction)')
right.set_ylabel('neighbours within the unit distance')
right.set_title('Delayed alignment')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Without noise one step of the alignment takes the circular
# mean of the headings within the unit distance, polar or nematic. The flock orders at low noise and not at high
# noise, nor when blind. Eight topological neighbours order a sparse flock more than one, and nearest neighbourhoods
# are not mutual. Long and negative delays hinder clustering, impossible variants are refused, seeded runs repeat, and
# the shared propulsion step moves a walker the speed along its heading every step.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


def _neighbors_within_unit_distance(system, until):
    """Return the mean number of other particles within the unit distance over the last frames of a run."""
    run = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(0.0, until + 50.0 / 2, 50.0))
    counts = []
    for positions in np.asarray(run.get_values('flock.x'))[-5:]:
        gaps = np.abs(positions[:, None, :] - positions[None, :, :])
        distances = np.hypot(*np.moveaxis(np.minimum(gaps, system.size - gaps), -1, 0))
        counts.append(((distances < 1).sum(axis=1) - 1).mean())
    return float(np.mean(counts))


def _polarization(system, until):
    """Return the polarization of a seeded run every 10 time units."""
    return np.asarray(system.prepare().simulate(_horizon(until, 10.0)).get_values('polarization'))


check_system(VicsekSystem(n_particles=400, eta=0.1, random_state=0))
for nematic in (False, True):
    x = np.array([[1.0, 1.0], [1.5, 1.0], [1.2, 1.6], [4.0, 4.0]])
    theta = np.array([0.1, 2.9, -0.4, 1.0])
    box = ContinuousSpace(extent=(5.0, 5.0), boundary='periodic')
    flock = VicsekParticleElement('flock', x=x, theta=theta, n_members=4, space=box)
    alignment = HeadingAlignmentInteraction('alignment', target='flock', nematic=nematic, eta=0.0)
    values = System(elements=[flock], interactions=[alignment], random_state=0).prepare().simulate(horizon=1)
    values = values.get_values('flock.theta')[-1]
    close = np.linalg.norm(x[None, :, :] - x[:, None, :], axis=2) <= 1.0
    side = np.where(np.cos(theta[None, :] - theta[:, None]) >= 0, 1, -1) if nematic else 1
    weights = close * side
    expected = np.arctan2((weights * np.sin(theta)).sum(1), (weights * np.cos(theta)).sum(1))
    np.testing.assert_allclose(np.angle(np.exp(1j * (values - expected))), 0.0, atol=1e-12)

ordered = _polarization(VicsekSystem(n_particles=300, random_state=0), 150.0)
disordered = _polarization(VicsekSystem(n_particles=300, eta=0.9, random_state=0), 150.0)
assert ordered[0] < 0.2
assert ordered[-1] > 0.9
assert disordered[-3:].mean() < 0.3

orders = [
    _polarization(VicsekSystem(n_particles=100, size=100.0, v0=1.0, neighbors=k, random_state=0), 200.0)[-5:].mean()
    for k in (1, 8)
]
assert orders[1] > 0.9
assert orders[1] > orders[0] + 0.3

positions = VicsekSystem(n_particles=100, size=100.0, neighbors=1).prepare().system_.elements[0].x
gaps = np.abs(positions[:, None, :] - positions[None, :, :])
distances = np.hypot(*np.moveaxis(np.minimum(gaps, 100.0 - gaps), -1, 0))
np.fill_diagonal(distances, np.inf)
nearest = distances.argmin(axis=1)
assert (nearest[nearest] != np.arange(100)).any()

seeing = _polarization(VicsekSystem(n_particles=300, vision=np.pi, random_state=0), 150.0)
blind = _polarization(VicsekSystem(n_particles=300, vision=1e-6, random_state=0), 150.0)
assert seeing[-1] > 0.9
assert blind[-3:].mean() < 0.3

settings = {'n_particles': 100, 'size': 50.0, 'v0': 0.15, 'eta': 0.2 / np.pi}
counts = {
    delay: _neighbors_within_unit_distance(VicsekSystem(**settings, delay=delay), 1500.0) for delay in (0, 25, -2)
}
assert counts[25] < 0.7 * counts[0]
assert counts[-2] < counts[0] / 2

with expect_error(ParameterError):
    VicsekSystem(n_particles=10, delay=26).prepare()
with expect_error(ParameterError):
    VicsekSystem(n_particles=10, neighbors=4, vision=1.0).prepare()

seeded = VicsekSystem(n_particles=100, size=10, eta=0.1, random_state=4).prepare()
first = seeded.set_params(random_state=1).prepare().simulate(horizon=10).get_values('flock.x')
second = seeded.set_params(random_state=1).prepare().simulate(horizon=10).get_values('flock.x')
np.testing.assert_array_equal(first, second)

walker = Element('walker', values={'x': np.array([1.0, 1.0]), 'theta': math.pi / 3})
step = PropulsionStepInteraction('propulsion', target='walker', speed=0.5)
walk = System(elements=[walker], interactions=[step], space=ContinuousSpace(n_dim=2)).prepare().simulate(horizon=4)
expected = [1.0 + 2.0 * math.cos(math.pi / 3), 1.0 + 2.0 * math.sin(math.pi / 3)]
np.testing.assert_allclose(walk.get_values('walker.x')[-1], expected, atol=1e-12)
