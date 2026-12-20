"""
# Grégoire-Chaté cohesive flocks

Particles that align with their neighbours and also keep a preferred distance from them form a cohesive flock that
travels as one: the points take one color, the common heading, at nearly even spacings.
"""

# %%
# Two hundred particles move `v0 = 0.05` per step in a periodic box of side 5, with alignment `alpha = 1`, cohesion
# `beta = 0.5`, and vectorial noise `eta = 0.1`. The blueprint shows the whole box and draws the particles larger than
# the system's visual does, so they read in the gallery thumbnail.


import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.flocks import (
    GregoireChateSystem,
)
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'gregoire_chate'

box = rrb.Spatial2DView(
    origin='/flock',
    name='flock',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 5.0), y_range=(-5.0, 0.0)),
    overrides={'flock': rr.Points2D.from_fields(radii=0.08).visualizer()},
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = GregoireChateSystem(n_particles=200, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(301), observers=[observer])

# %%
# Spacing inside the flock
# ------------------------
# The cohesion force repels particles closer than `r_c = 0.2` and pulls those beyond the preferred distance
# `r_e = 0.5` back up to `r_a = 0.8`. The distances of the particles to their nearest neighbour should therefore settle
# above `r_c`, with no pair closer than the repulsive core, while the polar order grows towards one.

positions = np.asarray(trajectory.get_values('flock.x')[-1])
difference = positions[:, None, :] - positions[None, :, :]
difference -= 5.0 * np.rint(difference / 5.0)
distance = np.sqrt((difference**2).sum(axis=-1))
np.fill_diagonal(distance, np.inf)
fig, (series, spacing) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, np.asarray(trajectory.get_values('polarization'), dtype=float))
series.set_ylim(0, 1)
series.set_xlabel('step')
series.set_ylabel('polar order')
series.set_title('Ordering of the cohesive flock')
spacing.hist(distance.min(axis=1), bins=30)
spacing.axvline(0.2, color='black', linestyle='--', label='r_c')
spacing.axvline(0.5, color='grey', linestyle=':', label='r_e')
spacing.set_xlabel('distance to the nearest neighbour')
spacing.set_ylabel('particles')
spacing.set_title('Spacing at the last step')
spacing.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and cohesive particles at low noise align from disorder into
# a flock with a polar order above 0.8.

check_system(GregoireChateSystem(n_particles=200, random_state=0))
polarization = GregoireChateSystem(random_state=0).prepare().simulate(np.arange(0.0, 301.0, 10.0))
polarization = np.asarray(polarization.get_values('polarization'))
assert polarization[0] < 0.2
assert polarization[-5:].mean() > 0.8
