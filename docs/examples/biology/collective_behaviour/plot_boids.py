"""
# Boids

The boids start scattered with random headings and gather into flocks that fly in one direction. Within a flock the
boids share a colour, which shows their horizontal velocity.
"""

# %%
# The boids fly on a square torus. The blueprint shows the whole torus and draws the boids larger than the system's
# visual does, so they read in the gallery thumbnail.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.collective_behaviour import BoidsSystem

SYSTEM = 'boids'

flock = rrb.Spatial2DView(
    origin='/flock',
    name='flock',
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 40.0), y_range=(-40.0, 0.0)),
    overrides={'flock': rr.Points2D.from_fields(radii=0.55).visualizer()},
)
blueprint = rrb.Blueprint(
    flock,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = BoidsSystem(n_boids=150, size=40.0, random_state=0).prepare().simulate(observers=[observer], horizon=200)

# %%
# Polarization
# ------------
# The polarization, the length of the mean heading of the boids, is near zero for random headings and one when all
# boids fly in the same direction. It should rise as alignment spreads through each flock. Separate flocks may fly
# in different directions, so it need not reach one.

polarization = []
for frame in range(len(trajectory.times)):
    boids = trajectory.get_agents('flock', frame)
    headings = np.column_stack([boids.values["x'"], boids.values["y'"]])
    headings /= np.linalg.norm(headings, axis=1, keepdims=True)
    polarization.append(np.linalg.norm(headings.mean(axis=0)))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(trajectory.times, polarization)
ax.set_ylim(0, 1)
ax.set_xlabel('step')
ax.set_ylabel('polarization')
ax.set_title('Headings align')
plt.show()

# %%
# Boids in three dimensions
# -------------------------
# With `n_dim=3` the boids fly in a periodic cube. Cohesion and separation are switched off to isolate alignment. The
# polarization should rise from near zero to one, while the spread of the boids along the third axis stays near the
# side of the cube, as the boids do not collapse onto a plane.

spatial = (
    BoidsSystem(n_dim=3, n_boids=100, size=20.0, radius=6.0, cohesion=0.0, separation=0.0, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101))
)
polarization, depth = [], []
for frame in range(len(spatial.times)):
    boids = spatial.get_agents('flock', frame)
    velocity = np.column_stack([boids.values[name] for name in ("x'", "y'", "z'")])
    headings = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    polarization.append(np.linalg.norm(headings.mean(axis=0)))
    depth.append(np.ptp(boids.locations[:, 2]))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].plot(spatial.times, polarization)
axes[0].set_ylim(0, 1.05)
axes[0].set_xlabel('step')
axes[0].set_ylabel('polarization')
axes[0].set_title('Headings align')
axes[1].plot(spatial.times, depth)
axes[1].set_ylim(0, 20)
axes[1].set_xlabel('step')
axes[1].set_ylabel('spread along the third axis')
axes[1].set_title('The flock keeps its depth')
plt.tight_layout()
plt.show()
