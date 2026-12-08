"""
# Charbonneau traffic

Cars on a one-way road speed up to the limit while the road ahead is clear and brake hard when they come too close.
Every step each driver brakes for no reason with a probability of 0.1, and the cars behind brake in turn: jams form and
travel backwards along the road while the cars themselves keep moving forwards.
"""

# %%
# One hundred cars start at rest with random spacings. The default blueprint plots the position of every car against
# time, a space-time diagram in which a car in a jam runs flat for a while.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.engineering.traffic import CharbonneauTrafficSystem

SYSTEM = 'charbonneau_traffic'

system = CharbonneauTrafficSystem(probability=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=200)

# %%
# Jams travel backwards
# ---------------------
# In the space-time diagram every car is a line rising to the right, and slow cars are dark. Jams should show as dark
# bands that drift to the left, against the traffic, as cars leave a jam at its front and join it at its back. Since
# every driver brakes at random, the mean speed over the second half of the run stays well below the limit of 10.

frames = range(len(trajectory.times))
positions = np.array([trajectory.get_agents('cars', frame).values['x'] for frame in frames])
speeds = np.array([trajectory.get_agents('cars', frame).values['v'] for frame in frames])
times = np.repeat(np.asarray(trajectory.times)[:, None], positions.shape[1], axis=1)
fig, ax = plt.subplots(figsize=(8, 5))
points = ax.scatter(positions, times, c=speeds, s=0.5, cmap='viridis')
ax.set_xlabel('position along the road')
ax.set_ylabel('step')
ax.set_title(f'Jams drift backwards while the cars drive on, mean speed {speeds[100:].mean():.2f}')
fig.colorbar(points, label='speed')
plt.show()
