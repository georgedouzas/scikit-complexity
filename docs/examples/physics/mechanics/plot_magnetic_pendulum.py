"""
# Magnetic pendulum

A magnetic bob swinging over three magnets wanders between them in a tangled path before friction makes it settle over
one. Which magnet wins depends so sensitively on where the bob is released that the basins of the magnets are fractal.
"""

# %%
# The bob is released at rest at `(1, 1.5)` above three magnets on the unit circle, with the restoring frequency 1 and
# the friction `q = 0.2`. The default blueprint shows the bob in the plane with its path, which spirals among the
# magnets before coming to rest.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.mechanics import MagneticPendulumSystem

SYSTEM = 'magnetic_pendulum'

system = MagneticPendulumSystem(x=1.0, y=1.5, n_magnets=3)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.1)

# %%
# Sensitive dependence on the release point
# -----------------------------------------
# Along a line of 80 release points, the magnet nearest to the final resting place should switch irregularly among all
# three, with short runs of one magnet broken by isolated releases that end at another, the mark of intertwined,
# fractal basins. Only the outer ends of the line, far from the magnets, give long runs of the same magnet.

angles = 2 * np.pi * np.arange(3) / 3
magnets = np.column_stack([np.cos(angles), np.sin(angles)])
starts = np.linspace(-2.0, 2.0, 80)
winners = []
for start in starts:
    run = MagneticPendulumSystem(x=start, y=1.5, n_magnets=3).prepare().simulate(horizon=np.arange(401) * 0.1)
    final = np.array([run.get_values('bob.x')[-1], run.get_values('bob.y')[-1]]).ravel()
    winners.append(np.argmin(np.linalg.norm(magnets - final, axis=1)))
fig, ax = plt.subplots(figsize=(8, 3))
ax.scatter(starts, winners, c=winners, cmap='viridis', s=18)
ax.set_yticks(range(3))
ax.set_xlabel('release x (with y = 1.5)')
ax.set_ylabel('magnet where the bob rests')
ax.set_title('Final magnet against the release point')
fig.tight_layout()
plt.show()
