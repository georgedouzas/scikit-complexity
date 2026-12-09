"""
# Hénon-Heiles

A star orbiting in a triangular galactic potential: at low energy its orbit is a regular rosette, while at energy
`1 / 8` and above many orbits wander chaotically, and the Poincaré section shows islands of order in a sea of chaos.
"""

# %%
# The star starts on the line `x = 0` with the energy `E = 1 / 8`. The default blueprint draws the whole path
# of the star in the plane.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.analysis import section
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.nonlinear_oscillators import HenonHeilesSystem

SYSTEM = 'henon_heiles'
ENERGY = 1 / 8


def start(y, py, energy=ENERGY):
    """Return the Hénon-Heiles system started on `x = 0` at a given energy."""
    px = np.sqrt(2 * energy - py**2 - y**2 + 2 * y**3 / 3)
    return HenonHeilesSystem(x=0.0, y=y, px=px, py=py)


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = start(-0.1, 0.0).prepare().simulate(observers=[observer], horizon=np.arange(2001) * 0.05)

# %%
# Poincaré section
# ----------------
# Each orbit is recorded at its upward crossings of `x = 0`. Regular orbits lie on invariant tori and should trace
# closed curves around islands, while chaotic orbits should scatter over a connected sea between them.

fig, ax = plt.subplots(figsize=(6, 5))
for y in np.linspace(-0.3, 0.45, 12):
    points = section(start(y, 0.0), kind_params={'state': 'star.x', 'value': 0.0, 'until': 2000})
    ax.plot(points.values['star.y'], points.values['star.py'], '.', markersize=1.5)
ax.set_xlabel('y')
ax.set_ylabel('p_y')
ax.set_title('Poincaré section at x = 0, E = 1/8')
plt.show()
