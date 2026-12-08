"""
# Continuum percolation

Disks of radius 1 at uniform positions overlap more as their filling factor grows, and near a filling of 1.13 a cluster
of touching disks first joins the opposite sides of the square. The transition sharpens with the size of the square, so
the spanning probabilities of two sizes cross near the threshold.
"""

# %%
# The disks are drawn once from the seed, as a static frame of points in the square.

import matplotlib.pyplot as plt

from skcomplex.core.analysis import clusters
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import sweep
from skcomplex.systems.physics.statistical_mechanics import ContinuumPercolationSystem

SYSTEM = 'continuum_percolation'

system = ContinuumPercolationSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Spanning probability against the filling factor
# -----------------------------------------------
# A `sweep` varies the filling factor and the seed for two sizes, and `clusters` reads the contact clusters of
# every run.


def spanning(run):
    """Return whether a contact cluster of the disks of a run spans the square."""
    return bool(clusters(run, kind='percolation', radius=1.0).spanning)


fillings = [0.8, 1.0, 1.15, 1.3, 1.5]
seeds = list(range(10))
fig, ax = plt.subplots(figsize=(7, 4))
for side in (20.0, 50.0):
    result = sweep(
        ContinuumPercolationSystem(),
        {'side': [side], 'filling': fillings, 'random_state': seeds},
        scoring={'spanning': spanning},
        horizon=1.0,
    )
    spans = result['score_spanning'].astype(float)
    ax.plot(fillings, spans.reshape(len(fillings), len(seeds)).mean(axis=1), 'o-', label=f'side {side:.0f}')
ax.axvline(1.128, color='black', linestyle='--', label='threshold 1.128')
ax.set_xlabel('filling factor')
ax.set_ylabel('spanning probability')
ax.set_title('The transition sharpens with the size')
ax.legend()
fig.tight_layout()
plt.show()
