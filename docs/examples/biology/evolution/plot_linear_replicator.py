"""
# Linear replicator flow

The shares of a population of types grow with a matrix `W`, `dx/dt = W x - (1^T W x) x`, and the mean production
keeps them on the simplex. Up to the normalisation the flow is linear, so the shares approach the Perron eigenvector
of `W`: the quasispecies of a mutation-selection matrix, or the autocatalytic set of a catalytic network.
"""

# %%
# The example builds `LinearReplicatorSystem` with the two-type quasispecies matrix `((1.0, 0.05), (0.05, 0.9))`: the
# first type replicates faster, and both mutate into each other at rate 0.05. The observer saves every tenth frame
# with the default blueprint, whose primary view is the time series of the shares.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.evolution import LinearReplicatorSystem

SYSTEM = 'linear_replicator'


def perron(matrix: np.ndarray) -> np.ndarray:
    """Return the Perron eigenvector of a matrix, normalised to sum 1."""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    vector = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
    return vector / vector.sum()


quasispecies = np.array([[1.0, 0.05], [0.05, 0.9]])
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
trajectory = (
    LinearReplicatorSystem(matrix=quasispecies, x=[0.05, 0.95])
    .prepare()
    .simulate(horizon=np.arange(1001) * 0.1, observers=[observer])
)

# %%
# The quasispecies
# ----------------
# Mutation keeps the slower type alive, so selection does not remove it. Started from few of the fast type, the
# shares should converge to the Perron eigenvector of `W`, about `(0.707, 0.293)`.

fig, ax = plt.subplots(figsize=(7, 4))
shares = trajectory.get_values('population.x')
for index, color in enumerate(['tab:blue', 'tab:orange']):
    ax.plot(trajectory.times, shares[:, index], color=color, label=f'type {index}')
    ax.axhline(perron(quasispecies)[index], color=color, linestyle='--')
ax.set_xlabel('time')
ax.set_ylabel('share')
ax.set_title('The shares converge to the Perron eigenvector (dashed)')
ax.legend()
plt.show()

# %%
# The attractor of a catalytic network
# ------------------------------------
# With a 0 or 1 catalytic matrix `M`, nonzero at `(i, j)` when species `j` catalyses species `i`, the flow is the
# population dynamics of Jain and Krishna on a fixed network. Species 0 and 1 catalyse each other, a two-cycle, species
# 1 catalyses species 2, and species 3 has no catalyst. The cycle and the species it feeds form the autocatalytic set,
# so species 3 should die out and the others should reach the Perron eigenvector `(1/3, 1/3, 1/3, 0)`.

catalysis = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=float)
trajectory = LinearReplicatorSystem(matrix=catalysis).prepare().simulate(horizon=np.arange(301) * 0.1)
shares = trajectory.get_values('population.x')
fig, ax = plt.subplots(figsize=(7, 4))
for index in range(4):
    ax.plot(trajectory.times, shares[:, index], label=f'species {index}')
ax.scatter(np.full(4, trajectory.times[-1]), perron(catalysis), color='black', zorder=3, label='Perron eigenvector')
ax.set_xlabel('time')
ax.set_ylabel('share')
ax.set_title('The autocatalytic set takes the population')
ax.legend()
plt.show()
