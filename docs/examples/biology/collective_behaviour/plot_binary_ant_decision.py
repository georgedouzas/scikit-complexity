"""
# Binary ant decision

Ants that reach two equal branches to a food source follow the marks of earlier ants, and every ant reinforces the
branch it takes. A random early lead on one branch is amplified until most of the colony uses it, the symmetry
breaking of the double bridge experiment.
"""

# %%
# The system runs as a stochastic process of single ants arriving at the fork. The observer saves every step with the
# default blueprint, whose primary view is the time series of the ants on each branch.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.collective_behaviour import BinaryAntDecisionSystem

SYSTEM = 'binary_ant_decision'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    BinaryAntDecisionSystem(mode='jump', random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Symmetry breaking across colonies
# ---------------------------------
# Both branches are equal, so the chosen branch differs from colony to colony, but each colony should end with a
# majority on one branch: the share of the left branch should split into two humps on either side of one half, while
# the deterministic mode stays exactly at one half.

shares = []
for seed in range(40):
    trajectory = BinaryAntDecisionSystem(mode='jump', random_state=seed).prepare().simulate(horizon=np.arange(201))
    left, right = trajectory.get_values('left.x')[-1], trajectory.get_values('right.x')[-1]
    shares.append(left / (left + right))
deterministic = BinaryAntDecisionSystem(mode='rate').prepare().simulate(horizon=np.arange(201))
even = deterministic.get_values('left.x')[-1] / (
    deterministic.get_values('left.x')[-1] + deterministic.get_values('right.x')[-1]
)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(shares, bins=np.linspace(0, 1, 21))
ax.axvline(even, color='black', linestyle='--', label=f'deterministic mode: {even:.2f}')
ax.set_xlabel('share of ants on the left branch after 200 steps')
ax.set_ylabel('colonies')
ax.set_title('Forty colonies each pick one branch')
ax.legend()
plt.show()
