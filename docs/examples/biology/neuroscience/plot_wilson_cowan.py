"""
# Wilson-Cowan

An excitatory and an inhibitory population of neurons, each driving the other, oscillate under a moderate input: the
excitatory activity rises, recruits the inhibition, which shuts it down, and the cycle repeats as a limit cycle of
population activity.
"""

# %%
# The example builds `WilsonCowanSystem` with Wilson and Cowan's couplings and the input `P = 1.25`. The observer saves
# every second frame with the default blueprint, whose primary view is the time series of both activities.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.neuroscience import WilsonCowanSystem

SYSTEM = 'wilson_cowan'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = WilsonCowanSystem(P=1.25).prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.2)

# %%
# Limit cycle against rest
# ------------------------
# With the input the trajectory should settle on a closed orbit in the `(E, I)` plane whatever its start, while
# without input the activity should decay to rest.

oscillating = trajectory
second = WilsonCowanSystem(E=0.4, I=0.3, P=1.25).prepare().simulate(horizon=np.arange(501) * 0.2)
resting = WilsonCowanSystem(E=0.4, I=0.3, P=0.0).prepare().simulate(horizon=np.arange(501) * 0.2)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(oscillating.get_values('cortex.E'), oscillating.get_values('cortex.I'), label='P = 1.25, from (0.1, 0.05)')
ax.plot(second.get_values('cortex.E'), second.get_values('cortex.I'), '--', label='P = 1.25, from (0.4, 0.3)')
ax.plot(
    resting.get_values('cortex.E'),
    resting.get_values('cortex.I'),
    ':',
    color='black',
    label='P = 0, decays to rest',
)
ax.set_xlabel('excitatory activity E')
ax.set_ylabel('inhibitory activity I')
ax.set_title('An input turns rest into a limit cycle')
ax.legend()
plt.show()
