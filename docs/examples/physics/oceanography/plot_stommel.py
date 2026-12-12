"""
# Stommel's thermohaline circulation

The overturning of the ocean has two stable modes: a strong circulation driven by the temperature difference between
the equator and the pole, and a weak reversed one driven by salinity. Started with no salinity difference, the boxes
settle in the thermal mode.
"""

# %%
# The example builds `StommelSystem` with the forcings `eta1 = 3`, `eta2 = 1.2`, and `eta3 = 0.3`, starting
# at `T = 3` and `S = 0`. The default blueprint shows the temperature and salinity differences in one time series view.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.oceanography import StommelSystem

SYSTEM = 'stommel'

system = StommelSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(501) * 0.1, observers=[observer])

# %%
# Two basins of circulation
# -------------------------
# The flow is proportional to the density difference `T - S`. Runs from a grid of initial differences should end either
# in the thermal mode, with `T > S`, or in the haline mode, with `S > T`, so the phase plane splits into two basins.

fig, ax = plt.subplots(figsize=(6, 5))
for T0 in np.linspace(0.1, 2.9, 8):
    for S0 in np.linspace(0.1, 2.9, 8):
        run = StommelSystem(T=T0, S=S0).prepare().simulate(horizon=np.arange(501) * 0.1)
        T, S = run.get_values('ocean.T'), run.get_values('ocean.S')
        ax.plot(T, S, color='C3' if T[-1] > S[-1] else 'C0', linewidth=0.7)
        ax.plot(T[-1], S[-1], 'o', color='black', markersize=6)
ax.plot([0, 3], [0, 3], color='gray', linestyle='--', label='no flow, T = S')
ax.set_xlabel('temperature difference T')
ax.set_ylabel('salinity difference S')
ax.set_title('Thermal mode (red) and haline mode (blue)')
ax.legend()
plt.show()
