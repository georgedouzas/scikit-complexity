"""
# FitzHugh-Nagumo neuron and medium

Under a constant current the FitzHugh-Nagumo neuron fires periodically: the fast potential jumps up, the slow recovery
catches up and pulls it down, and the cycle repeats as relaxation oscillations. In an excitable medium of such cells a
broken wave cannot close: its free end curls round into a spiral that rotates steadily, sending out wave after wave,
the pattern of re-entrant waves in heart tissue.
"""

# %%
# The example first builds `FitzhughNagumoSystem` as one neuron with the current `I = 0.5`, inside the range of
# periodic firing.

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.neuroscience import FitzhughNagumoSystem

SYSTEM = 'fitzhugh_nagumo'

neuron = FitzhughNagumoSystem(I=0.5).prepare().simulate(horizon=np.arange(501) * 0.2)

# %%
# Limit cycle and nullclines
# --------------------------
# The potential stops changing on the cubic `w = v - v³/3 + I` and the recovery on the line `w = (v + a) / b`. The
# fixed point where they cross lies on the middle branch of the cubic and is unstable, so the trajectory should
# settle on a cycle that hugs the outer branches of the cubic.

v, w = neuron.get_values('neuron.v'), neuron.get_values('neuron.w')
a, b, current = 0.7, 0.8, 0.5
grid = np.linspace(-2.5, 2.5, 200)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(grid, grid - grid**3 / 3 + current, '--', color='tab:blue', label="v' = 0")
ax.plot(grid, (grid + a) / b, '--', color='tab:orange', label="w' = 0")
ax.plot(v, w, color='black', label='trajectory')
ax.set_ylim(-1, 2.5)
ax.set_xlabel('potential v')
ax.set_ylabel('recovery w')
ax.set_title('Relaxation oscillations around an unstable fixed point')
ax.legend()
plt.show()

# %%
# The example then gives the system a lattice of 100 by 100 sites, without current and with a slower recovery, with
# the upper half excited and its left half refractory, and integrates it with Runge-Kutta steps of 0.05. The observer
# saves every frame with the default blueprint, whose primary view is the image of the potential.

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
medium = (
    FitzhughNagumoSystem(
        shape=(100, 100),
        w=-0.62,
        epsilon=0.02,
        I=0.0,
        solver=RungeKuttaSolver(dt=0.05),
    )
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(151) * 2.0)
)

# %%
# A periodic rotation
# -------------------
# A rotating spiral excites every site once per turn, so the potential at a fixed probe should spike periodically with
# the rotation period of the spiral, and the last snapshot should show the spiral arm.

potential = medium.get_lattice('medium.v')
probe = potential[:, 75, 75]
peaks, _ = find_peaks(probe, height=0.5)
fig, (snapshot, series) = plt.subplots(1, 2, figsize=(11, 4.5))
image = snapshot.imshow(potential[-1], cmap='inferno', origin='lower')
snapshot.plot(75, 75, 'o', color='cyan', label='probe')
snapshot.set_title(f'Potential at t = {medium.times[-1]:.0f}')
snapshot.set_xlabel('column')
snapshot.set_ylabel('row')
snapshot.legend()
fig.colorbar(image, ax=snapshot, label='potential v')
series.plot(medium.times, probe)
series.plot(medium.times[peaks], probe[peaks], 'o', color='black')
series.set_xlabel('time')
series.set_ylabel('potential at the probe')
series.set_title(f'Rotation period {np.diff(medium.times[peaks]).mean():.0f}')
fig.tight_layout()
plt.show()
