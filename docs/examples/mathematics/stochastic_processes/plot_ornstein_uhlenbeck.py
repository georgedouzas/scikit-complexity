"""
# Ornstein-Uhlenbeck process

Brownian particles are pulled back to a mean at a rate `k`, as velocities of particles in a fluid relax by friction
while molecules kick them. Their positions follow a Gaussian law at every time, so the default solver samples them
exactly at the time between frames, however coarse it is, with no error of an integration scheme.
"""

# %%
# Four particles start at the mean 0 with `k = 1` and `D = 0.25`, and are recorded every half time unit for 50 time
# units. The default blueprint shows their positions as time series.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.solvers import SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.stochastic_processes import OrnsteinUhlenbeckSystem

SYSTEM = 'ornstein_uhlenbeck'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=16)
trajectory = (
    OrnsteinUhlenbeckSystem(n_particles=4, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101) * 0.5, observers=[observer])
)

# %%
# Exact samples at a coarse step
# ------------------------------
# The autocorrelation of the process is `exp(-k |t|)`. A series of 20000 frames recorded every time unit keeps it when
# the exact solver draws every frame, while Euler-Maruyama steps of the same length set `x` to its noise alone, since a
# step of `x' = -x` of length 1 forgets the state, and the autocorrelation falls to 0 after one lag.


def autocorrelation(series, lags):
    """Return the autocorrelation of a series at every lag."""
    centred = series - series.mean()
    return np.array([np.dot(centred[: centred.size - lag], centred[lag:]) for lag in lags]) / np.dot(centred, centred)


process, frames = OrnsteinUhlenbeckSystem(n_particles=1, random_state=1), np.arange(20001.0)
exact = process.prepare().simulate(frames).get_values('particles.x')[:, 0]
stepped = process.set_params(solver=SDESolver(dt=1.0)).prepare().simulate(frames).get_values('particles.x')[:, 0]
lags = np.arange(7)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(lags, np.exp(-lags), 'k', label=r'$e^{-k |t|}$')
ax.plot(lags, autocorrelation(exact, lags), 'o', label='exact solver')
ax.plot(lags, autocorrelation(stepped, lags), 's', label='Euler-Maruyama')
ax.set_xlabel('lag t')
ax.set_ylabel('autocorrelation')
ax.set_title('Autocorrelation of series sampled every time unit')
ax.legend()
plt.show()
