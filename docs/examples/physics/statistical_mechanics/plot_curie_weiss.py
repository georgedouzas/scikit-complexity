"""
# Curie-Weiss system

Below the critical temperature `T_c = J`, 200 fully connected spins that start at random order within a few units of
time. The space-time image shows the spins drawn in a row, one row per frame with the earliest at the top, turning
to one color with a few short-lived flips of single spins.
"""

# %%
# The example builds `CurieWeissSystem` with 200 spins at `T = 0.5 J`, starting from random spins. One unit
# of time is one attempted flip per spin. The observer saves every frame with the default blueprint, whose primary
# view is the space-time image of the spins.

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from shared.checks import check_system
from shared.physics.fully_connected_spins import CurieWeissSystem
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'curie_weiss'

system = CurieWeissSystem(n_spins=200, temperature=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(151) * 0.2, observers=[observer])

# %%
# Magnetization against temperature
# ---------------------------------
# The mean-field theory of Bertin's section 1.4.1 gives the magnetization as the positive root of
# `m = tanh(m J / T)` below `T_c = J` and zero above it. The simulated mean absolute magnetization of 1000 spins that
# start up, after a transient, should follow this curve, with a small finite-size tail of order `1 / sqrt(N)` above
# `T_c`.


def mean_field_magnetization(temperature):
    """Return the positive root of `m = tanh(m / T)`, or 0 above the critical temperature."""
    if temperature >= 1:
        return 0.0
    return brentq(lambda m: m - np.tanh(m / temperature), 1e-9, 1.0)


temperatures = np.linspace(0.4, 1.6, 9)
measured = []
for temperature in temperatures:
    ordered = CurieWeissSystem(n_spins=1000, temperature=temperature, initial='up', random_state=0)
    run = ordered.prepare().simulate(horizon=np.arange(41.0))
    measured.append(np.abs(run.get_values('magnetization')[10:]).mean())
grid = np.linspace(0.3, 1.7, 200)
fig, (series, curve) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('magnetization'))
series.axhline(mean_field_magnetization(0.5), color='black', linestyle='--', label='root of m = tanh(2 m)')
series.set_xlabel('time')
series.set_ylabel('magnetization')
series.set_title('Ordering of 200 spins at T = 0.5 J')
series.legend()
curve.plot(grid, [mean_field_magnetization(value) for value in grid], color='black', label='mean field')
curve.plot(temperatures, measured, 'o', label='simulation, N = 1000')
curve.set_xlabel('temperature T / J')
curve.set_ylabel('mean |m|')
curve.set_title('Magnetization vanishes at T_c = J')
curve.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. 2000 spins order at `T = 0.5 J` as `m = tanh(m J / T)`
# predicts and stay disordered at `T = 2 J`, and a run over whole times records one frame per sweep.

check_system(CurieWeissSystem(n_spins=200, temperature=0.5, random_state=0))
for temperature in (0.5, 2.0):
    spins = CurieWeissSystem(n_spins=2000, temperature=temperature, random_state=1).prepare()
    run = spins.set_params(random_state=0).prepare().simulate(horizon=np.arange(31.0))
    magnetization = np.abs(run.get_values('magnetization')[10:]).mean()
    if temperature < 1:
        assert abs(magnetization - brentq(lambda m, t=temperature: m - np.tanh(m / t), 1e-6, 1.0)) < 0.02
    else:
        assert magnetization < 0.05
run = CurieWeissSystem(n_spins=10, random_state=0).prepare().simulate(horizon=np.arange(31))
np.testing.assert_allclose(run.times, np.arange(31.0))
