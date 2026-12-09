"""
# Kuramoto

Oscillators with different natural frequencies, each pulled towards the others, fall into step once the coupling is
strong enough: a synchronized cluster forms, and the order parameter `r` jumps from noise level to a steady high value.
On the nodes of a network the oscillators pull only their neighbours, and through delayed signals they lock at a
frequency the delay shifts.
"""

# %%
# Fifty oscillators with normally distributed frequencies of width `sigma = 1` start at random phases, with the coupling
# `K = 4`, well above the critical coupling. The blueprint puts the order parameter first, rising from about
# `1 / sqrt(N)` to near 1, with the phases in a second view.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.synchronization import KuramotoSystem

SYSTEM = 'kuramoto'

system = KuramotoSystem(n_oscillators=50, K=4.0, sigma=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(151) * 0.2)

# %%
# Onset of synchronization
# ------------------------
# For a normal density `g` of the frequencies, Kuramoto's theory puts the onset at `K_c = 2 / (π g(0))`, about 1.6 for
# `sigma = 1`. The time-averaged order parameter of 400 oscillators should stay at the finite-size level `~1 / sqrt(N)`
# below `K_c` and rise steeply above it.

couplings = np.linspace(0.0, 4.0, 17)
order = []
for coupling in couplings:
    system_system = KuramotoSystem(n_oscillators=400, K=coupling, sigma=1.0, random_state=1)
    run = system_system.prepare().simulate(horizon=np.arange(301) * 0.2)
    order.append(np.mean(np.asarray(run.get_values('order'))[-100:]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(couplings, order, 'o-')
ax.axvline(2 * np.sqrt(2 * np.pi) / np.pi, linestyle='--', color='black', label='K_c = 2 / (π g(0))')
ax.set_xlabel('coupling K')
ax.set_ylabel('time-averaged order parameter r')
ax.set_title('Synchronization transition of 400 oscillators')
ax.legend()
plt.show()

# %%
# Onset of synchronization on two networks
# ----------------------------------------
# The option `graph` puts 200 oscillators on the nodes of a network of mean degree 6, coupled along its edges with
# frequencies of width `sigma = 0.5`. With the coupling divided by the mean degree, a dense random network acts much
# like all-to-all coupling, whose onset for normal frequencies is `K_c = 2 sigma sqrt(2 / pi)`, about 0.8 here. The
# time-averaged order parameter should stay near `1 / sqrt(N)` below the onset and rise above it, a little later on the
# clustered small-world ring than on the random network.

couplings = np.linspace(0.0, 3.0, 13)
fig, ax = plt.subplots(figsize=(6, 4))
for network in ('erdos_renyi', 'watts_strogatz'):
    order = []
    for coupling in couplings:
        system_system = KuramotoSystem(n_oscillators=200, graph=network, K=coupling, sigma=0.5, random_state=1)
        run = system_system.prepare().simulate(horizon=np.arange(81) * 0.5)
        order.append(np.mean(np.asarray(run.get_values('order'))[-20:]))
    ax.plot(couplings, order, 'o-', label=network.replace('_', '-'))
ax.axvline(2 * 0.5 * np.sqrt(2 / np.pi), linestyle='--', color='black', label='all-to-all K_c')
ax.axhline(1 / np.sqrt(200), linestyle=':', color='grey', label='1 / sqrt(N)')
ax.set_xlabel('coupling K')
ax.set_ylabel('time-averaged order parameter r')
ax.set_title('Synchronization of 200 oscillators on networks')
ax.legend()
plt.show()

# %%
# Collective frequency against the delay
# --------------------------------------
# The option `tau` delays every signal. Five oscillators with frequencies of mean 1 and width 0.06 are coupled all to
# all with `K = 2`. A nearly in-phase locked state turns at a frequency `Ω` that solves `Ω = 1 - K' sin(Ω τ)`, with the
# effective coupling `K' = K (N - 1) / N` since no oscillator hears itself, and it is stable where `cos(Ω τ) > 0` (Yeung
# and Strogatz), drawn in black. Up to `τ ≈ 2` the frequencies measured over a sweep of the delay should lie on the
# lowest branch. Beyond it the runs, started from random phases, settle in locked states that are not in phase, which
# the formula does not describe, so the measured frequencies leave the branches.

effective = 2.0 * 4 / 5
delays = np.linspace(0.1, 3.0, 30)
measured = []
for delay in delays:
    run = (
        KuramotoSystem(n_oscillators=5, K=2.0, omega=1.0, sigma=0.06, tau=delay, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(301) * 0.5)
    )
    times, phase = np.asarray(run.times), np.ravel(run.get_values('oscillator_0.theta'))
    late = times > 100
    measured.append(np.polyfit(times[late], phase[late], 1)[0])
omegas = np.linspace(-1.0, 3.0, 4000)
grid_delays = np.linspace(0.05, 3.0, 600)
fig, ax = plt.subplots(figsize=(6, 4))
for delay in grid_delays:
    residual = omegas - 1 + effective * np.sin(omegas * delay)
    roots = omegas[1:][np.sign(residual[1:]) != np.sign(residual[:-1])]
    stable = roots[np.cos(roots * delay) > 0]
    ax.plot(np.full(stable.size, delay), stable, '.', color='black', markersize=1)
ax.plot(delays, measured, 'o', color='tab:orange', label='simulated')
ax.set_xlabel('delay τ')
ax.set_ylabel('collective frequency Ω')
ax.set_title("Stable solutions of Ω = 1 - K' sin(Ω τ)")
ax.legend()
plt.show()
