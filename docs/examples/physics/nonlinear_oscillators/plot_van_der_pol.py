"""
# Van der Pol

The oscillator pumps energy in at small amplitude and dissipates it at large amplitude, so every start ends on the same
limit cycle: a self-sustained oscillation of amplitude close to 2 that does not depend on the initial condition.
Pushed by a periodic force, it gives up its own rhythm and locks to the drive over a whole plateau of driving
frequencies. With derivatives of a fractional order, the memory of the past shrinks the cycle.
"""

# %%
# With `μ = 3` the oscillation is a relaxation oscillation, slow drifts broken by fast jumps. The mass starts close to
# the unstable rest point, and the default blueprint shows the position and the velocity growing onto the cycle.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.nonlinear_oscillators import VanDerPolSystem

SYSTEM = 'van_der_pol'

system = VanDerPolSystem(x=0.1, v=0.0, mu=3.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.05, observers=[observer])

# %%
# Attraction to the limit cycle
# -----------------------------
# Orbits started inside and outside the cycle should spiral onto the same closed curve in the phase plane, whose
# largest displacement is close to 2 for every `μ`.

fig, ax = plt.subplots(figsize=(6, 4))
for x, v in [(0.1, 0.0), (4.0, 6.0), (-3.0, -8.0)]:
    run = VanDerPolSystem(x=x, v=v, mu=3.0).prepare().simulate(horizon=np.arange(1501) * 0.02)
    ax.plot(
        run.get_values('oscillator.x'),
        run.get_values("oscillator.x'"),
        linewidth=1,
        label=f'x0 = {x}',
    )
ax.set_xlabel('x')
ax.set_ylabel("x'")
ax.set_title('Three starts, one limit cycle (μ = 3)')
ax.legend()
plt.show()


# %%
# Frequency locking
# -----------------
# A periodic force of amplitude `A = 0.3` and frequency `ω` drives the oscillator with `μ = 1`. The frequency of the
# response is measured from the upward zero crossings of `x` after a transient. Inside the
# locking range, around the natural frequency of about 0.94, the ratio of the response frequency to the driving
# frequency should be exactly 1, a flat plateau, while outside it the oscillator should drift at a frequency closer to
# its own, so the ratio departs from 1 on both sides.


def response_frequency(omega):
    """Return the mean angular frequency of the response after a transient."""
    run = VanDerPolSystem(x=2.0, v=0.0, mu=1.0, A=0.3, omega=omega).prepare().simulate(horizon=np.arange(16001) * 0.025)
    times, x = np.asarray(run.times), np.ravel(run.get_values('oscillator.x'))
    late = times > 150
    crossings = times[late][1:][(x[late][:-1] < 0) & (x[late][1:] >= 0)]
    return 2 * np.pi * (len(crossings) - 1) / (crossings[-1] - crossings[0])


omegas = np.linspace(0.6, 1.4, 21)
ratios = [response_frequency(omega) / omega for omega in omegas]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(omegas, ratios, 'o-', markersize=4)
ax.axhline(1.0, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('driving frequency ω')
ax.set_ylabel('response frequency / ω')
ax.set_title('Locking plateau of the forced Van der Pol oscillator')
plt.show()


# %%
# Fractional order
# ----------------
# With an order `alpha` below 1 the derivatives are Caputo derivatives, `D^alpha x = y` and
# `D^alpha y = μ (1 - x²) y - x`. The oscillation should still be self-sustained, and orbits from inside and from
# outside should wind onto one cycle. The amplitude of `x` on the cycle should be 2 for order 1 and shrink steadily as
# the order falls, since the memory of the fractional derivatives damps the motion.


def cycle_amplitude(start, order):
    """Return the largest displacement over the last 10 time units of a run of 40."""
    run = VanDerPolSystem(x=start, order=order).prepare().simulate(horizon=np.arange(401) * 0.1)
    return np.max(np.abs(run.get_values('oscillator.x')[-100:]))


orders = np.linspace(0.7, 0.95, 6)
amplitudes = {start: [cycle_amplitude(start, order) for order in orders] for start in (0.1, 3.0)}
fig, ax = plt.subplots(figsize=(6, 4))
for start, marker in ((0.1, 'o'), (3.0, 'x')):
    ax.plot(orders, amplitudes[start], marker, label=f'from x = {start}')
ax.axhline(2.0, color='black', linewidth=0.8, label='ordinary oscillator')
ax.set_xlabel('order alpha')
ax.set_ylabel('amplitude of x on the cycle')
ax.set_title('The memory shrinks the cycle')
ax.legend(fontsize=8)
plt.show()
