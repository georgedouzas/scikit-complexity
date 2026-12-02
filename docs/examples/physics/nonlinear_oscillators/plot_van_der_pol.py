"""
# Van der Pol

The oscillator pumps energy in at small amplitude and dissipates it at large amplitude, so every start ends on the same
limit cycle: a self-sustained oscillation of amplitude close to 2 that does not depend on the initial condition.
Pushed by a periodic force, it gives up its own rhythm and locks to the drive over a whole plateau of driving
frequencies.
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
trajectory = system.prepare().simulate(observers=[observer])

# %%
# Attraction to the limit cycle
# -----------------------------
# Orbits started inside and outside the cycle should spiral onto the same closed curve in the phase plane, whose
# largest displacement is close to 2 for every `μ`.

fig, ax = plt.subplots(figsize=(6, 4))
for x, v in [(0.1, 0.0), (4.0, 6.0), (-3.0, -8.0)]:
    run = VanDerPolSystem(x=x, v=v, mu=3.0).prepare().simulate(until=30, dt=0.02)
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
    run = VanDerPolSystem(x=2.0, v=0.0, mu=1.0, A=0.3, omega=omega).prepare().simulate(until=400, dt=0.025)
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
