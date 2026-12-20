"""
# Oscillator death

Fifty limit-cycle oscillators turn on their unit circles until the strong global coupling is switched on, and then all
of them come to rest at 0. Every oscillator would oscillate alone, but with frequencies spread wider than the coupling
can pull together, the coupling kills the oscillations instead of synchronizing them.
"""

# %%
# The frequencies of the oscillators follow a Lorentzian of width `ω0 = 1.5`, above the critical width 1. The schedule
# keeps them uncoupled for 5 time units and then sets the coupling to `K = 3`. The default blueprint shows the real
# parts `x_j` of all oscillators as time series.

import math

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system, expect_error
from shared.physics.amplitude_death import OscillatorDeathSystem
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError

SYSTEM = 'oscillator_death'

system = OscillatorDeathSystem(n_oscillators=50, K=3.0, width=1.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)


def coupling_at(time):
    """Return no coupling for the first 5 time units and the coupling 3 afterwards."""
    return 0.0 if time < 5.0 else 3.0


frames = np.arange(281) * 0.05
coupling = (frames, np.array([coupling_at(time) for time in frames]))
trajectory = system.prepare().simulate(
    horizon=frames,
    data={'coupling_x.K': coupling, 'coupling_y.K': coupling},
    observers=[observer],
)

# %%
# Decay rate against the width of the frequencies
# -----------------------------------------------
# For a Lorentzian density, Bertin's linear analysis gives one collective mode that grows at the rate `1 - ω0`,
# whatever `K > 1`. Below the width 1 the oscillations should survive, and above it the mean amplitude should decay as
# `exp((1 - ω0) t)`, shown dashed, while the other modes decay faster at the rate `1 - K`.

widths = [0.5, 1.25, 1.5, 2.0]
fig, ax = plt.subplots(figsize=(6, 4))
for width in widths:
    system_system = OscillatorDeathSystem(n_oscillators=100, K=3.0, width=width)
    run = system_system.prepare().simulate(horizon=np.arange(201) * 0.1)
    times, amplitude = np.asarray(run.times), np.asarray(run.get_values('amplitude'))
    line = ax.semilogy(times, amplitude, label=f'ω0 = {width}')[0]
    if width > 1:
        anchor = np.searchsorted(times, 8.0)
        predicted = amplitude[anchor] * np.exp((1 - width) * (times - times[anchor]))
        ax.semilogy(times, predicted, '--', color=line.get_color())
ax.set_ylim(1e-6, 2)
ax.set_xlabel('time')
ax.set_ylabel('mean amplitude')
ax.set_title('Oscillator death above the critical width 1, K = 3')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the oscillations die above the critical width of the
# Lorentzian and quartic frequency densities and persist below it, and an unknown density is refused.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _decay_rate(times, values, start):
    """Return the slope of the logarithm of positive values after a start time."""
    selected = times >= start
    return np.polyfit(times[selected], np.log(values[selected]), 1)[0]


check_system(OscillatorDeathSystem(n_oscillators=50, K=3.0, width=1.5, random_state=0))
dying = OscillatorDeathSystem(n_oscillators=100, K=3.0, width=1.5, random_state=0).prepare().simulate(_horizon(20, 0.5))
amplitude = np.asarray(dying.get_values('amplitude'))
assert amplitude[-1] < 1e-3
assert math.isclose(_decay_rate(np.asarray(dying.times), amplitude, start=8.0), 1 - 1.5, rel_tol=0.1)
living = (
    OscillatorDeathSystem(n_oscillators=100, K=3.0, width=0.5, random_state=0).prepare().simulate(_horizon(20, 0.5))
)
assert living.get_values('amplitude')[-1] > 0.3
critical = (1 + math.sqrt(2 * 2.0 - 1)) / math.sqrt(2)
for factor, dead in ((1.2, True), (0.8, False)):
    quartic = OscillatorDeathSystem(
        n_oscillators=100,
        K=2.0,
        width=factor * critical,
        distribution='quartic',
        random_state=0,
    ).prepare()
    final = quartic.simulate(horizon=_horizon(40, 0.5)).get_values('amplitude')[-1]
    assert final < 1e-3 if dead else final > 0.3
with expect_error(ValidationError, 'lorentzian'):
    OscillatorDeathSystem(n_oscillators=10, distribution='gaussian').prepare()
