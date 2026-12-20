"""
# Repressilator

Three genes in a ring, each repressing the next, cannot settle: when one protein is high it silences the next gene,
which releases the third, which silences the first. The proteins oscillate one after another, a third of a period
apart.
"""

# %%
# The example builds `RepressilatorSystem` with Elowitz and Leibler's rates and starts it with only the first protein.
# The observer saves every third frame with the default blueprint, whose primary view is the time series of the mRNA and
# protein counts.

import math

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.systems_biology_genes import RepressilatorSystem
from shared.checks import check_system
from skcomplex.core.analysis import correlation
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'repressilator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = RepressilatorSystem().prepare().simulate(observers=[observer], horizon=300)

# %%
# Deterministic and noisy oscillations
# ------------------------------------
# The differential equations should give regular oscillations of the three proteins in turn. The same rates as a jump
# process of single molecules should still oscillate, with irregular amplitudes and periods.

deterministic = trajectory
noisy = RepressilatorSystem(mode='jump').set_params(random_state=0).prepare().simulate(horizon=300)
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for ax, trajectory, title in zip(axes, [deterministic, noisy], ['Differential equations', 'Jump process'], strict=True):
    for gene in range(3):
        ax.plot(trajectory.times, trajectory.get_values(f'gene_{gene}.p'), label=f'protein {gene}')
    ax.set_ylabel('protein count')
    ax.set_title(title)
axes[0].legend(loc='upper right')
axes[1].set_xlabel('time (min)')
spread = np.std(noisy.get_values('gene_0.p')[noisy.times > 100]) / np.mean(
    noisy.get_values('gene_0.p')[noisy.times > 100],
)
fig.suptitle(f'Proteins peak in turn; coefficient of variation with noise {spread:.2f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and it oscillates as equations and as jumps with the same
# period.

TOLERANCE = 0.1


def _autocorrelation_period(series, dt):
    """Return the period of a noisy oscillation, the lag of the first autocorrelation peak after its first zero."""
    values = correlation(np.asarray(series) - np.mean(series)).correlation[0]
    first_negative = int(np.argmax(values < 0))
    window = values[first_negative : first_negative + len(values) // 2]
    return (first_negative + int(np.argmax(window))) * dt


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(RepressilatorSystem())

# The repressilator oscillates as ODEs and as a jump process, with periods within 10%.
periods = []
for mode in ('rate', 'jump'):
    system = RepressilatorSystem(mode=mode).prepare().system_
    trajectory = system.set_params(random_state=1).prepare().simulate(horizon=_horizon(250, 0.5))
    protein = trajectory.get_values('gene_0.p')[trajectory.times > 50]
    assert protein.max() > 3 * max(protein.min(), 1.0)
    periods.append(_autocorrelation_period(protein, 0.5))
deterministic, stochastic_period = periods
assert abs(stochastic_period - deterministic) <= TOLERANCE * deterministic
