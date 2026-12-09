"""
# Rössler

The trajectory spirals out from the centre of the `x, y` plane, is lifted in a sudden spike of `z`, and is reinjected
near the centre: one band that is stretched and folded over itself at every turn, the simplest strange attractor.
Weakly coupled copies with slightly different frequencies keep their chaotic amplitudes but lock their phases.
"""

# %%
# The system logs its three states as time series. After the run, the whole trajectory is logged once more as a line in
# three dimensions, and the blueprint puts that view of the attractor first, as the primary view.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.signal import find_peaks

from skcomplex.core.analysis import lyapunov, spectrum
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.dynamical_systems import RosslerSystem

SYSTEM = 'rossler'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
camera = rrb.EyeControls3D(position=(0.0, -42.0, 18.0), look_target=(1.0, 0.0, 7.0), eye_up=(0.0, 0.0, 1.0))
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', eye_controls=camera, line_grid=False),
        rrb.TimeSeriesView(
            origin='/rossler',
            name='x, y, z',
            axis_x=whole_run,
            defaults=[rr.SeriesLines.from_fields(widths=1.5)],
        ),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=25)
trajectory = RosslerSystem().prepare().simulate(observers=[observer], horizon=np.arange(6001) * 0.05)
points = np.column_stack([trajectory.get_values(f'rossler.{state}') for state in 'xyz'])[400:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.06, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# Return map of the maxima and spectrum
# -------------------------------------
# Over a longer run of 3000 time units, each maximum of `x` should be almost a function of the previous one, a
# single-humped curve like the logistic map, which is how the fold of the band makes the flow chaotic. The power
# spectrum of `x` should keep a sharp peak at the mean rotation frequency near 1 / 6 above a broad chaotic background.

x = RosslerSystem().prepare().simulate(horizon=np.arange(60001) * 0.05).get_values('rossler.x')[400:]
maxima = x[find_peaks(x)[0]]
power = spectrum(x, kind_params={'dt': 0.05})
frequencies, density = power.frequencies, power.power[0]
fig, (returns, power) = plt.subplots(1, 2, figsize=(10, 4))
returns.plot(maxima[:-1], maxima[1:], '.', markersize=5)
returns.set_xlabel('maximum $x_n$')
returns.set_ylabel('next maximum $x_{n+1}$')
returns.set_title(f'Return map of {len(maxima)} maxima of x')
power.semilogy(frequencies, density)
power.axvline(1 / 6, color='black', linestyle=':', label='frequency 1 / 6')
power.set_xlim(0, 1)
power.set_ylim(density[frequencies < 1].min() / 2, 5 * density.max())
power.set_xlabel('frequency')
power.set_ylabel('power')
power.set_title('A sharp peak over a chaotic background')
power.legend()
fig.tight_layout()
plt.show()


# %%
# Phase synchronization of coupled copies
# ---------------------------------------
# Two copies with the frequencies `1 ± 0.02`, coupled through their second coordinate with the strength `k`, keep their
# chaotic amplitudes. The phase of each copy is the angle `atan2(y, x)` of its rotation in the `x, y` plane. Without
# coupling the phase difference should drift by about `2 * 0.02` per unit time, and above the threshold of phase
# synchronization, near `k = 0.04`, it should stay bounded within a fraction of a turn.

fig, ax = plt.subplots(figsize=(6, 4))
for coupling in [0.0, 0.02, 0.06]:
    pair = RosslerSystem(n_oscillators=2, k=coupling, mismatch=0.02, random_state=0)
    run = pair.prepare().simulate(horizon=np.arange(5001) * 0.1)
    phases = [
        np.unwrap(np.arctan2(np.ravel(run.get_values(f'{name}.y')), np.ravel(run.get_values(f'{name}.x'))))
        for name in ('rossler_0', 'rossler_1')
    ]
    ax.plot(run.times, (phases[1] - phases[0]) / (2 * np.pi), label=f'k = {coupling}')
ax.set_xlabel('time')
ax.set_ylabel('phase difference (turns)')
ax.set_title('Phase locking of two chaotic copies')
ax.legend()
plt.show()


# %%
# Master stability function
# -------------------------
# Identical copies coupled through `x` on a network synchronise when every nonzero eigenvalue of the Laplacian, times
# the coupling strength, gives a value `alpha` where the master stability function, the largest Lyapunov exponent of
# the differences between the copies, is negative. The kind `'master-stability'` of `lyapunov` computes it. As in
# figure 10.4 of Datseris and Parlitz (2022), it should be positive at `alpha = 0`, where the copies separate as the
# chaotic flow does, negative on a bounded interval from about 0.2 to about 4, and positive again beyond it, where a
# strong coupling desynchronises the copies.

alphas = np.linspace(0.0, 6.0, 31)
settings = {'coupling': ['rossler.x'], 'alphas': alphas, 'until': 200, 'transient': 20}
master = lyapunov(RosslerSystem(), kind='master-stability', kind_params=settings)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(master.alphas, master.exponents, 'o-', markersize=4)
ax.axhline(0.0, color='black', linewidth=0.5)
ax.fill_between(master.alphas, master.exponents, 0.0, where=master.exponents < 0, alpha=0.2, label='synchronises')
ax.set_xlabel(r'$\alpha$, coupling times Laplacian eigenvalue')
ax.set_ylabel('largest exponent of the differences')
ax.set_title('Master stability function, coupling through x')
ax.legend()
fig.tight_layout()
plt.show()
