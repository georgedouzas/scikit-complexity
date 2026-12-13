"""
# Logistic map

As the growth rate `r` rises from 2.8 to 4, the long-run value of `x` splits into 2, 4, 8, ... branches at ever closer
values of `r`, and past `r ≈ 3.57` it fills whole bands: the period-doubling route to chaos, with windows of order
such as the period-3 window near `r = 3.83`.
"""

# %%
# The map runs at the chaotic rate `r = 3.7`, and the system logs `x` as a time series. The orbit diagram, the values
# that `x` visits after a transient of 500 steps at 400 values of `r`, is logged once as points, and the blueprint puts
# it first, as the primary view. The dotted path `logistic.r` sets the rate of every run on one prepared copy of the
# system, so the map is compiled once for all 400 rates.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.core.analysis import lyapunov
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import orbit_diagram
from skcomplex.systems.mathematics.dynamical_systems import LogisticMapSystem

SYSTEM = 'logistic_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/orbit_diagram',
            name='orbit diagram',
            visual_bounds=rrb.VisualBounds2D(x_range=[275, 405], y_range=[-102, 2]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x at r = 3.7', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = LogisticMapSystem(r=3.7).prepare().simulate(horizon=np.arange(201), observers=[observer])
rates = np.linspace(2.8, 4.0, 400)
diagram = orbit_diagram(LogisticMapSystem(), 'logistic.r', rates, 'map.x', transient=500, keep=100)
points = np.array(
    [(100 * r, -100 * x) for r, values in zip(rates, diagram.points, strict=True) for x in values],
)
observer.recording_.log('orbit_diagram', rr.Points2D(points, radii=0.12, colors=[90, 170, 255]), static=True)
observer.recording_.flush()

# %%
# Lyapunov exponent along the cascade
# -----------------------------------
# The largest Lyapunov exponent should touch 0 at every period doubling, stay negative on the periodic branches and in
# the periodic windows, and turn positive where the orbit diagram fills bands, reaching `ln 2` at `r = 4`.

sample = np.linspace(2.8, 4.0, 41)
exponents = [
    lyapunov(
        LogisticMapSystem(r=3.7),
        kind_params={'until': 1000, 'parameters': {'logistic.r': r}},
    ).exponents[0]
    for r in sample
]
fig, (orbits, exponent_axes) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
orbits.plot(points[:, 0] / 100, -points[:, 1] / 100, ',', color='C0')
orbits.set_ylabel('long-run x')
orbits.set_title('Orbit diagram and Lyapunov exponent of the logistic map')
exponent_axes.plot(sample, exponents, '.-', color='C3')
exponent_axes.axhline(0, color='black', linewidth=0.8)
exponent_axes.axhline(np.log(2), color='black', linestyle=':', label='ln 2')
exponent_axes.set_ylim(-1.5, 1)
exponent_axes.set_xlabel('growth rate r')
exponent_axes.set_ylabel('Lyapunov exponent')
exponent_axes.legend(loc='lower left')
fig.tight_layout()
plt.show()
