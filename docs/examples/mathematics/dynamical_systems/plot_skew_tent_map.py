"""
# Skew tent map

One hundred points start in an interval of width 0.01 and spread over the whole unit interval within about ten steps.
After that they cover it evenly, since the skew tent map keeps the uniform density for any position of its top.
"""

# %%
# The ensemble iterates the map with its top at `a = 0.3` for 40 steps. After the run, the cells of
# a grid of 25 bins of `x` (rows, 0 at the bottom) that hold a point at each of the first 30 steps (columns) are logged
# once as an image, a thin line that fans out to fill the column, and the blueprint puts it first, as the primary view.

import math

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.mathematics.chaotic_ensembles import SkewTentMapSystem
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'skew_tent_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/spreading',
            name='where the points are, step by step',
            visual_bounds=rrb.VisualBounds2D(x_range=[0, 360], y_range=[0, 300]),
        ),
        rrb.TimeSeriesView(origin='/points', name='x', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = SkewTentMapSystem(n_points=100, a=0.3, random_state=0).prepare().simulate(observers=[observer], horizon=40)
occupied = [np.histogram(row, bins=25, range=(0, 1))[0] > 0 for row in trajectory.get_values('points.x')[:30]]
image = np.where(np.array(occupied).T[::-1, :, None], [255, 170, 40], [20, 20, 30]).astype(np.uint8)
observer.recording_.log('spreading', rr.Image(image.repeat(12, axis=0).repeat(12, axis=1)), static=True)
observer.recording_.flush()

# %%
# Return map and invariant density
# --------------------------------
# Successive values of every point should lie on the two branches of the tent, `x / a` and `(1 - x) / (1 - a)`. The
# values of the last 30 steps, pooled over the ensemble, should give a flat histogram at the density 1 that Bertin
# derives from the Perron-Frobenius equation `p(x) = a p(ax) + (1 - a) p(1 - (1 - a) x)`.

values = trajectory.get_values('points.x')
fig, (branches, density) = plt.subplots(1, 2, figsize=(10, 4))
branches.plot(values[:-1].ravel(), values[1:].ravel(), '.', markersize=1, alpha=0.3)
branches.set_xlabel('$x_t$')
branches.set_ylabel('$x_{t+1}$')
branches.set_title('Return map: the two branches of the tent')
density.hist(values[10:].ravel(), bins=20, range=(0, 1), density=True, label='simulated, last 30 steps')
density.axhline(1.0, color='black', label='invariant density $p(x) = 1$')
density.set_ylim(0, 1.5)
density.set_xlabel('x')
density.set_ylabel('density')
density.set_title('The ensemble is uniform on [0, 1]')
density.legend(loc='lower center')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the skew tent map spreads a small cloud of points
# uniformly over the interval.


def _assert_uniform(points):
    """Assert that every bin of the histogram of points on the unit interval is within the sampling error."""
    counts, _ = np.histogram(points, bins=BINS, range=(0.0, 1.0))
    expected = points.size / BINS
    error = math.sqrt(points.size * (1 / BINS) * (1 - 1 / BINS))
    assert np.all(np.abs(counts - expected) < STANDARD_DEVIATIONS * error)


BINS = 20


STANDARD_DEVIATIONS = 4


ENSEMBLE_SIZE = 10000


STEPS = 200


check_system(SkewTentMapSystem(n_points=100, a=0.3, random_state=0))

# Check that 10000 points iterated 200 steps fill every one of 20 bins within four binomial deviations.
for a in [0.3, 0.8]:
    system = SkewTentMapSystem(n_points=ENSEMBLE_SIZE, a=a, random_state=1).prepare()
    points = system.simulate(np.arange(STEPS + 1.0)).get_values('points.x')
    assert np.ptp(points[0]) <= 0.01
    _assert_uniform(points[-1])
