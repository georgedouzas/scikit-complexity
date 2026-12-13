"""
# Pólya urn

Each draw adds another ball of the drawn colour, so early luck is reinforced: the share of red balls
in each of six urns wanders at first and then freezes at its own random limit.
"""

# %%
# Six urns start with one red and one blue ball and make 200 draws. The system logs the number of balls of every
# colour, red first. After the run the share of red in every urn is logged as a time series, and the blueprint puts
# it first, as the primary view.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy import stats

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.stochastic_processes import PolyaUrnSystem

SYSTEM = 'polya_urn'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/share', name='share of red balls', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = PolyaUrnSystem(n_urns=6, random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201.0))
balls = trajectory.get_values('urns.balls')
share = balls[..., 0] / balls.sum(axis=-1)
for urn in range(6):
    observer.recording_.send_columns(
        f'share/urn_{urn}',
        indexes=[rr.TimeColumn('sim_time', duration=trajectory.times)],
        columns=rr.Scalars.columns(scalars=share[:, urn]),
    )
observer.recording_.flush()

# %%
# Beta limits
# -----------
# The share of red balls should converge in every urn, and over 2000 urns its limit should follow the beta distribution
# `Beta(red, blue)`: uniform for one ball of each colour, and `Beta(2, 1)`, of density `2x`, when the urn starts with
# two red balls and one blue.

fig, (shares, limits) = plt.subplots(1, 2, figsize=(11, 4))
shares.plot(trajectory.times, share)
shares.set_xlabel('draw')
shares.set_ylabel('share of red balls')
shares.set_title('Each urn freezes at its own share')
grid = np.linspace(0, 1, 100)
for red, color in ((1, 'C0'), (2, 'C1')):
    urns = PolyaUrnSystem(n_urns=2000, balls=(red, 1), random_state=1).prepare().simulate(horizon=np.arange(201.0))
    balls = urns.get_values('urns.balls')[-1]
    share = balls[:, 0] / balls.sum(axis=1)
    limits.hist(share, bins=20, range=(0, 1), density=True, alpha=0.5, color=color, label=f'red = {red}, blue = 1')
    limits.plot(grid, stats.beta.pdf(grid, red, 1), color=color)
limits.set_xlabel('share of red after 200 draws')
limits.set_ylabel('density')
limits.set_title('Limits follow Beta(red, blue)')
limits.legend()
fig.tight_layout()
plt.show()
