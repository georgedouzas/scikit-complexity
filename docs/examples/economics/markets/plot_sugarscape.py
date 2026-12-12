"""
# Sugarscape

Foragers of random vision and metabolism roam a landscape with two peaks of regrowing sugar. The short-sighted and
the hungry starve, the population falls to the number the landscape can feed, and the wealth of the survivors becomes
highly unequal.
"""

# %%
# Four hundred foragers start on random cells of a 50 by 50 grid with 5 to 25 units of sugar, a vision of 1 to 6
# cells, and a metabolism of 1 to 4 units a step. Every step each moves to the richest free cell it sees along the
# four lattice directions, harvests it, and burns its metabolism, and every cell grows back one unit of sugar up to its
# capacity of 0 to 4. The view shows the sugar on the cells, from empty (purple) to full (yellow), and the foragers in
# white, which gather on the two peaks.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.economics.markets import SugarscapeSystem

SYSTEM = 'sugarscape'
STEPS = 300

whole = rrb.TimeRangeBoundary.infinite()
landscape = rrb.Spatial2DView(
    origin='/',
    contents=['/patches/**', '/foragers/**'],
    name='landscape',
    overrides={
        'patches': rr.Points2D.from_fields(radii=0.4).visualizer(),
        'foragers': rr.Points2D.from_fields(colors=[240, 240, 240], radii=0.45).visualizer(),
    },
)
census = rrb.TimeSeriesView(
    origin='/population',
    name='population',
    axis_x=rrb.TimeAxis(view_range=rrb.TimeRange(start=whole, end=whole)),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(landscape, census, row_shares=[2, 1]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SugarscapeSystem(shape=(50, 50), n_foragers=400, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(horizon=100, observers=[observer])

# %%
# Carrying capacity and inequality
# --------------------------------
# Downey (2018 ch. 9) finds that the population drops quickly and then levels off at the carrying capacity of the
# landscape, and that the wealth of the survivors is skewed. The Gini coefficient of wealth should rise from that of
# the uniform initial endowments, about 0.22, to well above 0.3, and the Lorenz curve of the final wealth should sag
# far below the line of equality.

times = trajectory.times
inequality = trajectory.get_values('gini')
wealth = np.sort(trajectory.get_agents('foragers', len(times) - 1).values['sugar'])
lorenz = np.r_[0.0, np.cumsum(wealth) / wealth.sum()]
fig, (population, gini_axis, lorenz_axis) = plt.subplots(1, 3, figsize=(13, 4))
population.plot(times, trajectory.get_values('population'))
population.set_xlabel('step')
population.set_ylabel('foragers')
population.set_title('The population falls to a carrying capacity')
gini_axis.plot(times, inequality)
gini_axis.axhline(0.3, color='grey', linestyle=':')
gini_axis.set_xlabel('step')
gini_axis.set_ylabel('Gini coefficient of wealth')
gini_axis.set_title('Wealth becomes unequal')
lorenz_axis.plot(np.linspace(0, 1, len(lorenz)), lorenz, label=f'final wealth, Gini {inequality[-1]:.2f}')
lorenz_axis.plot([0, 1], [0, 1], color='black', linestyle='--', label='equality')
lorenz_axis.set_xlabel('share of foragers')
lorenz_axis.set_ylabel('share of wealth')
lorenz_axis.set_title('Lorenz curve')
lorenz_axis.legend()
fig.tight_layout()
plt.show()

# %%
# Finite lifespans and replacement
# --------------------------------
# Downey's foragers also age: each lives an integer lifespan drawn from 60 to 100 steps, and a forager that dies of
# age or hunger is replaced by a new random one, with its own vision, metabolism, sugar, and lifespan, on a random free
# cell. The population then stays at 250, and the wealth reaches a stationary distribution instead of piling up with
# the survivors: the Gini coefficient should level off, and the distribution of wealth, pooled over the last hundred
# steps, should keep its shape from one window of a hundred steps to the next.

mortal = SugarscapeSystem(n_foragers=250, lifespan=(60, 100), replace=True, random_state=0)
replaced = mortal.prepare().simulate(horizon=STEPS)
gini = np.asarray(replaced.get_values('gini'), dtype=float)
fig, (census_axis, gini_axis, cdf_axis) = plt.subplots(1, 3, figsize=(13, 4))
census_axis.plot(replaced.times, replaced.get_values('population'))
census_axis.set_xlabel('step')
census_axis.set_ylabel('foragers')
census_axis.set_title('Replacement keeps the population')
gini_axis.plot(replaced.times, gini)
gini_axis.set_xlabel('step')
gini_axis.set_ylabel('Gini coefficient of wealth')
gini_axis.set_title(f'Stationary Gini {gini[STEPS - 100 :].mean():.2f}')
for start, style in ((STEPS - 200, ':'), (STEPS - 100, '-')):
    pooled = np.sort(
        np.concatenate([replaced.get_agents('foragers', frame).values['sugar'] for frame in range(start, start + 100)]),
    )
    cdf_axis.plot(pooled, np.linspace(0, 1, len(pooled)), style, label=f'steps {start} to {start + 100}')
cdf_axis.set_xscale('log')
cdf_axis.set_xlabel('wealth')
cdf_axis.set_ylabel('share of foragers with less')
cdf_axis.set_title('A stationary distribution of wealth')
cdf_axis.legend()
fig.tight_layout()
plt.show()
