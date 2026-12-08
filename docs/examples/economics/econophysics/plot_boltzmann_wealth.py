"""
# Boltzmann wealth

Every agent starts with one unit of wealth and, each step, gives one unit to a random agent if it has any. Although
the rule treats everyone alike, chance alone concentrates the wealth: the distribution relaxes to an exponential,
Boltzmann-like law, with many agents at zero and a few rich ones, and the Gini coefficient climbs from zero to about
0.6.
"""

# %%
# Three hundred agents trade for 200 steps. The system has no inequality measure of its own, so an observable adds the
# Gini coefficient of the wealth of the traders, which the blueprint shows.

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from skcomplex.core.analysis import distribution
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable
from skcomplex.systems.economics.econophysics import BoltzmannWealthSystem

SYSTEM = 'boltzmann_wealth'
STEPS = 200


def gini(wealth: np.ndarray) -> float:
    """Return the Gini coefficient of the wealth."""
    return distribution(wealth, kind='gini').gini


system = BoltzmannWealthSystem(n_agents=300)
observables = [Observable('gini', group='traders', variable='wealth', kind=gini)]
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/gini', name='Gini coefficient', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    system.set_params(observables=observables, random_state=0).prepare().simulate(horizon=STEPS, observers=[observer])
)

# %%
# Stationary distribution of wealth
# ---------------------------------
# Pooling the wealth of all agents over the second half of the run, the probability of holding `w` units should fall
# by a constant factor per unit, a straight line on a logarithmic axis, as for a Boltzmann distribution of energy. The
# Lorenz curve, the share of wealth held by the poorest fraction of agents, should bow far below the line of equality.

wealth = np.concatenate(
    [trajectory.get_agents('traders', frame).values['wealth'] for frame in range(STEPS // 2, STEPS + 1)],
)
counts = np.bincount(wealth.astype(int)) / len(wealth)
units = np.arange(len(counts))
slope, intercept = np.polyfit(units[1:8], np.log(counts[1:8]), 1)
final = np.sort(trajectory.get_agents('traders', STEPS).values['wealth'])
fig, (law, lorenz) = plt.subplots(1, 2, figsize=(10, 4))
law.semilogy(units, counts, 'o', label='simulation')
law.semilogy(units, np.exp(intercept + slope * units), 'k--', lw=0.8, label=f'exp(-w / {-1 / slope:.2f})')
law.set_xlabel('wealth w')
law.set_ylabel('probability P(w)')
law.set_title('An exponential distribution of wealth')
law.legend()
lorenz.plot(np.linspace(0, 1, len(final) + 1), np.r_[0, np.cumsum(final)] / final.sum(), label='Lorenz curve')
lorenz.plot([0, 1], [0, 1], 'k:', label='equality')
lorenz.set_xlabel('share of agents, poorest first')
lorenz.set_ylabel('share of wealth')
lorenz.set_title(f'Final Gini coefficient {gini(final):.2f}')
lorenz.legend()
fig.tight_layout()
plt.show()

# %%
# Sweep and pair exchange
# -----------------------
# The run above is a sweep, the update `'random-sequential'`: every step every agent with wealth gives once, so even
# an agent paid earlier in the step gives once more. Under the pair exchange, the update `'random-site'`, a step is as
# many exchanges as agents, each between a random ordered pair, and the stationary law is the geometric
# Boltzmann-Gibbs law `(1/2)^(w+1)` for the mean wealth 1, with exactly half the agents broke. The sweep leaves fewer
# agents broke.

laws = {}
for update in ('random-sequential', 'random-site'):
    run = BoltzmannWealthSystem(n_agents=300, update=update, random_state=0).prepare().simulate(horizon=STEPS)
    pooled = np.concatenate(
        [run.get_agents('traders', frame).values['wealth'] for frame in range(STEPS // 2, STEPS + 1)],
    ).astype(int)
    laws[update] = np.bincount(pooled, minlength=8)[:8] / len(pooled)
units = np.arange(8)
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(units, laws['random-sequential'], 'o', label=f'sweep, broke {laws["random-sequential"][0]:.3f}')
ax.semilogy(units, laws['random-site'], 's', label=f'pair exchange, broke {laws["random-site"][0]:.3f}')
ax.semilogy(units, 0.5 ** (units + 1), 'k--', lw=0.8, label='geometric (1/2)^(w+1)')
ax.set_xlabel('wealth w')
ax.set_ylabel('probability P(w)')
ax.set_title('The pair exchange reaches the geometric law')
ax.legend()
fig.tight_layout()
plt.show()
