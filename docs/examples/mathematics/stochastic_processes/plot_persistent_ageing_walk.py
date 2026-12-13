"""
# Persistent ageing walk

Each walker draws a direction, up or down, and keeps it for longer the older the walk is: a direction drawn at step
`t` is held for `ceil(t^beta)` steps. This is the ageing walk of Thurner et al. Its decisions become rarer, so its
number of possible paths grows more slowly than `2^t`, and it belongs to the entropy class `(1, 1 / (1 - beta))`.
"""

# %%
# Six walkers start at 0 with `beta = 0.5` and take 299 steps. The system logs only the number of walkers, so after the
# run the positions of the six walkers are logged as time series, and the blueprint puts them first, as the primary
# view. Their straight runs grow longer with time.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.stochastic_processes import PersistentAgeingWalkSystem

SYSTEM = 'persistent_ageing_walk'


def states(trajectory, name):
    """Return a state of the walkers, one row per step."""
    return np.array([trajectory.get_agents('walkers', frame).values[name] for frame in range(len(trajectory.times))])


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/positions', name='positions', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    PersistentAgeingWalkSystem(n_walkers=6, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(300.0), observers=[observer])
)
positions = states(trajectory, 'x')
for walker in range(6):
    observer.recording_.send_columns(
        f'positions/walker_{walker}',
        indexes=[rr.TimeColumn('sim_time', duration=trajectory.times)],
        columns=rr.Scalars.columns(scalars=positions[:, walker]),
    )
observer.recording_.flush()

# %%
# Fewer and fewer decisions
# -------------------------
# All walkers share their decision times, so one walker is enough to count them. After `t` steps a walker has made
# `k(t) ~ t^(1 - beta) / (1 - beta)` decisions, the dashed lines, and has `2^k(t)` possible paths. For `beta = 0` it
# decides at every step, a simple random walk.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for beta in (0.0, 0.3, 0.5, 0.7):
    walk = PersistentAgeingWalkSystem(n_walkers=1, beta=beta, random_state=1)
    run = walk.prepare().simulate(horizon=np.arange(2001.0))
    decisions = states(run, 'decisions')[:, 0]
    (line,) = ax.loglog(run.times[1:], decisions[1:], label=f'beta = {beta}')
    ax.loglog(run.times[1:], run.times[1:] ** (1 - beta) / (1 - beta), '--', color=line.get_color(), linewidth=0.8)
ax.set_xlabel('step t')
ax.set_ylabel('decisions k(t)')
ax.set_title('Decisions grow as t^(1 - beta) / (1 - beta) (dashed)')
ax.legend()
plt.show()
