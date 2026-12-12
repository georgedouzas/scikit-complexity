"""
# Flocking with active and passive agents

Forty-five active agents move among 297 passive ones in a dense periodic box, the setting of figure 10.7 of Charbonneau
(2017). Active agents keep a target speed and follow the velocities of the agents around them, while passive agents only
slow down. All agents repel each other when they overlap. The active agents gather into flocks that open channels
through the crowd, and the passive agents settle into still patches. The two kinds have different colours in the
primary view.
"""

# %%
# The agents start at uniform random positions, with velocity components up to 1. The radius `r_0 = 0.025`, the
# repulsion `epsilon = 25`, the flocking radius 0.1, the flocking amplitude 1, the target speed 0.02, the propulsion
# `mu = 10`, and the random force `eta = 0.1` are those of table 10.1, which give the compactness 0.672. Passive agents
# do not flock, as Silverberg et al. (2013) state and as the still passive agents of the figure require.

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.active_matter import ActivePassiveFlockingSystem

SYSTEM = 'active_passive_flocking'
N_AGENTS = 300
CALM = {'alpha': 1.0, 'v0': 0.02, 'eta': 0.1}
PANICKED = {'passive_alpha': 0.1, 'passive_v0': 0.05, 'passive_eta': 10.0}


system = ActivePassiveFlockingSystem(backend=NumbaBackend(), random_state=0).prepare()
size = system.system_.space.extent[0]
box = rrb.Spatial2DView(
    origin='/',
    name='agents',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, size), y_range=(-size, 0.0)),
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.simulate(horizon=np.arange(101) * 0.5, observers=[observer])

# %%
# Snapshot and mean distances
# ---------------------------
# The left panel shows the agents at the end of the primary run. The right panel compares the mean distance within each
# kind of agent with and without the flocking force. From a uniform start both distances are near 0.38. With flocking
# on, the mean distance between the active agents should fall below the one between the passive agents, and with
# flocking off the two should stay together. The mean distance is a coarse measure in a periodic box, so the snapshot
# is the better guide to the flocks.

positions = trajectory.get_values('agents.x')[-1]
# The group holds the 45 active agents first, so the kinds come from the order of the agents.
active = np.arange(len(positions)) < system.n_active
fig, (snapshot, distance) = plt.subplots(1, 2, figsize=(10, 4.5))
snapshot.scatter(*positions[~active].T, s=14, color='tab:green', label='passive')
snapshot.scatter(*positions[active].T, s=14, color='tab:red', label='active')
snapshot.set_xlim(0.0, size)
snapshot.set_ylim(0.0, size)
snapshot.set_aspect('equal')
snapshot.set_title('Agents after 50 time units')
snapshot.legend(loc='upper right')
without = (
    ActivePassiveFlockingSystem(alpha=0.0, backend=NumbaBackend(), random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101) * 0.5)
)
distance.plot(trajectory.times, trajectory.get_values('active_distance'), color='tab:red', label='active, flocking on')
distance.plot(
    trajectory.times,
    trajectory.get_values('passive_distance'),
    color='tab:green',
    label='passive, flocking on',
)
distance.plot(
    without.times,
    without.get_values('active_distance'),
    color='tab:red',
    linestyle=':',
    label='active, flocking off',
)
distance.plot(
    without.times,
    without.get_values('passive_distance'),
    color='tab:green',
    linestyle=':',
    label='passive, flocking off',
)
distance.set_xlabel('time')
distance.set_ylabel('mean distance')
distance.set_title('Active agents gather only with the flocking force')
distance.legend()
fig.tight_layout()
plt.show()

# %%
# Panic in a flocking crowd
# -------------------------
# The second population need not be passive. In section 10.5 of Charbonneau (2017) three hundred agents fill the box.
# Calm agents, the first `n_active`, have the flocking amplitude, target speed, and noise `(alpha, v0, eta) = (1, 0.02,
# 0.1)`, and panicked agents, the others, `(0.1, 0.05, 10)`: they run faster, barely flock, and feel a strong random
# force. The left panel shows the crowd at the end of a run with one agent in ten panicked, the panicked agents in red.
# The right panel shows the polarization of the calm agents, the modulus of their mean velocity over their mean speed,
# for no panicked agent, one in ten, and one in five. Without panic the calm agents should align almost at once and stay
# at a polarization near 1, while their speed settles near 0.12, above the target 0.02 since the flocking force pushes
# them on. Each panicked agent should run faster than the calm ones and lower their polarization, the more so the more
# of them there are.


def crowd(n_panicked):
    """Return the crowd of section 10.5 with the given number of panicked agents, ready to run."""
    system = ActivePassiveFlockingSystem(
        n_agents=N_AGENTS,
        n_active=N_AGENTS - n_panicked,
        **CALM,
        **PANICKED,
        backend=NumbaBackend(),
        random_state=0,
    )
    return system.prepare()


panic = crowd(30).simulate(horizon=np.arange(101) * 0.5)
positions = panic.get_values('agents.x')[-1]
panicked = np.arange(N_AGENTS) >= N_AGENTS - 30
fig, (snapshot, order) = plt.subplots(1, 2, figsize=(10, 4.5))
snapshot.scatter(*positions[~panicked].T, s=14, color='tab:blue', label='calm')
snapshot.scatter(*positions[panicked].T, s=14, color='tab:red', label='panicked')
snapshot.set_xlim(0.0, size)
snapshot.set_ylim(0.0, size)
snapshot.set_aspect('equal')
snapshot.set_title('Crowd after 50 time units, one agent in ten panicked')
snapshot.legend(loc='upper right')
for n_panicked, color in ((0, 'tab:blue'), (30, 'tab:orange'), (60, 'tab:red')):
    run = panic if n_panicked == 30 else crowd(n_panicked).simulate(horizon=np.arange(101) * 0.5)
    speeds = np.linalg.norm(run.get_values("agents.x'")[-20:], axis=-1)
    calm_speed = speeds[:, : N_AGENTS - n_panicked].mean()
    label = f'{n_panicked} panicked, calm speed {calm_speed:.3f}'
    if n_panicked:
        label += f', panicked speed {speeds[:, N_AGENTS - n_panicked :].mean():.3f}'
    order.plot(run.times, run.get_values('polarization'), color=color, label=label)
order.set_xlabel('time')
order.set_ylabel('polarization of the calm agents')
order.set_ylim(0.0, 1.05)
order.set_title('Panicked agents break the order of the calm ones')
order.legend(loc='lower right', fontsize='small')
fig.tight_layout()
plt.show()
