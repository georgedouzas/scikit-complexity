"""
# Panic in a flocking crowd

Three hundred agents fill a dense periodic box, the setting of section 10.5 of Charbonneau (2017). Calm agents keep a
small target speed, follow the velocities of the agents around them, and feel little noise. A few panicked agents
instead run faster, barely flock, and feel a strong random force. All agents repel each other when they overlap. A
crowd of only calm agents soon moves as one flock, and the panicked agents break that order. The primary view shows the
crowd with one agent in ten panicked.
"""

# %%
# `ActivePassiveFlockingSystem` holds two populations, the first `n_active` agents and the others. The calm first
# population has the flocking amplitude, target speed, and noise `(alpha, v0, eta) = (1, 0.02, 0.1)`, and the panicked
# second population `(0.1, 0.05, 10)`. Both share the propulsion `mu = 10`, the radius 0.025, the repulsion
# `epsilon = 25`, and the flocking radius 0.1 of the section.

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.active_matter import ActivePassiveFlockingSystem

SYSTEM = 'panicking_crowd'
N_AGENTS = 300
CALM = {'alpha': 1.0, 'v0': 0.02, 'eta': 0.1}
PANICKED = {'passive_alpha': 0.1, 'passive_v0': 0.05, 'passive_eta': 10.0}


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


system = crowd(30)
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
trajectory = system.simulate(observers=[observer])

# %%
# Snapshot and order of the calm agents
# -------------------------------------
# The left panel shows the crowd at the end of the primary run, with the panicked agents in red. The right panel shows
# the polarization of the calm agents, the modulus of their mean velocity over their mean speed, for no panicked agent,
# one in ten, and one in five. Without panic the calm agents should align almost at once and stay at a polarization
# near 1, while their speed settles near 0.12, above the target 0.02 since the flocking force pushes them on. Each
# panicked agent should run faster than the calm ones and lower their polarization, the more so the more of them there
# are.

positions = trajectory.get_values('agents.x')[-1]
panicked = np.arange(N_AGENTS) >= system.n_active
fig, (snapshot, order) = plt.subplots(1, 2, figsize=(10, 4.5))
snapshot.scatter(*positions[~panicked].T, s=14, color='tab:blue', label='calm')
snapshot.scatter(*positions[panicked].T, s=14, color='tab:red', label='panicked')
snapshot.set_xlim(0.0, size)
snapshot.set_ylim(0.0, size)
snapshot.set_aspect('equal')
snapshot.set_title('Crowd after 50 time units, one agent in ten panicked')
snapshot.legend(loc='upper right')
for n_panicked, color in ((0, 'tab:blue'), (30, 'tab:orange'), (60, 'tab:red')):
    run = trajectory if n_panicked == 30 else crowd(n_panicked).simulate()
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
