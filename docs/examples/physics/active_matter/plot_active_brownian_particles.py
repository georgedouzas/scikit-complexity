"""
# Active Brownian particles

Self-propelled colloids swim at a constant speed along their own heading, which turns by rotational diffusion. Over
times shorter than the persistence time `1 / D_r` each particle moves in a nearly straight line. Over longer times its
heading forgets its start and it diffuses, much faster than a passive particle. The view shows 200 swimmers spread
over a periodic square, each following its own persistent, wandering path.
"""

# %%
# The example builds `ActiveBrownianParticlesSystem` with speed `v = 3`, translational diffusion `D_t = 0.1`, and
# rotational diffusion `D_r = 1` in a square of side 50. The Euler-Maruyama stepper takes steps of 0.01 and the
# observer saves every frame of 0.1. The blueprint shows the square with the swimmers drawn larger than the system's
# visual does, so they read in the gallery thumbnail.

import math
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.active_matter_particles import ActiveBrownianParticlesSystem
from shared.physics.particles import ActiveDiffusionInteraction, ActiveParticleElement, SelfPropulsionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.solvers import SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Interaction, System
from skcomplex.types import Role

SYSTEM = 'active_brownian_particles'

system = ActiveBrownianParticlesSystem(random_state=0)
view = rrb.Spatial2DView(
    origin='/swimmers',
    name='swimmers',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0, 50), y_range=(-50, 0)),
    overrides={'swimmers': rr.Points2D.from_fields(radii=0.5).visualizer()},
)
blueprint = rrb.Blueprint(
    view,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# From ballistic swimming to enhanced diffusion
# ---------------------------------------------
# The mean squared displacement of an active Brownian particle in the plane is
# `4 D_t t + (2 v^2 / D_r) (t - (1 - exp(-D_r t)) / D_r)`: ballistic, `v^2 t^2`, below `1 / D_r`, and diffusive with
# the effective coefficient `D_t + v^2 / (2 D_r)` above it. Particles in a box far larger than their excursions
# should follow this law for two rotational diffusion coefficients.

fig, ax = plt.subplots(figsize=(7, 4))
for rotation, color in ((1.0, 'tab:blue'), (0.1, 'tab:orange')):
    system_r = ActiveBrownianParticlesSystem(n_particles=500, D_r=rotation, size=1e5, random_state=1)
    run = system_r.set_params(solver=solver).prepare().simulate(horizon=np.arange(401) * 0.1)
    positions = run.get_values('swimmers.x')
    times = run.times[1:]
    squared = np.mean(np.sum((positions[1:] - positions[0]) ** 2, axis=-1), axis=1)
    exact = 4 * 0.1 * times + 2 * 9 / rotation * (times - (1 - np.exp(-rotation * times)) / rotation)
    ax.loglog(times, squared, 'o', markersize=3, color=color, label=f'simulation, D_r = {rotation}')
    ax.loglog(times, exact, color=color, label=f'exact, D_r = {rotation}')
ax.set_xlabel('time t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Ballistic below 1 / D_r, diffusive above')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and 4000 particles spread with the active diffusion
# coefficient `4 D_t + 2 v^2 / D_r` within 5 percent. The shared particle realizations behind it hold too: active
# diffusion spreads the position and the heading at their rates, and self-propulsion along a turning heading traces a
# circle.


def _long_time_slope(times, displacements, start):
    """Return the slope of the mean squared displacement against time after a start index."""
    squared = ((displacements - displacements[0]) ** 2).sum(axis=-1).mean(axis=-1)
    return np.polyfit(times[start:], squared[start:], 1)[0]


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


check_system(ActiveBrownianParticlesSystem(random_state=0).set_params(solver=SDESolver(dt=0.01)))
speed, D_r, D_t = 3.0, 1.0, 0.1
run = ActiveBrownianParticlesSystem(n_particles=4000, speed=speed, D_r=D_r, D_t=D_t, random_state=0)
run = run.prepare().simulate(horizon=np.arange(51.0))
slope = _long_time_slope(run.times, run.get_values('swimmers.x'), 10)
assert math.isclose(slope, 4 * D_t + 2 * speed**2 / D_r, rel_tol=0.05)

swimmers = ActiveParticleElement('swimmers', x=np.zeros((4000, 2)), n_members=4000, space=ContinuousSpace(n_dim=2))
diffusion = ActiveDiffusionInteraction('diffusion', target='swimmers', D_t=0.5, D_r=0.25, omega=1.0)
diffusing = System(components=[swimmers, diffusion], solver=SDESolver(dt=0.1), random_state=0).prepare()
run = diffusing.simulate(horizon=_horizon(2, 2))
positions, angles = run.get_values('swimmers.x')[-1], run.get_values('swimmers.theta')[-1]
assert math.isclose((positions**2).sum(axis=1).mean(), 4 * 0.5 * 2.0, rel_tol=0.05)
assert abs(angles.mean() - 2.0) <= 0.05
assert math.isclose(angles.var(), 2 * 0.25 * 2.0, rel_tol=0.05)


class TurningInteraction(Interaction):
    """Turning of a heading at the angular velocity `omega`."""

    def __init__(self, label: str, *, target: Role, omega: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the turning of the heading of the target."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.theta').diff(context.get_value('time')),
                rate=context.get_value('omega'),
            ),
        ]


swimmer = ActiveParticleElement('swimmer', x=[0.0, 0.0], theta=0.0)
propulsion = SelfPropulsionInteraction('propulsion', target='swimmer', speed=2.0)
turning = TurningInteraction('turning', target='swimmer', omega=1.0)
circling = System(components=[swimmer, propulsion, turning], space=ContinuousSpace(n_dim=2)).prepare()
run = circling.simulate(horizon=np.append(np.arange(0.0, math.pi, 0.1), math.pi))
np.testing.assert_allclose(run.get_values('swimmer.x')[-1], [0.0, 4.0], atol=1e-5)
