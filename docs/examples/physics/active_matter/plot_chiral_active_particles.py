"""
# Chiral active particles

Asymmetric swimmers, such as bacteria near a surface or L-shaped colloids, turn at a constant angular velocity
`omega` while they swim, so they trace circles of radius `v / omega`. Rotational noise slowly shifts the circles,
and over long times the particles diffuse, much more slowly than straight swimmers of the same speed. The view shows
200 swimmers circling in a periodic square.
"""

# %%
# The example builds `ChiralActiveParticlesSystem` with speed `v = 3`, angular velocity `omega = 2`, translational
# diffusion `D_t = 0.1`, and rotational diffusion `D_r = 0.1` in a square of side 50. The Euler-Maruyama stepper takes
# steps of 0.01 and the observer saves every frame of 0.1. The blueprint shows the square with the swimmers drawn
# larger than the system's visual does, so they read in the gallery thumbnail.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.active_matter_particles import SDE_SOLVER, ActiveBrownianParticlesSystem
from shared.physics.particles import (
    ActiveDiffusionInteraction,
    ActiveParticleElement,
    SelfPropulsionInteraction,
)
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable


class ChiralActiveParticlesSystem(BaseSystem):
    """Chiral active particles.

    The particles swim along circles of radius `v / omega` that drift by diffusion.

    Their effective diffusion coefficient at long times is `D_t + v^2 D_r / (2 (D_r^2 + omega^2))`. The system has the
    positions `swimmers.x` and orientations `swimmers.theta`.

    Args:
        n_particles:
            The number of particles.

        speed:
            The self-propulsion speed.

        omega:
            The angular velocity.

        D_t:
            The translational diffusion coefficient.

        D_r:
            The rotational diffusion coefficient.

        size:
            The side of the square in which the particles start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and orientations.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bechinger et al. 2016
        - van Teeffelen and Löwen 2008
    """

    _topics = ('active matter', 'sde', 'self-propulsion', 'chirality')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        speed: float = 3.0,
        omega: float = 2.0,
        D_t: float = 0.1,
        D_r: float = 0.1,
        size: float = 50.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_particles = n_particles
        self.speed = speed
        self.omega = omega
        self.D_t = D_t
        self.D_r = D_r
        self.size = size

    def _build_system(self) -> System:
        """Return the system of chiral active particles."""
        positions, angles = ActiveBrownianParticlesSystem._get_swimmers(self.n_particles, self.size, self.random_state)
        swimmers = ActiveParticleElement(
            'swimmers',
            x=positions,
            theta=angles,
            n_members=self.n_particles,
            space=ContinuousSpace(n_dim=2),
        )
        diffusion = ActiveDiffusionInteraction(
            'diffusion',
            target='swimmers',
            D_t=self.D_t,
            D_r=self.D_r,
            omega=self.omega,
        )
        return System(
            self.label,
            components=[
                swimmers,
                diffusion,
                SelfPropulsionInteraction('propulsion', target='swimmers', speed=self.speed),
            ],
        )


SYSTEM = 'chiral_active_particles'

system = ChiralActiveParticlesSystem(random_state=0)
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
# Circling suppresses diffusion
# -----------------------------
# Van Teeffelen and Löwen derived the mean squared displacement of a chiral swimmer,
# `4 D_t t + 2 v^2 / w^2 [D_r w t + (omega^2 - D_r^2) + exp(-D_r t) h(t)]` with `w = D_r^2 + omega^2` and
# `h(t) = (D_r^2 - omega^2) cos(omega t) - 2 omega D_r sin(omega t)`. It oscillates at the circling frequency before it
# turns diffusive with the coefficient `D_t + v^2 D_r / (2 w)`, far below that of straight swimmers. Particles in a box
# far larger than their circles should follow it for `omega = 0` and `omega = 2`.

fig, ax = plt.subplots(figsize=(7, 4))
rotation = 0.1
for omega, color in ((0.0, 'tab:blue'), (2.0, 'tab:orange')):
    system_o = ChiralActiveParticlesSystem(n_particles=500, omega=omega, size=1e5, random_state=1)
    run = system_o.set_params(solver=solver).prepare().simulate(horizon=np.arange(401) * 0.1)
    positions = run.get_values('swimmers.x')
    times = run.times[1:]
    squared = np.mean(np.sum((positions[1:] - positions[0]) ** 2, axis=-1), axis=1)
    w = rotation**2 + omega**2
    decay = np.exp(-rotation * times)
    bracket = rotation * w * times + omega**2 - rotation**2
    bracket += decay * ((rotation**2 - omega**2) * np.cos(omega * times) - 2 * omega * rotation * np.sin(omega * times))
    ax.loglog(times, squared, 'o', markersize=3, color=color, label=f'simulation, omega = {omega:.0f}')
    ax.loglog(times, 0.4 * times + 2 * 9 / w**2 * bracket, color=color, label=f'exact, omega = {omega:.0f}')
ax.set_xlabel('time t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Chiral swimmers spread far less than straight ones')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and turning particles diffuse with the coefficient
# `D_t + v^2 D_r / (2 (D_r^2 + omega^2))` within 10 percent.


def _long_time_slope(times, displacements, start):
    """Return the slope of the mean squared displacement against time after a start index."""
    squared = ((displacements - displacements[0]) ** 2).sum(axis=-1).mean(axis=-1)
    return np.polyfit(times[start:], squared[start:], 1)[0]


check_system(ChiralActiveParticlesSystem(random_state=0).set_params(solver=SDESolver(dt=0.01)))
run = ChiralActiveParticlesSystem(n_particles=1000, speed=3.0, omega=2.0, D_t=0.1, D_r=0.1, random_state=0)
run = run.prepare().simulate(horizon=np.arange(41.0))
slope = _long_time_slope(run.times, run.get_values('swimmers.x'), 10)
assert math.isclose(slope / 4, 0.1 + 9 * 0.1 / (2 * (0.01 + 4)), rel_tol=0.1)
