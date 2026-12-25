"""
# Active Ornstein-Uhlenbeck particles

The propulsion of each particle is an Ornstein-Uhlenbeck process, a random velocity that keeps its direction and size
for the persistence time `tau` before it changes. The particles therefore move in smooth, persistent excursions over
short times and diffuse with the coefficient `D` over long times, a minimal model of active colloids and cells. The
view shows 200 particles spread over a periodic square.
"""

# %%
# The example builds `ActiveOrnsteinUhlenbeckParticlesSystem` with persistence time `tau = 1`, active diffusion `D = 1`,
# and no thermal diffusion, in a square of side 50. The Euler-Maruyama stepper takes steps of 0.01 and the observer
# saves every frame of 0.1. The blueprint shows the square with the particles drawn larger than the system's visual
# does, so they read in the gallery thumbnail.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.active_matter_particles import SDE_SOLVER
from shared.physics.particles import (
    POINTS,
)
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw
from skcomplex.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state


class OrnsteinUhlenbeckParticleElement(Element):
    """Active particles with the positions `x` and the propulsion velocities `u`.

    Args:
        label:
            The label of the particles.

        x:
            The initial positions, one row per particle or shared.

        u:
            The initial propulsion velocities, one row per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.
    """

    _visual = POINTS

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        u: object = (0.0, 0.0),
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.u = u


class OrnsteinUhlenbeckPropulsionInteraction(Interaction):
    """Propulsion of active particles by an Ornstein-Uhlenbeck process.

    The laws are `dx = u dt + sqrt(2 D_t) dW` and `tau du = -u dt + sqrt(2 D) dW`, so the propulsion keeps its
    direction for the persistence time `tau` and the particle diffuses with `D + D_t` at long times. It is a bacterium
    or a colloid whose swimming direction forgets itself smoothly.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, with the positions `x` and the propulsions `u`.

        tau:
            The persistence time.

        D:
            The active diffusion coefficient.

        D_t:
            The translational diffusion coefficient.
    """

    _law_classes = (NoiseLaw, RateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        D_t: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.tau = tau
        self.D = D
        self.D_t = D_t

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propulsion of the position, the relaxation and noise of the propulsion, and the position noise.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x, u = s.target.x, s.target.u
        self.laws_ = [
            DynamicLaw(target=x, rate=u),
            DynamicLaw(target=x, noise=sqrt(2 * s.D_t)),
            DynamicLaw(target=u, rate=-u / s.tau),
            DynamicLaw(target=u, noise=sqrt(2 * s.D) / s.tau),
        ]


class ActiveOrnsteinUhlenbeckParticlesSystem(BaseSystem):
    """Active Ornstein-Uhlenbeck particles in the plane.

    The particles are driven by exponentially correlated propulsion.

    The propulsion starts in its stationary distribution, normal with variance `D / tau` per component. The system has
    the positions `swimmers.x` and propulsions `swimmers.u`.

    Args:
        n_particles:
            The number of particles.

        tau:
            The persistence time.

        D:
            The active diffusion coefficient.

        D_t:
            The translational diffusion coefficient.

        size:
            The side of the square in which the particles start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and propulsions.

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
        - Fodor et al. 2016
    """

    _topics = ('active matter', 'sde', 'self-propulsion', 'colored noise')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        tau: float = 1.0,
        D: float = 1.0,
        D_t: float = 0.0,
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
        self.tau = tau
        self.D = D
        self.D_t = D_t
        self.size = size

    def _build_system(self) -> System:
        """Return the system of active Ornstein-Uhlenbeck particles in the plane."""
        rng = check_random_state(self.random_state)
        positions = rng.uniform(0.0, self.size, (self.n_particles, 2))
        propulsion = rng.normal(0.0, math.sqrt(self.D / self.tau), (self.n_particles, 2))
        swimmers = OrnsteinUhlenbeckParticleElement(
            'swimmers',
            x=positions,
            u=propulsion,
            n_members=self.n_particles,
            space=ContinuousSpace(n_dim=2),
        )
        return System(
            self.label,
            elements=[swimmers],
            interactions=[
                OrnsteinUhlenbeckPropulsionInteraction(
                    'propulsion',
                    target='swimmers',
                    tau=self.tau,
                    D=self.D,
                    D_t=self.D_t,
                ),
            ],
        )


SYSTEM = 'active_ornstein_uhlenbeck_particles'

system = ActiveOrnsteinUhlenbeckParticlesSystem(random_state=0)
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
# Persistent motion and long-time diffusion
# -----------------------------------------
# The velocity correlation `<v(0) v(t)> = (D / tau) exp(-|t| / tau)` per axis gives the mean squared displacement
# in the plane `4 D (t - tau (1 - exp(-t / tau)))`: ballistic, `2 D t^2 / tau`, below `tau`, and diffusive, `4 D t`,
# above it. Particles in a box far larger than their excursions should follow this law for two persistence times.

fig, ax = plt.subplots(figsize=(7, 4))
for tau, color in ((1.0, 'tab:blue'), (10.0, 'tab:orange')):
    system_t = ActiveOrnsteinUhlenbeckParticlesSystem(n_particles=500, tau=tau, size=1e5, random_state=1)
    run = system_t.set_params(solver=solver).prepare().simulate(horizon=np.arange(401) * 0.1)
    positions = run.get_values('swimmers.x')
    times = run.times[1:]
    squared = np.mean(np.sum((positions[1:] - positions[0]) ** 2, axis=-1), axis=1)
    exact = 4 * (times - tau * (1 - np.exp(-times / tau)))
    ax.loglog(times, squared, 'o', markersize=3, color=color, label=f'simulation, tau = {tau:.0f}')
    ax.loglog(times, exact, color=color, label=f'exact, tau = {tau:.0f}')
ax.set_xlabel('time t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Ballistic below tau, diffusive above')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Ornstein-Uhlenbeck propulsion gives the diffusion
# coefficient `D` at long times within 10 percent.


def _long_time_slope(times, displacements, start):
    """Return the slope of the mean squared displacement against time after a start index."""
    squared = ((displacements - displacements[0]) ** 2).sum(axis=-1).mean(axis=-1)
    return np.polyfit(times[start:], squared[start:], 1)[0]


check_system(ActiveOrnsteinUhlenbeckParticlesSystem(random_state=0).set_params(solver=SDESolver(dt=0.01)))
run = ActiveOrnsteinUhlenbeckParticlesSystem(n_particles=1000, tau=1.0, D=1.0, random_state=0)
run = run.prepare().simulate(horizon=np.arange(41.0))
assert math.isclose(_long_time_slope(run.times, run.get_values('swimmers.x'), 10) / 4, 1.0, rel_tol=0.1)
