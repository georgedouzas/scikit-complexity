"""
# Brownian particles with energy depots

Schweitzer and Ebeling's active particles take up energy from their surroundings into an internal depot and convert
it into motion, against friction. When the intake is strong enough the resting state is unstable: particles that start
almost at rest speed up until intake and friction balance, then keep a constant speed in a slowly wandering
direction. The view shows 50 particles started at the origin, flying apart along nearly straight paths.
"""

# %%
# The example builds `DepotBrownianParticlesSystem` with friction `gamma = 20`, intake `q = 10`, internal loss `c = 1`,
# conversion `d = 10`, and velocity noise `D = 0.01`. The Euler-Maruyama stepper takes steps of 0.01 and the observer
# saves every frame of 0.1 with the default blueprint, whose primary view shows the particles.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import (
    POINTS,
)
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

DEPOT_BROWNIAN_PARTICLES_SOLVER = SDESolver(dt=0.001)


class DepotParticleElement(Element):
    """Particles with the positions `x`, the velocities `v`, and the energy depots `e`.

    Args:
        label:
            The label of the particles.

        x:
            The initial positions, one row per particle or shared.

        v:
            The initial velocities, one row per particle or shared.

        e:
            The initial energy of the depots.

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
        v: object = (0.0, 0.0),
        e: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.v = v
        self.e = e


class DepotPumpingInteraction(Interaction):
    """Brownian motion pumped by an internal energy depot.

    The particle follows the system of Schweitzer, Ebeling, and Tilch.

    The depot takes energy at the rate `q`, loses it at the rate `c e`, and converts it into motion at the rate
    `d e |v|^2`, so `de/dt = q - c e - d e |v|^2` and `dv = (-gamma v + d e v) dt + sqrt(2 D) dW`. Above
    `q d = c gamma` the particle moves at the speed `sqrt(q / gamma - c / d)`. It is a swimming cell that burns food, or
    a walker that spends stored energy.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, with the positions `x`, the velocities `v`, and the depots `e`.

        gamma:
            The friction coefficient.

        q:
            The rate of energy intake.

        c:
            The rate of internal energy loss.

        d:
            The rate of conversion of depot energy into motion.

        D:
            The intensity of the velocity noise.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 20.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.q = q
        self.c = c
        self.d = d
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the motion, the pumped friction and the noise of the velocity, and the depot balance of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        x, v, e = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.v'), s.get_value(f'{self.target}.e')
        self.laws_ = [
            DynamicLaw(target=x, rate=v),
            DynamicLaw(target=v, rate=(-s.get_value('gamma') + s.get_value('d') * e) * v),
            DynamicLaw(target=v, noise=sqrt(2 * s.get_value('D'))),
            DynamicLaw(
                target=e.diff(s.get_value('time')),
                rate=s.get_value('q') - s.get_value('c') * e - s.get_value('d') * e * v.dot_product(v),
            ),
        ]


class DepotBrownianParticlesSystem(BaseSystem):
    """Brownian particles with energy depots.

    The particles start at rest and take up the speed `sqrt(q/gamma - c/d)`.

    The system has the positions `walkers.x`, velocities `walkers.v`, and depots `walkers.e`.

    Args:
        n_particles:
            The number of particles.

        gamma:
            The friction coefficient.

        q:
            The rate of energy intake.

        c:
            The rate of internal energy loss.

        d:
            The rate of conversion of depot energy into motion.

        D:
            The intensity of the velocity noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the small initial velocities.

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
        - Schweitzer, Ebeling, and Tilch 1998
        - Helbing 2001
    """

    _topics = ('active matter', 'sde', 'energy depot', 'self-propulsion')

    def __init__(
        self,
        *,
        n_particles: int = 50,
        gamma: float = 20.0,
        q: float = 10.0,
        c: float = 1.0,
        d: float = 10.0,
        D: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DEPOT_BROWNIAN_PARTICLES_SOLVER,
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
        self.gamma = gamma
        self.q = q
        self.c = c
        self.d = d
        self.D = D

    def _build_system(self) -> System:
        """Return the system of Brownian particles with energy depots."""
        velocities = check_random_state(self.random_state).normal(0.0, 0.01, (self.n_particles, 2))
        walkers = DepotParticleElement(
            'walkers',
            x=np.zeros((self.n_particles, 2)),
            v=velocities,
            n_members=self.n_particles,
            space=ContinuousSpace(n_dim=2),
        )
        pumping = DepotPumpingInteraction(
            'pumping',
            target='walkers',
            gamma=self.gamma,
            q=self.q,
            c=self.c,
            d=self.d,
            D=self.D,
        )
        return System(
            self.label,
            components=[walkers, pumping],
        )


SYSTEM = 'depot_brownian_particles'

system = DepotBrownianParticlesSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# Bifurcation to active motion
# ----------------------------
# The stationary speed of the deterministic dynamics is `v0 = sqrt(q / gamma - c / d)` when the intake exceeds
# `q_c = gamma c / d = 2`, and zero below it, a pitchfork bifurcation from rest to motion. The mean speed of the
# particles at the end of runs over a range of intakes should follow this curve, rounded slightly by the noise near
# `q_c`.

intakes = np.linspace(0.5, 12, 12)
speeds = []
for intake in intakes:
    system_q = DepotBrownianParticlesSystem(q=intake, random_state=1, solver=solver)
    run = system_q.prepare().simulate(horizon=np.arange(81) * 0.5)
    speeds.append(np.linalg.norm(run.get_values('walkers.v')[-20:], axis=-1).mean())
grid = np.linspace(0.5, 12, 300)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(intakes, speeds, 'o', label='simulation, 50 particles')
ax.plot(grid, np.sqrt(np.clip(grid / 20 - 0.1, 0, None)), color='black', label='v0 = sqrt(q / gamma - c / d)')
ax.axvline(2.0, color='gray', linestyle='--', label='q_c = gamma c / d')
ax.set_xlabel('energy intake q')
ax.set_ylabel('mean speed')
ax.set_title('Particles start moving above the critical intake')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the particles start at rest and reach the pumped speed
# `sqrt(q / gamma - c / d)` within 5 percent.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


check_system(DepotBrownianParticlesSystem(random_state=0).set_params(solver=solver))
run = DepotBrownianParticlesSystem(random_state=0).prepare().simulate(_horizon(10, 0.5))
speeds = np.linalg.norm(run.get_values('walkers.v')[-1], axis=-1)
assert math.isclose(speeds.mean(), np.sqrt(10 / 20 - 1 / 10), rel_tol=0.05)
