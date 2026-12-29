"""
# Inertial active Brownian particles

Self-propelled particles with mass and moment of inertia, such as small robots, flying insects, or vibrated grains,
cannot follow their orientation at once. Their velocity relaxes towards the swimming direction and lags behind it as
the orientation turns, so the particles move slower along their heading than massless ones.
"""

# %%
# Two hundred particles swim at `v0 = 3` with the mass `m = 0.5` and the moment of inertia `J = 0.1`. The default
# blueprint shows their positions and velocities.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, cos, oo, sin, sqrt, vector
from sage.sets.real_set import RealSet
from scipy.integrate import quad

from shared.checks import check_system
from shared.physics.active_matter_particles import ActiveBrownianParticlesSystem
from shared.physics.particles import (
    POINTS,
)
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

INERTIAL_ACTIVE_BROWNIAN_PARTICLES_SOLVER = SDESolver(dt=0.005)


class InertialActiveParticleElement(Element):
    """Active particles with the positions `x` and the orientations `theta`, both of order 2.

    Args:
        label:
            The label of the particles.

        x:
            The initial positions, one row per particle or shared.

        theta:
            The initial orientations, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.

        constants:
            Further values by name, such as the initial velocities `x'` and angular velocities `theta'`, or `None`.
    """

    _visual = POINTS

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        theta: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.x = x
        self.theta = theta


class InertialPropulsionInteraction(Interaction):
    """Self-propulsion of active particles with mass and moment of inertia.

    Their velocities and spins relax with friction.

    With unit friction, the position follows `m x'' = -x' + v0 n + sqrt(2 D_t) xi` along the orientation
    `n = (cos theta, sin theta)`, and the orientation follows `J theta'' = -theta' + sqrt(2 D_r) xi_r`. The velocity
    relaxes over the time `m` and the angular velocity over the time `J`, and both vanish to give the overdamped
    active Brownian particle. It is a vibrated grain, a flying insect, or a macroscopic robot.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, with the positions `x` and the orientations `theta`.

        speed:
            The self-propulsion speed `v0`.

        mass:
            The mass `m`, in units of the friction.

        moment:
            The moment of inertia `J`, in units of the rotational friction.

        D_t:
            The translational diffusion coefficient.

        D_r:
            The rotational diffusion coefficient.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        mass: Annotated[float, RealSet.open(0, oo)] = 0.5,
        moment: Annotated[float, RealSet.open(0, oo)] = 0.1,
        D_t: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        D_r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.speed = speed
        self.mass = mass
        self.moment = moment
        self.D_t = D_t
        self.D_r = D_r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accelerations of the position and the orientation of the target, and their noises.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, theta = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.theta')
        heading = vector(SR, [cos(theta), sin(theta)])
        self.laws_ = [
            DynamicLaw(target=x.diff(t, 2), rate=(s.get_value('speed') * heading - x.diff(t)) / s.get_value('mass')),
            DynamicLaw(target=x.diff(t, 2), noise=sqrt(2 * s.get_value('D_t')) / s.get_value('mass')),
            DynamicLaw(target=theta.diff(t, 2), rate=-theta.diff(t) / s.get_value('moment')),
            DynamicLaw(target=theta.diff(t, 2), noise=sqrt(2 * s.get_value('D_r')) / s.get_value('moment')),
        ]


class InertialActiveBrownianParticlesSystem(BaseSystem):
    """Active Brownian particles with inertia.

    The particles lag behind their orientation as they speed up and turn.

    With unit friction, every particle follows `m x'' = -x' + v0 n + sqrt(2 D_t) xi` and `J theta'' = -theta' + sqrt(2
    D_r) xi_r`, the inertial active Brownian particles of macroscopic swimmers, flyers, and vibrated grains. The
    velocity relaxes over the time `m`, so it trails the orientation, and the mean projection of the velocity on the
    orientation falls below `v0`. With rotational inertia alone, the orientation correlation is `exp(-D_r (t - J (1 -
    exp(-t / J))))`, which gives the steady projection `v0 / m ∫ exp(-t / m) exp(-D_r (t - J (1 - exp(-t / J)))) dt`,
    and `v0 / (1 + m D_r)` without rotational inertia. The particles start at rest at uniform positions and
    orientations. The system has the positions `swimmers.x`, the velocities `swimmers.x'`, the orientations
    `swimmers.theta`, and the angular velocities `swimmers.theta'`.

    Args:
        n_particles:
            The number of particles.

        speed:
            The self-propulsion speed `v0`.

        mass:
            The mass `m`, in units of the friction.

        moment:
            The moment of inertia `J`, in units of the rotational friction.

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
        - Löwen 2020
        - Scholz et al. 2018
        - Bechinger et al. 2016
    """

    _topics = ('active matter', 'sde', 'self-propulsion', 'inertia', 'second order')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        speed: float = 3.0,
        mass: float = 0.5,
        moment: float = 0.1,
        D_t: float = 0.1,
        D_r: float = 1.0,
        size: float = 50.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = INERTIAL_ACTIVE_BROWNIAN_PARTICLES_SOLVER,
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
        self.mass = mass
        self.moment = moment
        self.D_t = D_t
        self.D_r = D_r
        self.size = size

    def _build_system(self) -> System:
        """Return the system of active Brownian particles with inertia."""
        positions, angles = ActiveBrownianParticlesSystem._get_swimmers(self.n_particles, self.size, self.random_state)
        swimmers = InertialActiveParticleElement(
            'swimmers',
            x=positions,
            theta=angles,
            n_members=self.n_particles,
            space=ContinuousSpace(n_dim=2),
        )
        propulsion = InertialPropulsionInteraction(
            'propulsion',
            target='swimmers',
            speed=self.speed,
            mass=self.mass,
            moment=self.moment,
            D_t=self.D_t,
            D_r=self.D_r,
        )
        return System(
            self.label,
            components=[swimmers, propulsion],
        )


SYSTEM = 'inertial_active_brownian_particles'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = (
    InertialActiveBrownianParticlesSystem(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(41) * 0.5)
)

# %%
# Velocity along the orientation
# ------------------------------
# The steady projection of the velocity on the orientation should fall with the mass as
# `v0 / m ∫ exp(-t / m) exp(-D_r (t - J (1 - exp(-t / J)))) dt`, dashed, below the swimming speed of a massless
# particle.

masses = [0.05, 0.2, 0.5, 1.0, 2.0]
measured, expected = [], []
for mass in masses:
    trajectory = (
        InertialActiveBrownianParticlesSystem(mass=mass, random_state=0).prepare().simulate(horizon=np.arange(41) * 0.5)
    )
    velocity = np.asarray(trajectory.get_values("swimmers.x'"))
    heading = np.asarray(trajectory.get_values('swimmers.theta'))
    measured.append((velocity[..., 0] * np.cos(heading) + velocity[..., 1] * np.sin(heading))[10:].mean())
    expected.append(
        3.0 * quad(lambda t, m=mass: np.exp(-t / m) / m * np.exp(-(t - 0.1 * (1 - np.exp(-t / 0.1)))), 0, 60)[0],
    )
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(masses, measured, 'o', label='simulation')
ax.plot(masses, expected, '--', color='black', label='theory')
ax.axhline(3.0, color='grey', linestyle=':', label='v0')
ax.set_xscale('log')
ax.set_xlabel('mass m')
ax.set_ylabel('velocity along the orientation')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the steady projection of the velocity on the orientation
# matches its integral form (Löwen 2020) within 3 percent, below the speed of the propulsion.

check_system(InertialActiveBrownianParticlesSystem(random_state=0))
run = InertialActiveBrownianParticlesSystem(random_state=0).prepare().simulate(horizon=np.arange(41) * 0.5)
velocity = np.asarray(run.get_values("swimmers.x'"))
heading = np.asarray(run.get_values('swimmers.theta'))
projection = (velocity[..., 0] * np.cos(heading) + velocity[..., 1] * np.sin(heading))[10:].mean()
mass, moment = 0.5, 0.1
expected = (
    3.0 * quad(lambda t: np.exp(-t / mass) / mass * np.exp(-(t - moment * (1 - np.exp(-t / moment)))), 0.0, 50.0)[0]
)
assert math.isclose(projection, expected, rel_tol=0.03)
assert projection < 3.0
