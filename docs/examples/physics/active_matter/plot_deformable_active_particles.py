"""
# Deformable active particles of Ohta and Ohkuma

Self-propelled particles that deform as they move: their motion stretches them, and the stretched shape turns their
velocity. A shape that relaxes fast lets them move straight, while a slowly relaxing shape bends their paths into
circles, a bifurcation of their motion.
"""

# %%
# Twenty particles with the slow shape relaxation `kappa = 0.5` circle at constant speed. The default blueprint shows
# their positions, drawn larger than the system's visual does so they read in the gallery thumbnail, velocities, and
# deformations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, identity_matrix, matrix, oo, sqrt, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import POINTS
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw
from skcomplex.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

DEFORMABLE_ACTIVE_PARTICLES_SOLVER = SDESolver(dt=0.01)


class DeformableParticleElement(Element):
    """Particles with the positions `x`, the velocities `v`, and the deformations `S`.

    The deformation is a traceless symmetric tensor `[[S_xx, S_xy], [S_xy, -S_xx]]`, given by its two independent
    components `(S_xx, S_xy)`.

    Args:
        label:
            The label of the particles.

        x:
            The initial positions, one row per particle or shared.

        v:
            The initial velocities, one row per particle or shared.

        S:
            The initial deformations, given by their two independent components, one row per particle or shared.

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
        S: object = (0.0, 0.0),
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.v = v
        self.S = S


class ShapeVelocityCouplingInteraction(Interaction):
    """Coupling of the velocity and the deformation of self-propelled particles, the model of Ohta and Ohkuma.

    The particle moves with its velocity `v`, which follows `v' = gamma v - |v|² v - a S v`, and its deformation, the
    traceless symmetric tensor `S`, follows `S' = -kappa S + b (v v - |v|² I / 2)`. The motion stretches the particle
    along the velocity for `b > 0`, and the deformation turns the velocity back. Noise of amplitude `noise` may kick
    the velocity. It is a crawling cell, a droplet, or a camphor boat that changes shape as it moves.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, with the positions `x`, the velocities `v`, and the deformations `S`.

        gamma:
            The distance from the onset of self-propulsion.

        a:
            The coupling of the velocity to the deformation.

        b:
            The coupling of the deformation to the velocity.

        kappa:
            The relaxation rate of the deformation.

        noise:
            The amplitude of the noise of the velocity.
    """

    _law_classes = (NoiseLaw, RateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: float = 1.0,
        a: float = 1.0,
        b: float = 1.0,
        kappa: Annotated[float, RealSet.open(0, oo)] = 0.5,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.a = a
        self.b = b
        self.kappa = kappa
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the motion, the velocity and its noise, and the deformation of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x, v, S = s.target.x, s.target.v, s.target.S
        tensor = matrix(SR, [[S[0], S[1]], [S[1], -S[0]]])
        speed = v.dot_product(v)
        stretch = v.outer_product(v) - speed / 2 * identity_matrix(SR, 2)
        deformation = -s.kappa * tensor + s.b * stretch
        self.laws_ = [
            DynamicLaw(target=x, rate=v),
            DynamicLaw(target=v, rate=s.gamma * v - speed * v - s.a * (tensor * v)),
            DynamicLaw(target=v, noise=sqrt(2) * s.noise),
            DynamicLaw(target=S, rate=vector(SR, [deformation[0, 0], deformation[0, 1]])),
        ]


class DeformableActiveParticlesSystem(BaseSystem):
    """Deformable self-propelled particles of Ohta and Ohkuma.

    The particles move straight or along circles.

    Every particle follows `x' = v`, `v' = gamma v - |v|² v - a S v`, and `S' = -kappa S + b (v v - |v|² I / 2)`, with
    the traceless symmetric deformation tensor `S`. A fast relaxing shape, large `kappa`, gives straight motion at the
    speed `sqrt(gamma / (1 + a b / (2 kappa)))`. For `a b (gamma - kappa / 2) > kappa²` a circular motion exists, at the
    speed `sqrt(gamma - kappa / 2)` with the angular velocity `sqrt(a b (gamma - kappa / 2) - kappa²) / 2`, its
    elongation turning with its velocity. For the defaults it exists below `kappa ≈ 0.78`, and particles started from
    small velocities reach it for `kappa <= 0.5`, while closer to the threshold straight motion stays stable too. The
    particles do not interact, and they start at random positions, small random velocities, and no deformation. The
    system has the positions `cells.x`, the velocities `cells.v`, and the deformations `cells.S`.

    Args:
        n_particles:
            The number of particles.

        gamma:
            The distance from the onset of self-propulsion.

        a:
            The coupling of the velocity to the deformation.

        b:
            The coupling of the deformation to the velocity.

        kappa:
            The relaxation rate of the deformation.

        noise:
            The amplitude of the noise of the velocity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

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
        - Ohta and Ohkuma 2009
        - Ohta 2017
        - Tarama 2017
    """

    _topics = ('active matter', 'deformable particles', 'tensor', 'circular motion', 'bifurcation')

    def __init__(
        self,
        *,
        n_particles: int = 20,
        gamma: float = 1.0,
        a: float = 1.0,
        b: float = 1.0,
        kappa: float = 0.5,
        noise: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DEFORMABLE_ACTIVE_PARTICLES_SOLVER,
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
        self.a = a
        self.b = b
        self.kappa = kappa
        self.noise = noise

    def _build_system(self) -> System:
        """Return the system of deformable self-propelled particles of Ohta and Ohkuma."""
        rng = check_random_state(self.random_state)
        cells = DeformableParticleElement(
            'cells',
            x=rng.uniform(0.0, 20.0, (self.n_particles, 2)),
            v=rng.normal(0.0, 0.1, (self.n_particles, 2)),
            S=np.zeros((self.n_particles, 2)),
            n_members=self.n_particles,
            space=ContinuousSpace(n_dim=2),
        )
        coupling = ShapeVelocityCouplingInteraction(
            'coupling',
            target='cells',
            gamma=self.gamma,
            a=self.a,
            b=self.b,
            kappa=self.kappa,
            noise=self.noise,
        )
        return System(
            self.label,
            elements=[cells],
            interactions=[coupling],
        )


SYSTEM = 'deformable_active_particles'

visuals = {'cells': ('points', {'position': 'x', 'radius': 0.8})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals, interval=4)
simulation = (
    DeformableActiveParticlesSystem(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(401) * 0.25)
)

# %%
# Straight and circular motion
# ----------------------------
# The circular solution, dashed, exists below `kappa ≈ 0.78` with the angular velocity
# `sqrt(a b (gamma - kappa / 2) - kappa²) / 2`. Particles started slowly should reach it for small `kappa`, while close
# to the threshold straight motion stays stable too and they keep moving straight.

kappas = np.linspace(0.1, 1.5, 15)
turning = []
for kappa in kappas:
    system = DeformableActiveParticlesSystem(n_particles=2, kappa=kappa, random_state=0)
    trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.25)
    velocity = np.asarray(trajectory.get_values('cells.v'))
    angle = np.unwrap(np.arctan2(velocity[..., 1], velocity[..., 0]), axis=0)
    turning.append(np.abs(angle[-1] - angle[-41]).mean() / 10.0)
theory = np.sqrt(np.clip(1.0 - kappas / 2 - kappas**2, 0, None)) / 2
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(kappas, turning, 'o', label='simulation')
ax.plot(kappas, theory, '--', color='black', label='circular solution')
ax.set_xlabel('relaxation rate kappa')
ax.set_ylabel('angular velocity')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. For fast relaxation every particle moves straight at
# `sqrt(gamma / (1 + a b / (2 kappa)))`, and for slow relaxation it follows the circular solution.


def _velocities(kappa):
    """Return the speeds and the unwrapped directions of the velocities over a run at a relaxation rate."""
    run = DeformableActiveParticlesSystem(kappa=kappa, random_state=0).prepare().simulate(horizon=np.arange(401) * 0.25)
    velocity = np.asarray(run.get_values('cells.v'))
    return np.hypot(velocity[..., 0], velocity[..., 1]), np.unwrap(
        np.arctan2(velocity[..., 1], velocity[..., 0]),
        axis=0,
    )


check_system(DeformableActiveParticlesSystem(random_state=0))
speeds, directions = _velocities(2.0)
np.testing.assert_allclose(speeds[-1], math.sqrt(1 / 1.25), rtol=1e-6)
assert np.abs(directions[-1] - directions[-41]).max() < 1e-6
speeds, directions = _velocities(0.5)
np.testing.assert_allclose(speeds[-1], math.sqrt(0.75), rtol=2e-3)
np.testing.assert_allclose(np.abs(directions[-1] - directions[-41]) / 10.0, math.sqrt(0.75 - 0.25) / 2, rtol=1e-2)
