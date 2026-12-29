"""
# Brownian motion of Janus, ellipsoidal, and chiral particles in three dimensions

Colloids that are not plain spheres reveal their rotation: a Janus particle shows its orientation, an ellipsoid
diffuses faster along its long axis than across it, and a spiral couples its translation along the axis to its spin.
"""

# %%
# Two hundred Janus particles start at the origin with random axes. The default blueprint shows the positions, the
# axes, and the spins.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParamError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

AXES = ('x', 'y', 'z')
DIRECTIONS = ('ux', 'uy', 'uz')
ANISOTROPIC_BROWNIAN_PARTICLES_SOLVER = SDESolver(dt=0.001)


class AnisotropicParticleElement(Element):
    """Axisymmetric particles in three dimensions, with a position, a unit axis, and a spin about the axis.

    Args:
        label:
            The label of the particles.

        x:
            The initial first coordinate, one per particle or shared.

        y:
            The initial second coordinate, one per particle or shared.

        z:
            The initial third coordinate, one per particle or shared.

        ux:
            The initial first component of the axis, one per particle or shared.

        uy:
            The initial second component of the axis, one per particle or shared.

        uz:
            The initial third component of the axis, one per particle or shared.

        psi:
            The initial spin angle about the axis, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        y: object = 0.0,
        z: object = 0.0,
        ux: object = 0.0,
        uy: object = 0.0,
        uz: object = 1.0,
        psi: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x
        self.y = y
        self.z = z
        self.ux = ux
        self.uy = uy
        self.uz = uz
        self.psi = psi


class AnisotropicDiffusionInteraction(Interaction):
    """Diffusion of axisymmetric particles whose diffusion tensor turns with their axis.

    The position `r = (x, y, z)` diffuses with `D_par` along the unit axis `u = (ux, uy, uz)` and with `D_perp` across
    it, `dr = (sqrt(2 D_par) u u + sqrt(2 D_perp) (I - u u)) dW`. The axis diffuses on the unit sphere,
    `du = -2 D_r u dt + sqrt(2 D_r) (I - u u) dW_r` in the Itô form, and a boundary rescales it to unit length after
    every step against the drift of the discrete steps. The spin `psi` about the axis diffuses with `D_spin`, and its
    noise is correlated with the displacement along the axis through the coupling `D_c` of a chiral body, so that
    `<dr_par dpsi> = 2 D_c dt`, which needs `D_c² <= D_par D_spin`. It is a Janus colloid, an ellipsoid, or a
    bacterium shaped as a spiral.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles.

        D_par:
            The translational diffusion coefficient along the axis.

        D_perp:
            The translational diffusion coefficient across the axis.

        D_r:
            The rotational diffusion coefficient of the axis.

        D_spin:
            The rotational diffusion coefficient about the axis.

        D_c:
            The coupling of the translation along the axis and the rotation about it.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D_par: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D_perp: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        D_r: Annotated[float, RealSet.closed_open(0, oo)] = 0.75,
        D_spin: Annotated[float, RealSet.closed_open(0, oo)] = 0.75,
        D_c: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D_par = D_par
        self.D_perp = D_perp
        self.D_r = D_r
        self.D_spin = D_spin
        self.D_c = D_c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the translation and the rotation with their correlated noises, and the boundary of the axis.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        axis = [getattr(s.get_value(self.target), name) for name in DIRECTIONS]
        position = [getattr(s.get_value(self.target), name) for name in AXES]
        length = sqrt(sum(component**2 for component in axis))
        laws: list[DynamicLaw] = []
        for i, (coordinate, component) in enumerate(zip(position, axis, strict=True)):
            laws.append(DynamicLaw(target=component.diff(t), rate=-2 * s.get_value('D_r') * component))
            for j, other in enumerate(axis):
                projector = (1 if i == j else 0) - component * other
                laws.append(
                    DynamicLaw(
                        target=coordinate,
                        noise=sqrt(2 * s.get_value('D_perp')) * projector,
                        noise_params={'process': f'translation_{j}'},
                    ),
                )
                laws.append(
                    DynamicLaw(
                        target=coordinate,
                        noise=sqrt(2 * s.get_value('D_par')) * component * other,
                        noise_params={'process': f'translation_{j}'},
                    ),
                )
                laws.append(
                    DynamicLaw(
                        target=component,
                        noise=sqrt(2 * s.get_value('D_r')) * projector,
                        noise_params={'process': f'rotation_{j}'},
                    ),
                )
            laws.append(DynamicLaw(target=component, update=component / length))
        coupling = s.get_value('D_c') / sqrt(s.get_value('D_par'))
        for j, other in enumerate(axis):
            laws.append(
                DynamicLaw(
                    target=s.get_value(f'{self.target}.psi'),
                    noise=sqrt(2) * coupling * other,
                    noise_params={'process': f'translation_{j}'},
                ),
            )
        laws.append(
            DynamicLaw(
                target=s.get_value(f'{self.target}.psi'),
                noise=sqrt(2 * (s.get_value('D_spin') - coupling**2)),
                noise_params={'process': 'spin'},
            ),
        )
        self.laws_ = laws


class AnisotropicBrownianParticlesSystem(BaseSystem):
    """Overdamped axisymmetric Brownian particles in three dimensions.

    The particles translate and rotate.

    Every particle diffuses with `D_par` along its axis `u` and with `D_perp` across it, its axis diffuses on the unit
    sphere with `D_r`, so that `<u(t) . u(0)> = exp(-2 D_r t)`, and it spins about its axis with `D_spin`. The defaults
    are a Janus sphere of unit radius, `D_par = D_perp = D_t` and `D_r = 3 D_t / 4`, whose orientation is visible
    although its diffusion is isotropic. A prolate ellipsoid has `D_par > D_perp` from Perrin's factors, so its
    displacement over times shorter than `1 / D_r` is elongated along its axis. A chiral body, such as a spiral, has a
    coupling `D_c` of the translation along its axis and the rotation about it, `<dr_par dpsi> = 2 D_c dt`. These are
    Challenges 5.1 to 5.3 of Argun et al. The axis is held as a unit vector and rescaled to unit length after every
    step, and the particles start at the origin with axes drawn uniformly on the sphere. The system has the positions
    `particles.x`, `particles.y`, `particles.z`, the axes `particles.ux`, `particles.uy`, `particles.uz`, and the spins
    `particles.psi`.

    Args:
        n_particles:
            The number of particles.

        D_par:
            The translational diffusion coefficient along the axis.

        D_perp:
            The translational diffusion coefficient across the axis.

        D_r:
            The rotational diffusion coefficient of the axis.

        D_spin:
            The rotational diffusion coefficient about the axis.

        D_c:
            The coupling of the translation along the axis and the rotation about it.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial axes.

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

    Raises:
        ParamError:
            The coupling exceeds `sqrt(D_par D_spin)`.

    References:
        - Perrin 1934
        - Han et al. 2006
        - Argun et al. 2021
    """

    _topics = ('brownian motion', 'sde', 'rotational diffusion', 'three dimensions', 'anisotropy', 'chirality')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        D_par: float = 1.0,
        D_perp: float = 1.0,
        D_r: float = 0.75,
        D_spin: float = 0.75,
        D_c: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ANISOTROPIC_BROWNIAN_PARTICLES_SOLVER,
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
        self.D_par = D_par
        self.D_perp = D_perp
        self.D_r = D_r
        self.D_spin = D_spin
        self.D_c = D_c

    def _check(self) -> None:
        """Raise an error for a model constant the system cannot take.

        Raises:
            ParamError:
                The coupling exceeds `sqrt(D_par D_spin)`.
        """
        super()._check()
        if self.D_c**2 > self.D_par * self.D_spin:
            error_msg = (
                f'The D_c of {self._get_owner()} is {self.D_c!r}, which exceeds sqrt(D_par D_spin), so the diffusion '
                'tensor is not positive.'
            )
            raise ParamError(error_msg)

    def _build_system(self) -> System:
        """Return the system of overdamped axisymmetric Brownian particles in three dimensions."""
        axes = check_random_state(self.random_state).normal(size=(self.n_particles, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        particles = AnisotropicParticleElement(
            'particles',
            ux=axes[:, 0],
            uy=axes[:, 1],
            uz=axes[:, 2],
            n_members=self.n_particles,
        )
        diffusion = AnisotropicDiffusionInteraction(
            'diffusion',
            target='particles',
            D_par=self.D_par,
            D_perp=self.D_perp,
            D_r=self.D_r,
            D_spin=self.D_spin,
            D_c=self.D_c,
        )
        return System(
            self.label,
            components=[particles, diffusion],
        )


SYSTEM = 'anisotropic_brownian_particles'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
simulation = (
    AnisotropicBrownianParticlesSystem(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(201) * 0.05)
)

# %%
# Rotation and anisotropy
# -----------------------
# The axes should decorrelate as `exp(-2 D_r t)`, and for an ellipsoid with `D_par = 1.5` and `D_perp = 0.5` the
# displacements in the frame of the initial axis should be elongated along it at short times, and the gap should
# shrink as the axis turns, towards the mean coefficient `(D_par + 2 D_perp) / 3`.

ellipsoids = AnisotropicBrownianParticlesSystem(D_par=1.5, D_perp=0.5, D_r=0.5, random_state=0).prepare()
trajectory = ellipsoids.simulate(horizon=np.arange(201) * 0.05)
times = np.asarray(trajectory.times)
axes = np.stack([np.asarray(trajectory.get_values(f'particles.u{name}')) for name in 'xyz'], axis=-1)
positions = np.stack([np.asarray(trajectory.get_values(f'particles.{name}')) for name in 'xyz'], axis=-1)
along = (positions * axes[0]).sum(axis=-1)
across = (positions**2).sum(axis=-1) - along**2
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.semilogy(times, (axes * axes[0]).sum(axis=-1).mean(axis=1), label='simulation')
left.semilogy(times, np.exp(-2 * 0.5 * times), '--', color='black', label='exp(-2 D_r t)')
left.set_ylim(1e-2, 1.1)
left.set_xlabel('time')
left.set_ylabel('<u(t) . u(0)>')
left.legend()
right.plot(times[1:], (along**2).mean(axis=1)[1:] / (2 * times[1:]), label='along the initial axis')
right.plot(times[1:], across.mean(axis=1)[1:] / (4 * times[1:]), label='across it')
right.set_xlabel('time')
right.set_ylabel('apparent diffusion coefficient')
right.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the axes stay unit vectors and decorrelate at the rotational
# rate, the body frame diffusion tensor holds, and a coupling beyond the positive tensor is refused.

check_system(AnisotropicBrownianParticlesSystem(random_state=0))


def _bodies(n_particles=400, **settings):
    """Return the times, positions, axes, and spins of a run of anisotropic particles to time 1."""
    system = AnisotropicBrownianParticlesSystem(n_particles=n_particles, **settings, random_state=0).prepare()
    trajectory = system.simulate(horizon=1.0)
    positions = np.stack([np.asarray(trajectory.get_values(f'particles.{name}')) for name in 'xyz'], axis=-1)
    axes = np.stack([np.asarray(trajectory.get_values(f'particles.u{name}')) for name in 'xyz'], axis=-1)
    return np.asarray(trajectory.times), positions, axes, np.asarray(trajectory.get_values('particles.psi'))


# Check that the axes keep unit length and that `<u(t) . u(0)>` decays as `exp(-2 D_r t)` in three dimensions.
times, _, axes, _ = _bodies(2000)
assert np.abs(np.linalg.norm(axes, axis=-1) - 1).max() < 1e-12
correlation = (axes * axes[0]).sum(axis=-1).mean(axis=1)
np.testing.assert_allclose(correlation[[5, 10, 20]], np.exp(-1.5 * times[[5, 10, 20]]), atol=0.02)

# Test the short-time diffusion along and across the axis, and the coupling of translation and spin.
times, positions, axes, spins = _bodies(D_par=1.5, D_perp=0.5, D_r=0.5, D_c=0.5)
steps = np.diff(positions, axis=0)[:20]
along = (steps * axes[:20]).sum(axis=-1)
across = (steps**2).sum(axis=-1) - along**2
interval = times[1]
np.testing.assert_allclose(np.mean(along**2) / (2 * interval), 1.5, rtol=0.1)
np.testing.assert_allclose(np.mean(across) / (4 * interval), 0.5, rtol=0.1)
np.testing.assert_allclose(np.mean(along * np.diff(spins, axis=0)[:20]) / (2 * interval), 0.5, rtol=0.15)

# Check that a coupling larger than `sqrt(D_par D_spin)` is refused.
with expect_error(ParamError):
    AnisotropicBrownianParticlesSystem(D_par=1.0, D_spin=0.25, D_c=0.6).prepare()
