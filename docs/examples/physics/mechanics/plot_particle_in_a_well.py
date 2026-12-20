"""
# Particle in a well

A particle in the well `U(x) = k x² e^-x` rocks back and forth while its energy is below the barrier at `x = 2`, and
escapes over the barrier to infinity once its energy exceeds it, so the phase plane splits into trapped and free motion.
"""

# %%
# The particle starts at `x = 1` with velocity 0.5, energy about 0.86, below the barrier height `4 k e^-2 ≈ 1.08`
# for `k = 2`. The default blueprint shows the position, an anharmonic oscillation that leans towards the barrier.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import InertiaInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class ExponentialWellInteraction(Interaction):
    """Potential `k x² e^-x` on a particle in one dimension.

    The potential has a well at `x = 0` behind a barrier at `x = 2`. The particle of mass `m` follows
    `m x'' = -k (2 x - x²) e^-x`, with the mass of the interaction `inertia`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        k:
            The strength of the potential.

        inertia:
            The label of the interaction that holds the mass of the particle, such as an `InertiaInteraction`.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 2.0,
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the particle, the force `-dU/dx` over its mass.

        Args:
            context:
                The namespace of the particle, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        force = -context.k * (2 * x - x**2) * exp(-x)
        self.laws_ = [RateLaw(x.diff(context.t, 2), force / getattr(context, self.inertia).mass)]


class ParticleInAWellSystem(BaseSystem):
    """A particle moving without friction in the potential `U(x) = k x² e^-x`.

    The potential has a stable equilibrium at `x = 0` and an unstable one at `x = 2`, the top of a barrier of height `4
    k e^-2`. A particle in the well with less energy than the barrier oscillates, and one with more escapes to large
    `x`. The system has the particle `particle` and its position `particle.x` in one dimension, and the interaction
    `inertia` holds its mass.

    Args:
        x:
            The initial position.

        v:
            The initial velocity.

        k:
            The strength of the potential.

        m:
            The mass of the particle.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Starkovich 2021
    """

    _topics = ('mechanics', 'ode', 'potential', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 1.0,
        v: float = 0.5,
        k: float = 2.0,
        m: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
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
        self.x = x
        self.v = v
        self.k = k
        self.m = m

    def _build_system(self) -> System:
        """Return the system of a particle moving without friction in the potential `U(x) = k x² e^-x`."""
        return System(
            self.label,
            elements=[Element('particle', values={'x': self.x, "x'": self.v})],
            interactions=[
                InertiaInteraction('inertia', target='particle', mass=self.m),
                ExponentialWellInteraction('well', target='particle', k=self.k),
            ],
        )


SYSTEM = 'particle_in_a_well'

system = ParticleInAWellSystem(x=1.0, v=0.5, k=2.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.1)

# %%
# Trapped and escaping orbits
# ---------------------------
# The energy `E = v^2 / 2 + k x^2 e^-x` is conserved, so each orbit should follow one level curve of `E`. Orbits with
# `E` below the barrier, launched from `x = 1`, should close around the bottom of the well, while those above it should
# cross `x = 2` and run away. The dashed separatrix is the level curve through the barrier top.

grid_x, grid_v = np.meshgrid(np.linspace(-1.0, 6.0, 300), np.linspace(-2.0, 2.0, 300))
energy = grid_v**2 / 2 + 2 * grid_x**2 * np.exp(-grid_x)
fig, ax = plt.subplots(figsize=(6, 4))
ax.contour(grid_x, grid_v, energy, levels=[8 * np.exp(-2)], colors='black', linestyles='--')
for speed in [0.2, 0.5, 0.8, 0.9]:
    run = ParticleInAWellSystem(x=1.0, v=speed, k=2.0).prepare().simulate(horizon=np.arange(1251) * 0.02)
    position = np.ravel(run.get_values('particle.x'))
    velocity = np.ravel(run.get_values("particle.x'"))
    inside = position < 6
    ax.plot(position[inside], velocity[inside], label=f'v0 = {speed}')
ax.set_xlim(-1.0, 6.0)
ax.set_xlabel('x')
ax.set_ylabel('v')
ax.set_title('Phase portrait: trapped below the separatrix, free above')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the particle keeps its energy, staying in the well
# below the barrier energy `4 k e^-2` and escaping above it.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(ParticleInAWellSystem(x=1.0, v=0.5, k=2.0))
for v, bounded in [(0.5, True), (1.5, False)]:
    x, velocity = _series(_run(ParticleInAWellSystem(x=1.0, v=v), 20.0, 0.05), 'particle.x', "particle.x'")
    energy = 0.5 * velocity**2 + 2 * x**2 * np.exp(-x)
    assert np.ptp(energy) < 1e-8
    assert (x.max() < 2) == bounded
