"""
# Tilted periodic potential

The particles leave the origin and drift to the right down the tilted periodic potential, hopping from well to well,
while thermal noise spreads them out, so the cloud moves at a steady mean velocity and widens.
"""

# %%
# The example builds `TiltedPeriodicPotentialSystem` with 20 particles in the potential `0.5 cos(2 pi x) - f x` at
# `kT = 0.5`, with the force `f = 1`, and simulates it for 50 time units. The observer saves every frame with the
# default blueprint, whose primary view holds the positions of the particles.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, oo, sin, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import FrictionNoiseInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

TILTED_PERIODIC_POTENTIAL_SOLVER = SDESolver(dt=0.005)


class TiltedWashboardInteraction(Interaction):
    """Tilted periodic potential `U(x) - f x` on overdamped particles on a line.

    The periodic part is `U(x) = U0 cos(2 pi x / L)`.

    The force divides by the friction `gamma` of the particles, which the interaction `friction` holds.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        U0:
            The amplitude of the periodic potential, half its barrier height.

        L:
            The period of the potential.

        f:
            The constant non-conservative force that tilts the potential.

        friction:
            The label of the interaction that holds the friction `gamma` of the particles, such as a
            `FrictionNoiseInteraction`.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        U0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        L: Annotated[float, RealSet.open(0, oo)] = 1.0,
        f: float = 0.0,
        friction: str = 'bath',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.U0 = U0
        self.L = L
        self.f = f
        self.friction = friction

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target down the tilted potential `U0 cos(2 pi x / L) - f x`.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, x = context, context.target.x
        force = 2 * math.pi * s.U0 / s.L * sin(2 * math.pi * x[0] / s.L) + s.f
        self.laws_ = [RateLaw(x, vector(SR, [force / getattr(s, self.friction).gamma]))]


class TiltedPeriodicPotentialSystem(BaseSystem):
    """Overdamped particles in a tilted periodic potential.

    The potential is `V(x) = U0 cos(2 pi x / L) - f x`.

    The force `f` breaks the left and right symmetry, so the particles reach a nonequilibrium steady state with a
    uniform probability current `J`. Their mean velocity is `J L = L (1 - exp(-f L / kT)) / int_0^L dx int_0^L dy
    exp((V(x) - V(x - y)) / kT) kT / gamma`, which is `f / gamma` without the potential and exponentially small in the
    barrier for a weak force. The particles start at the origin. The system has the positions `particles.x`.

    Args:
        n_particles:
            The number of independent particles.

        f:
            The constant force that tilts the potential.

        U0:
            The amplitude of the periodic potential.

        L:
            The period of the potential.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Bertin 2021
        - Risken 1996
        - Reimann 2002
    """

    _topics = ('brownian motion', 'sde', 'nonequilibrium steady state', 'current')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        f: float = 1.0,
        U0: float = 0.5,
        L: float = 1.0,
        gamma: float = 1.0,
        kT: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TILTED_PERIODIC_POTENTIAL_SOLVER,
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
        self.f = f
        self.U0 = U0
        self.L = L
        self.gamma = gamma
        self.kT = kT

    def _build_system(self) -> System:
        """Return the system of overdamped particles in a tilted periodic potential."""
        particles = Element(
            'particles',
            values={'x': np.zeros((self.n_particles, 1))},
            n_members=self.n_particles,
        )
        washboard = TiltedWashboardInteraction('washboard', target='particles', U0=self.U0, L=self.L, f=self.f)
        bath = FrictionNoiseInteraction('bath', target='particles', temperature=self.kT, gamma=self.gamma)
        return System(
            self.label,
            elements=[particles],
            interactions=[washboard, bath],
            space=ContinuousSpace(n_dim=1),
        )


SYSTEM = 'tilted_periodic_potential'

system = TiltedPeriodicPotentialSystem(
    n_particles=20,
    f=1.0,
    U0=0.5,
    L=1.0,
    kT=0.5,
    solver=SDESolver(dt=0.005),
    random_state=0,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.25)

# %%
# Mean velocity against the force
# -------------------------------
# On the periodic interval the steady probability current of the Fokker-Planck equation gives the mean velocity
# `v = L (1 - exp(-f L / kT)) / int_0^L dx int_0^L dy exp((V(x) - V(x - y)) / kT) kT / gamma`, with
# `V(x) = U0 cos(2 pi x / L) - f x`. The mean velocities measured over a range of forces should follow this curve,
# which stays far below the free drift `f / gamma` for weak forces, where the barriers hold the particles back, and
# joins it for strong forces. The positions of the run above should drift linearly in time at the predicted velocity.


def tilted_potential(position, f, U0=0.5, L=1.0):
    return U0 * np.cos(2 * np.pi * position / L) - f * position


def exact_velocity(f, U0=0.5, L=1.0, kT=0.5, gamma=1.0):
    x = np.linspace(0.0, L, 400, endpoint=False)
    first, second = np.meshgrid(x, x, indexing='ij')
    difference = tilted_potential(first, f, U0, L) - tilted_potential(first - second, f, U0, L)
    integral = np.exp(difference / kT).mean() * L**2
    return L * (1 - np.exp(-f * L / kT)) / integral * kT / gamma


forces = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
velocities = []
for f in forces:
    tilted = TiltedPeriodicPotentialSystem(
        n_particles=300,
        f=f,
        solver=SDESolver(dt=0.005),
        random_state=1,
    ).prepare()
    run = tilted.simulate(horizon=np.arange(31.0))
    positions = run.get_values('particles.x')[..., 0]
    velocities.append((positions[-1] - positions[5]).mean() / 25)

times = trajectory.times
mean_position = trajectory.get_values('particles.x')[..., 0].mean(axis=1)

fig, (current, drift) = plt.subplots(1, 2, figsize=(10, 4))
grid = np.linspace(0.05, 4.0, 60)
current.plot(grid, [exact_velocity(f) for f in grid], color='black', label='exact current')
current.plot(grid, grid, color='grey', linestyle='--', label='free drift f / gamma')
current.plot(forces, velocities, 'o', label='simulated')
current.set_xlabel('force f')
current.set_ylabel('mean velocity')
current.set_title('A tilt drives a steady current')
current.legend()
drift.plot(times, mean_position, label='simulated mean position')
drift.plot(times, exact_velocity(1.0) * times, color='black', linestyle='--', label='exact velocity times t')
drift.set_xlabel('time')
drift.set_ylabel('mean position')
drift.set_title('The particles drift at a constant velocity')
drift.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the mean velocity matches the exact steady current of the tilted
# periodic potential.

check_system(
    TiltedPeriodicPotentialSystem(
        n_particles=20,
        f=1.0,
        U0=0.5,
        L=1.0,
        kT=0.5,
        solver=SDESolver(dt=0.005),
        random_state=0,
    ),
)

STANDARD_ERRORS = 3


def _washboard_velocity(f, *, U0, L, kT, gamma, n_points=400):
    """Return the exact mean velocity of an overdamped particle in the tilted potential `U0 cos(2 pi x / L) - f x`."""
    x = np.linspace(0.0, L, n_points, endpoint=False)
    first, second = np.meshgrid(x, x, indexing='ij')

    def potential(position):
        return U0 * np.cos(2 * np.pi * position / L) - f * position

    integral = np.exp((potential(first) - potential(first - second)) / kT).mean() * L**2
    return L * (1 - math.exp(-f * L / kT)) / integral * kT / gamma


# Check that the mean velocity matches the exact steady current of the tilted periodic potential.
for f in [0.5, 2.0]:
    system = TiltedPeriodicPotentialSystem(
        n_particles=500,
        f=f,
        U0=0.5,
        L=1.0,
        kT=0.5,
        solver=SDESolver(dt=0.005),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(31.0))
    positions = trajectory.get_values('particles.x')[..., 0]
    velocities = (positions[-1] - positions[5]) / 25
    error = velocities.std() / math.sqrt(velocities.size)
    exact = _washboard_velocity(f, U0=0.5, L=1.0, kT=0.5, gamma=1.0)
    assert abs(velocities.mean() - exact) < STANDARD_ERRORS * error + 0.02 * exact
