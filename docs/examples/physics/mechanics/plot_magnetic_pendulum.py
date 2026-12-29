"""
# Magnetic pendulum

A magnetic bob swinging over three magnets wanders between them in a tangled path before friction makes it settle over
one. Which magnet wins depends so sensitively on where the bob is released that the basins of the magnets are fractal.
"""

# %%
# The bob is released at rest at `(1, 1.5)` above three magnets on the unit circle, with the restoring frequency 1 and
# the friction `q = 0.2`. The default blueprint shows the bob in the plane with its path, which spirals among the
# magnets before coming to rest.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import InertiaInteraction, LinearDragInteraction, RestoringForceInteraction
from skcomplex import systems
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Element, Interaction
from skcomplex.types import Observable, Role


class MagnetInteraction(Interaction):
    """Magnet below the plane of a pendulum bob.

    The magnet at `(x0, y0)` attracts the bob of mass `m`, which the interaction `inertia` holds, with the energy
    `-gamma / sqrt(r² + d²)`, where `r` is the distance of the bob from the magnet in the plane, so the bob follows
    `m x'' = -gamma (x - x0) / (r² + d²)^(3/2)` and `m y'' = -gamma (y - y0) / (r² + d²)^(3/2)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the bob.

        x0:
            The horizontal position of the magnet in the plane.

        y0:
            The vertical position of the magnet in the plane.

        gamma:
            The strength of the magnet.

        d:
            The height of the bob above the plane of the magnets.

        inertia:
            The label of the interaction that holds the mass of the bob, such as an `InertiaInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        x0: float = 0.0,
        y0: float = 0.0,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        d: Annotated[float, RealSet.open(0, oo)] = 0.3,
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.x0 = x0
        self.y0 = y0
        self.gamma = gamma
        self.d = d
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the bob towards the magnet.

        Args:
            context:
                The namespace of the bob, the time `t`, and the constants.
        """
        super()._prepare(context)
        t, bob = context.get_value('time'), context.get_value(self.target)
        dx, dy = bob.x - context.get_value('x0'), bob.y - context.get_value('y0')
        pull = (
            -context.get_value('gamma')
            / (dx**2 + dy**2 + context.get_value('d') ** 2) ** (3 / 2)
            / context.get_value(f'{self.inertia}.mass')
        )
        self.laws_ = [
            DynamicLaw(target=bob.x.diff(t, 2), rate=pull * dx),
            DynamicLaw(target=bob.y.diff(t, 2), rate=pull * dy),
        ]


class MagneticPendulumSystem(systems.BaseSystem):
    """A magnetic bob on a string swinging above magnets on a circle.

    The bob comes to rest at one of the magnets.

    The bob follows `x'' = -ω² x - q x' - Σ gamma (x - x_i) / d_i³` with `d_i = sqrt(|x - x_i|² + d²)`. The basins of
    the magnets have fractal boundaries. The system has the bob `bob` and its position `(bob.x, bob.y)`.

    Args:
        x:
            The initial horizontal position of the bob.

        y:
            The initial vertical position of the bob.

        n_magnets:
            The number of magnets, evenly spaced on the unit circle.

        omega:
            The natural frequency of the pendulum.

        q:
            The friction coefficient.

        gamma:
            The strength of every magnet.

        d:
            The height of the bob above the plane of the magnets.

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
        - Datseris and Parlitz 2022
    """

    _topics = ('mechanics', 'ode', 'multistability', 'fractal basins')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.5,
        n_magnets: int = 3,
        omega: float = 1.0,
        q: float = 0.2,
        gamma: float = 1.0,
        d: float = 0.3,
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
        self.y = y
        self.n_magnets = n_magnets
        self.omega = omega
        self.q = q
        self.gamma = gamma
        self.d = d

    def _build_system(self) -> systems.System:
        """Return the system of a magnetic bob on a string swinging above magnets on a circle."""
        angles = 2 * np.pi * np.arange(self.n_magnets) / self.n_magnets
        magnets = [
            MagnetInteraction(
                f'magnet_{index}',
                target='bob',
                x0=round(float(np.cos(angle)), 12),
                y0=round(float(np.sin(angle)), 12),
                gamma=self.gamma,
                d=self.d,
            )
            for index, angle in enumerate(angles)
        ]
        plane = ('x', 'y')
        return systems.System(
            self.label,
            components=[
                Element('bob', states={'x': self.x, 'y': self.y}),
                InertiaInteraction('inertia', target='bob'),
                RestoringForceInteraction('string', target='bob', k=self.omega**2, coordinates=plane),
                LinearDragInteraction('friction', target='bob', gamma=self.q, coordinates=plane),
                *magnets,
            ],
        )


SYSTEM = 'magnetic_pendulum'

system = MagneticPendulumSystem(x=1.0, y=1.5, n_magnets=3)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.1)

# %%
# Sensitive dependence on the release point
# -----------------------------------------
# Along a line of 80 release points, the magnet nearest to the final resting place should switch irregularly among all
# three, with short runs of one magnet broken by isolated releases that end at another, the mark of intertwined,
# fractal basins. Only the outer ends of the line, far from the magnets, give long runs of the same magnet.

angles = 2 * np.pi * np.arange(3) / 3
magnets = np.column_stack([np.cos(angles), np.sin(angles)])
starts = np.linspace(-2.0, 2.0, 80)
winners = []
for start in starts:
    run = MagneticPendulumSystem(x=start, y=1.5, n_magnets=3).prepare().simulate(horizon=np.arange(401) * 0.1)
    final = np.array([run.get_values('bob.x')[-1], run.get_values('bob.y')[-1]]).ravel()
    winners.append(np.argmin(np.linalg.norm(magnets - final, axis=1)))
fig, ax = plt.subplots(figsize=(8, 3))
ax.scatter(starts, winners, c=winners, cmap='viridis', s=18)
ax.set_yticks(range(3))
ax.set_xlabel('release x (with y = 1.5)')
ax.set_ylabel('magnet where the bob rests')
ax.set_title('Final magnet against the release point')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the damped pendulum comes to rest near one of the
# magnets.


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


check_system(MagneticPendulumSystem(x=1.0, y=1.5, n_magnets=3))
settled = _run(MagneticPendulumSystem(), 100.0, 5.0, solver=ScipyODESolver())
x, y, vx, vy = (array[-1] for array in _series(settled, 'bob.x', 'bob.y', "bob.x'", "bob.y'"))
magnets = np.stack([np.cos(2 * np.pi * np.arange(3) / 3), np.sin(2 * np.pi * np.arange(3) / 3)], axis=1)
assert np.linalg.norm([vx, vy]) < 1e-3
assert np.linalg.norm(magnets - np.array([x, y]), axis=1).min() < 0.5
