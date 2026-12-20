"""
# Circular billiard

A particle bouncing inside a circle hits the wall at the same angle every time, so its path is a regular star of chords
that never enters an inner circle, the caustic. The circular billiard is integrable: no chaos, only rotation.
"""

# %%
# The default blueprint draws the wall of the table and the whole path of the particle.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import FreeFlightInteraction
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import EventLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System
from skcomplex.core.types import Observable, Role

WALL_POINTS = 200


def _get_disc_wall(radius: float, **_: float) -> list[np.ndarray]:
    """Return the wall of a disc table as one closed polyline."""
    angles = np.linspace(0.0, 2 * np.pi, WALL_POINTS)
    return [radius * np.column_stack([np.cos(angles), np.sin(angles)])]


class DiscBilliardElement(Element):
    """Particle moving freely in the plane inside a disc.

    The particle has the position `(x, y)` and the velocity `(vx, vy)`, and the radius of the disc is a parameter of
    `DiscWallInteraction`.

    Args:
        label:
            The label of the particle.

        x:
            The initial horizontal position.

        y:
            The initial vertical position.

        vx:
            The initial horizontal velocity.

        vy:
            The initial vertical velocity.
    """

    _visual = ('bodies', {'positions': ('x', 'y'), 'trail': None, 'outline': _get_disc_wall})

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.3,
        y: float = 0.0,
        vx: float = 0.4,
        vy: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy


class DiscWallInteraction(Interaction):
    """Specular reflection of a particle off the wall of a disc of radius `radius`.

    When the particle reaches the wall `x² + y² = radius²` from inside, its velocity `v = (vx, vy)` becomes
    `v - 2 (v . n) n / |n|²` with the normal `n = (2 x, 2 y)`, so the angle of incidence equals the angle of
    reflection. It is a circular billiard table, a gas in a round container, or light in a circular mirror.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle, whose values are `x`, `y`, `vx`, and `vy`.

        radius:
            The radius of the disc.
    """

    _law_classes = (EventLaw,)

    def __init__(self, label: str, *, target: Role, radius: Annotated[float, RealSet.open(0, oo)] = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.radius = radius

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the event that reflects the velocity about the normal of the wall.

        Args:
            context:
                The namespace of the particle and the time `t`.
        """
        super()._prepare(context)
        p = context.target
        guard = p.x**2 + p.y**2 - context.radius**2
        normal = [2 * p.x, 2 * p.y]
        velocities = [p.vx, p.vy]
        speed = sum((v * n for v, n in zip(velocities, normal, strict=True)), SR(0))
        scale = 2 * speed / sum((n**2 for n in normal), SR(0))
        reset = {v: v - scale * n for v, n in zip(velocities, normal, strict=True)}
        self.laws_ = [EventLaw(guard, reset, direction=1, label=self.label)]


class CircularBilliardSystem(systems.BaseSystem):
    """A particle moving freely inside a circle and reflecting specularly off its wall.

    The angle of incidence is the same at every bounce, so the circular billiard is integrable. The system has the
    position `particle.x`, `particle.y` and the velocity `particle.vx`, `particle.vy`.

    Args:
        x:
            The initial horizontal position.

        y:
            The initial vertical position.

        vx:
            The initial horizontal velocity.

        vy:
            The initial vertical velocity.

        radius:
            The radius of the table.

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
        - Tabachnikov 2005
        - Datseris and Parlitz 2022
    """

    _topics = ('mechanics', 'events', 'billiard', 'integrable')

    def __init__(
        self,
        *,
        x: float = 0.3,
        y: float = 0.0,
        vx: float = 0.4,
        vy: float = 1.0,
        radius: float = 1.0,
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
        self.vx = vx
        self.vy = vy
        self.radius = radius

    def _build_system(self) -> systems.System:
        """Return the system of a particle moving freely inside a circle and reflecting off its wall."""
        particle = DiscBilliardElement('particle', x=self.x, y=self.y, vx=self.vx, vy=self.vy)
        return systems.System(
            self.label,
            elements=[particle],
            interactions=[
                FreeFlightInteraction('flight', target='particle'),
                DiscWallInteraction('bounce', target='particle', radius=self.radius),
            ],
        )


SYSTEM = 'circular_billiard'


system = CircularBilliardSystem(x=0.3, y=0.0, vx=0.4, vy=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.02, observers=[observer])

# %%
# The caustic
# -----------
# Angular momentum `L = x v_y - y v_x` is conserved between bounces and by every reflection, so each chord passes at
# the distance `|L| / |v|` from the centre. The distance of the particle from the centre should never drop below
# that radius, and its histogram should pile up at the caustic, where the chords are tangent.

x, y = np.ravel(trajectory.get_values('particle.x')), np.ravel(trajectory.get_values('particle.y'))
vx, vy = np.ravel(trajectory.get_values('particle.vx')), np.ravel(trajectory.get_values('particle.vy'))
momentum = x * vy - y * vx
caustic = abs(momentum[0]) / np.hypot(0.4, 1.0)
fig, (conserved, radii) = plt.subplots(1, 2, figsize=(10, 4))
conserved.plot(trajectory.times, momentum)
conserved.set_ylim(0, 0.5)
conserved.set_xlabel('time')
conserved.set_ylabel('angular momentum L')
conserved.set_title('L is conserved by every bounce')
radii.hist(np.hypot(x, y), bins=40, density=True, alpha=0.6)
radii.axvline(caustic, color='black', linestyle='--', label=f'caustic |L| / |v| = {caustic:.3f}')
radii.set_xlabel('distance from the centre')
radii.set_ylabel('probability density')
radii.set_title('The path never enters the caustic')
radii.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the billiard keeps its speed and its angle of incidence
# at every bounce, and the free flight it is built on moves a particle along a straight line.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(CircularBilliardSystem(x=0.3, y=0.0, vx=0.4, vy=1.0))
billiard = CircularBilliardSystem().prepare().simulate(horizon=np.arange(401) * 0.05)
speeds = np.hypot(billiard.get_values('particle.vx'), billiard.get_values('particle.vy'))
np.testing.assert_allclose(speeds, math.hypot(0.4, 1.0), rtol=1e-6)
assert np.hypot(billiard.get_values('particle.x'), billiard.get_values('particle.y')).max() <= 1.0 + 1e-9
incidence = [abs(event.before[0] * event.before[2] + event.before[1] * event.before[3]) for event in billiard.events]
assert len(incidence) > 5
assert np.ptp(incidence) < 1e-6

particle = Element('particle', values={'x': 1.0, 'y': -1.0, 'vx': 0.5, 'vy': 2.0})
flight = System(elements=[particle], interactions=[FreeFlightInteraction('flight', target='particle')]).prepare()
straight = flight.simulate(horizon=_horizon(2, 0.5))
np.testing.assert_allclose(straight.get_values('particle.x'), 1.0 + 0.5 * straight.times, rtol=1e-6)
np.testing.assert_allclose(straight.get_values('particle.y'), -1.0 + 2.0 * straight.times, rtol=1e-6)
