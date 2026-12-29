"""
# Double pendulum

A pendulum hanging from the bob of another, released from high up, tumbles chaotically: the lower bob traces a tangled,
never repeating path, and two releases that differ by a hair soon move in completely different ways.
"""

# %%
# The rods start high, at 2 and 2.5 radians from the downward vertical, and at rest. The default blueprint draws
# the rods, the bobs, and the fading trace of the lower bob.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex import systems
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Element
from skcomplex.types import Observable, Period, Role


def _get_double_bobs(theta1: float, theta2: float, l1: float, l2: float, **_: float) -> np.ndarray:
    """Return the positions of the two bobs of a double pendulum.

    The pendulum hangs from the origin.
    """
    first = np.array([l1 * np.sin(theta1), -l1 * np.cos(theta1)])
    return np.stack([first, first + np.array([l2 * np.sin(theta2), -l2 * np.cos(theta2)])])


class DoublePendulumElement(Element):
    """Double pendulum.

    A bob of mass `m2` on a rod of length `l2` hangs from a bob of mass `m1` on a rod `l1`.

    The angles `theta1` and `theta2` of the rods from the vertical wrap around the circle, and their angular velocities
    are `theta1'` and `theta2'`. The motion comes from `DoublePendulumInteraction`, which holds the masses and the
    lengths.

    Args:
        label:
            The label of the double pendulum.

        theta1:
            The initial angle of the upper rod.

        theta2:
            The initial angle of the lower rod.

        states:
            Further values by name, such as the initial angular velocities `theta1'` and `theta2'`, or `None`.
    """

    _visual = (
        'bodies',
        {'positions': _get_double_bobs, 'pivot': (0.0, 0.0), 'rods': True, 'traced': [1]},
    )

    def __init__(
        self,
        label: str,
        *,
        theta1: Annotated[float, Period(2 * math.pi)] = math.pi / 2,
        theta2: Annotated[float, Period(2 * math.pi)] = math.pi / 2,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.theta1 = theta1
        self.theta2 = theta2


class DoublePendulumInteraction(LagrangianInteraction):
    """Motion of a double pendulum.

    The motion is the Euler-Lagrange equations of its kinetic energy and gravity.

    The Lagrangian is `(m1 + m2) l1² θ1'² / 2 + m2 l2² θ2'² / 2 + m2 l1 l2 θ1' θ2' cos(θ1 - θ2) + (m1 + m2) g l1 cos θ1
    + m2 g l2 cos θ2`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the double pendulum.

        g:
            The gravitational acceleration.

        m1:
            The mass of the upper bob.

        m2:
            The mass of the lower bob.

        l1:
            The length of the upper rod.

        l2:
            The length of the lower rod.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
        m1: Annotated[float, RealSet.open(0, oo)] = 1.0,
        m2: Annotated[float, RealSet.open(0, oo)] = 1.0,
        l1: Annotated[float, RealSet.open(0, oo)] = 1.0,
        l2: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angles of the two rods."""
        return [context.get_value(f'{self.target}.theta1'), context.get_value(f'{self.target}.theta2')]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the double pendulum.

        Args:
            context:
                The namespace of the double pendulum and the time `t`.

            positions:
                The symbols of the two angles.

            velocities:
                The symbols of the two angular velocities.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        m1, m2, l1, l2, g = (context.get_value(name) for name in ('m1', 'm2', 'l1', 'l2', 'g'))
        theta1, theta2 = positions
        w1, w2 = velocities
        kinetic = (m1 + m2) * l1**2 * w1**2 / 2 + m2 * l2**2 * w2**2 / 2
        kinetic += m2 * l1 * l2 * w1 * w2 * cos(theta1 - theta2)
        return kinetic + (m1 + m2) * g * l1 * cos(theta1) + m2 * g * l2 * cos(theta2)


class DoublePendulumSystem(systems.BaseSystem):
    """A double pendulum, a pendulum hanging from the bob of another.

    The system is written as its two Lagrange equations.

    The equations `(m1 + m2) l1 θ1'' + m2 l2 θ2'' cos(θ1 - θ2) + m2 l2 θ2'² sin(θ1 - θ2) + (m1 + m2) g sin θ1 = 0` and
    `l2 θ2'' + l1 θ1'' cos(θ1 - θ2) - l1 θ1'² sin(θ1 - θ2) + g sin θ2 = 0` are solved jointly for the angular
    accelerations. The motion is chaotic at large amplitudes. The system has the angles `pendulum.theta1` and
    `pendulum.theta2`, which wrap around the circle, and their angular velocities `pendulum.theta1'` and
    `pendulum.theta2'`.

    Args:
        theta1:
            The initial angle of the upper rod from the vertical, in radians.

        theta2:
            The initial angle of the lower rod from the vertical, in radians.

        omega1:
            The initial angular velocity of the upper rod.

        omega2:
            The initial angular velocity of the lower rod.

        m1:
            The mass of the upper bob.

        m2:
            The mass of the lower bob.

        l1:
            The length of the upper rod.

        l2:
            The length of the lower rod.

        g:
            The gravitational acceleration.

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
        - Ryzhov et al. 2021
        - Argun et al. 2021
    """

    _topics = ('mechanics', 'ode', 'second order', 'chaos', 'lagrangian')

    def __init__(
        self,
        *,
        theta1: float = math.pi / 2,
        theta2: float = math.pi / 2,
        omega1: float = 0.0,
        omega2: float = 0.0,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        g: float = 9.81,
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
        self.theta1 = theta1
        self.theta2 = theta2
        self.omega1 = omega1
        self.omega2 = omega2
        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2
        self.g = g

    def _build_system(self) -> systems.System:
        """Return the system of a pendulum hanging from the bob of another."""
        pendulum = DoublePendulumElement(
            'pendulum',
            theta1=self.theta1,
            theta2=self.theta2,
            states={"theta1'": self.omega1, "theta2'": self.omega2},
        )
        motion = DoublePendulumInteraction(
            'motion',
            target='pendulum',
            g=self.g,
            m1=self.m1,
            m2=self.m2,
            l1=self.l1,
            l2=self.l2,
        )
        return systems.System(self.label, components=[pendulum, motion])


SYSTEM = 'double_pendulum'


def bobs(theta1, theta2):
    """Return the positions of the two bobs of unit rods."""
    first = np.array([np.sin(theta1), np.cos(theta1)])
    return first, first + np.array([np.sin(theta2), np.cos(theta2)])


system = DoublePendulumSystem(theta1=2.0, theta2=2.5)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(2401) * 0.005)

# %%
# Sensitive dependence on the initial angle
# -----------------------------------------
# A second double pendulum starts with its upper angle larger by `10^-8` radians. The distance between the lower bobs
# of the two pendulums should grow exponentially, a straight line on the logarithmic axis, until it is as large as the
# pendulum itself.

runs = [
    DoublePendulumSystem(theta1=np.pi / 2 + shift, theta2=np.pi / 2).prepare().simulate(horizon=np.arange(4001) * 0.005)
    for shift in [0.0, 1e-8]
]
lower = [
    bobs(np.ravel(run.get_values('pendulum.theta1')), np.ravel(run.get_values('pendulum.theta2')))[1] for run in runs
]
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(runs[0].times, np.linalg.norm(lower[0] - lower[1], axis=0))
ax.set_xlabel('time')
ax.set_ylabel('distance between the lower bobs')
ax.set_title('Two releases 1e-8 radians apart')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the double pendulum keeps its energy while it moves
# chaotically.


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


check_system(DoublePendulumSystem(theta1=2.0, theta2=2.5))
G = 9.81
names = ('pendulum.theta1', 'pendulum.theta2', 'pendulum.theta1_d1', 'pendulum.theta2_d1')
t1, t2, w1, w2 = _series(_run(DoublePendulumSystem(), 10.0, 0.05), *names)
kinetic = 0.5 * 2 * w1**2 + 0.5 * (w2**2 + 2 * w1 * w2 * np.cos(t1 - t2))
potential = -2 * G * np.cos(t1) - G * np.cos(t2)
assert np.ptp(kinetic + potential) < 1e-6
