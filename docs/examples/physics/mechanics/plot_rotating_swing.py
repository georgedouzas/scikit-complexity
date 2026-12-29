"""
# Rotating swing

The chairs of a merry-go-round swing outwards as the stand turns. Thrown out past their equilibrium angle they swing
back and forth about it, and since the stand conserves angular momentum it slows down whenever the chairs fly out and
speeds up whenever they fall in.
"""

# %%
# Eight chairs hang on chains of length 1 from rods of length 1 on a stand of inertia 10 that starts turning at 2
# radians per unit time, with the chains at 0.1 radians. The stand angle grows without bound and lies in `[0, 2π)`, so
# the observer below logs only the chain angle. The angular velocity of the stand, which oscillates in opposition,
# is plotted after the run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, cos, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable, Period, Role


class RotatingSwingElement(Element):
    """Rotating swing.

    Chairs on chains hang from the rods of a stand that turns about a vertical axis.

    The angle `phi` of the stand and the angle `theta` of the chains from the vertical are the coordinates of
    `RotatingSwingInteraction`, and their angular velocities are `phi'` and `theta'`.

    Args:
        label:
            The label of the swing.

        phi:
            The initial angle of the stand.

        theta:
            The initial angle of the chains.

        states:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        phi: Annotated[float, Period(2 * math.pi)] = 0.0,
        theta: float = 0.1,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.phi = phi
        self.theta = theta


class RotatingSwingInteraction(LagrangianInteraction):
    """Motion of a rotating swing.

    The motion is the Euler-Lagrange equations with a torque and friction on the stand.

    The Lagrangian is `[J + n m (a + l sin θ)²] φ'² / 2 + n m l² θ'² / 2 + n m g l cos θ`, the torque drives the angle
    `φ` of the stand, and the Rayleigh dissipation `c φ'² / 2` adds the friction of its axis.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the swing.

        g:
            The gravitational acceleration.

        torque:
            The torque that drives the stand.

        friction:
            The friction coefficient of the stand's axis.

        J:
            The moment of inertia of the stand.

        m:
            The mass of every chair.

        n_chairs:
            The number of chairs.

        a:
            The length of the rods.

        l:
            The length of the chains.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
        torque: float = 0.0,
        friction: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        J: Annotated[float, RealSet.open(0, oo)] = 10.0,
        m: Annotated[float, RealSet.open(0, oo)] = 1.0,
        n_chairs: Annotated[float, RealSet.open(0, oo)] = 8.0,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        l: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.torque = torque
        self.friction = friction
        self.J = J
        self.m = m
        self.n_chairs = n_chairs
        self.a = a
        self.l = l

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angles of the stand and the chains."""
        return [context.get_value(f'{self.target}.phi'), context.get_value(f'{self.target}.theta')]

    def _get_dissipation(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Rayleigh dissipation `c φ'² / 2` of the stand's axis."""
        return context.get_value('friction') * velocities[0] ** 2 / 2

    def _get_forces(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> list[Expression]:
        """Return the generalized forces, the torque on the stand and none on the chains."""
        return [context.get_value('torque'), 0]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the stand and the chairs.

        Args:
            context:
                The namespace of the swing, the time `t`, and the constants.

            positions:
                The symbols of the angles.

            velocities:
                The symbols of the angular velocities.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        n_chairs, m, a, l, J, g = (context.get_value(name) for name in ('n_chairs', 'm', 'a', 'l', 'J', 'g'))
        theta = positions[1]
        chairs = n_chairs * m
        radius = a + l * sin(theta)
        kinetic = (J + chairs * radius**2) * velocities[0] ** 2 / 2
        kinetic += chairs * l**2 * velocities[1] ** 2 / 2
        return kinetic + chairs * g * l * cos(theta)


class RotatingSwingSystem(BaseSystem):
    """A rotating swing.

    Chairs on chains hang from the rods of a stand that turns about a vertical axis.

    The stand of inertia `J` turns by the angle `φ`, and the chairs, all deflected by the same angle `θ`, follow the
    Lagrange equations `[J + n m (a + l sin θ)²] φ'' + 2 n m l φ' θ' (a + l sin θ) cos θ = M - c φ'` and `l θ'' - φ'² (a
    + l sin θ) cos θ + g sin θ = 0`. At a steady speed `ω` the chairs settle at the angle where `g tan θ = ω² (a + l sin
    θ)`. Without torque and friction the angular momentum of the swing is conserved. The system has the angle of the
    stand `swing.phi` and of the chains `swing.theta`, and their angular velocities `swing.phi'` and `swing.theta'`.

    Args:
        omega:
            The initial angular velocity of the stand.

        theta:
            The initial angle of the chains from the vertical.

        n_chairs:
            The number of chairs.

        J:
            The moment of inertia of the stand.

        m:
            The mass of every chair.

        a:
            The length of the rods.

        l:
            The length of the chains.

        g:
            The gravitational acceleration.

        torque:
            The torque that drives the stand.

        friction:
            The friction coefficient of the stand's axis.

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
    """

    _topics = ('mechanics', 'ode', 'second order', 'rotation', 'lagrangian')

    def __init__(
        self,
        *,
        omega: float = 2.0,
        theta: float = 0.1,
        n_chairs: int = 8,
        J: float = 10.0,
        m: float = 1.0,
        a: float = 1.0,
        l: float = 1.0,
        g: float = 9.81,
        torque: float = 0.0,
        friction: float = 0.0,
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
        self.omega = omega
        self.theta = theta
        self.n_chairs = n_chairs
        self.J = J
        self.m = m
        self.a = a
        self.l = l
        self.g = g
        self.torque = torque
        self.friction = friction

    def _build_system(self) -> System:
        """Return the system of a stand that turns with chairs on chains."""
        swing = RotatingSwingElement('swing', theta=self.theta, states={"phi'": self.omega})
        motion = RotatingSwingInteraction(
            'motion',
            target='swing',
            g=self.g,
            torque=self.torque,
            friction=self.friction,
            J=self.J,
            m=self.m,
            n_chairs=self.n_chairs,
            a=self.a,
            l=self.l,
        )
        return System(self.label, components=[swing, motion])


SYSTEM = 'rotating_swing'


# Workaround: remove once the core draws angles wrapped to (-π, π] and lets a blueprint leave the stand angle out.
class SwingObserver(RerunObserver):
    """Observer that also logs the chain angle."""

    def _prepare(self, problem):
        super()._prepare(problem)
        series = rr.SeriesLines(colors=[250, 150, 60], names='chain angle', widths=2)
        self.recording_.log('chairs/chain_angle', series, static=True)

    def _apply(self, frame=None):
        super()._apply(frame)
        if frame is not None and frame.step % self.interval == 0:
            self.recording_.log('chairs/chain_angle', rr.Scalars(frame.get_value('swing.theta')))


blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/chairs', name='chairs'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = RotatingSwingSystem(omega=2.0, theta=0.1)
observer = SwingObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.05, observers=[observer])

# %%
# Angular momentum and the equilibrium angle
# ------------------------------------------
# Without torque or friction the angular momentum `[J + n m (a + l sin θ)^2] φ'` should stay at its initial value. The
# chain angle should oscillate about the steady angle at which the chains and the stand turn together with that
# momentum, the solution of `g tan θ = φ'^2 (a + l sin θ)` with `φ' = L / [J + n m (a + l sin θ)^2]`, dashed.

times = np.asarray(trajectory.times)
theta = np.ravel(trajectory.get_values('swing.theta'))
speed = np.ravel(trajectory.get_values("swing.phi'"))
momentum = (10.0 + 8 * (1 + np.sin(theta)) ** 2) * speed
grid = np.linspace(0.0, 1.5, 3000)
steady_speed = momentum[0] / (10.0 + 8 * (1 + np.sin(grid)) ** 2)
equilibrium = grid[np.argmin(np.abs(9.81 * np.tan(grid) - steady_speed**2 * (1 + np.sin(grid))))]
fig, (angle, conserved) = plt.subplots(1, 2, figsize=(10, 4))
angle.plot(times, theta, label='chain angle')
angle.axhline(equilibrium, linestyle='--', color='black', label='steady angle at the conserved momentum')
angle.set_xlabel('time')
angle.set_ylabel('θ (radians)')
angle.set_title('Chains swing about the equilibrium angle')
angle.set_ylim(0.0, 0.75)
angle.legend(loc='upper center', ncol=2, fontsize=8)
conserved.plot(times, (momentum - momentum[0]) / momentum[0])
conserved.set_xlabel('time')
conserved.set_ylabel('relative change of the angular momentum')
conserved.set_title('Angular momentum is conserved')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the swing without torque keeps its angular momentum
# while the chairs swing out, and the Lagrangian interaction it is built on damps and forces a spring as the
# exact solution does and keeps the energy of coordinates whose velocities couple.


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


def _relative_spread(values):
    """Return the range of a conserved quantity relative to its size."""
    return float(np.ptp(values) / max(np.abs(values).max(), 1e-12))


check_system(RotatingSwingSystem(omega=2.0, theta=0.1))
theta, omega = _series(_run(RotatingSwingSystem(), 10.0, 0.05), 'swing.theta', "swing.phi'")
assert _relative_spread((10.0 + 8 * (1 + np.sin(theta)) ** 2) * omega) < 1e-8
assert np.ptp(omega) > 0.1


class _DampedSpringInteraction(LagrangianInteraction):
    """Mass on a spring with viscous damping and a constant force."""

    def __init__(self, label: str, *, target: Role, c: float = 0.0, F: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.c = c
        self.F = F

    def _get_coordinates(self, context):
        return [context.get_value(f'{self.target}.x')]

    def _get_lagrangian(self, context, positions, velocities):
        mass, stiffness = context.get_value(f'{self.target}.m'), context.get_value(f'{self.target}.k')
        return mass * velocities[0] ** 2 / 2 - stiffness * positions[0] ** 2 / 2

    def _get_dissipation(self, context, positions, velocities):
        return context.get_value('c') * velocities[0] ** 2 / 2

    def _get_forces(self, context, positions, velocities):
        return [context.get_value('F')]


class _CartesianPairInteraction(LagrangianInteraction):
    """Two coordinates whose kinetic energy couples their velocities."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _get_coordinates(self, context):
        return [context.get_value(f'{self.target}.x'), context.get_value(f'{self.target}.y')]

    def _get_lagrangian(self, context, positions, velocities):
        u, v = velocities
        x, y = positions
        return u**2 + u * v + v**2 - (x**2 + y**2) / 2


mass = Element('mass', states={'x': 0.0}, constants={'m': 1.0, 'k': 4.0})
motion = _DampedSpringInteraction('motion', target='mass', c=0.4, F=2.0)
spring = System(components=[mass, motion], solver=ACCURATE).prepare().simulate(horizon=_horizon(5, 0.1))
t = spring.times
frequency = np.sqrt(4.0 - 0.2**2)
expected = 0.5 - 0.5 * np.exp(-0.2 * t) * (np.cos(frequency * t) + 0.2 / frequency * np.sin(frequency * t))
np.testing.assert_allclose(spring.get_values('mass.x'), expected, atol=1e-8)
body = Element('body', states={'x': 1.0, 'y': 0.0})
pair = System(components=[body, _CartesianPairInteraction('motion', target='body')], solver=ACCURATE)
coupled = pair.prepare({"body.y'": 0.5}).simulate(horizon=_horizon(10, 0.1))
x, y, u, v = (coupled.get_values(name) for name in ('body.x', 'body.y', "body.x'", "body.y'"))
assert np.ptp(u**2 + u * v + v**2 + (x**2 + y**2) / 2) < 1e-8
assert np.ptp(y) > 0.1
