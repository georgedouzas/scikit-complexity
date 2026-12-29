"""
# Pendulum with a vertically or horizontally oscillating pivot

A pendulum whose pivot is shaken up and down at twice its natural frequency swings ever higher from a tiny start, like
a child pumping a swing: parametric resonance pumps energy in at every half swing. Shaken sideways, the pivot drives the
pendulum like an external force instead.
"""

# %%
# The pivot oscillates with relative amplitude `ε = 0.2` at the frequency `Ω = 2 sqrt(g / l)`, and the pendulum starts
# at 0.1 radians at rest.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, cos, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex import systems
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element
from skcomplex.types import Observable, Period, Role

DIRECTIONS = ('vertical', 'horizontal')


class ParametricPendulumElement(Element):
    """Pendulum whose suspension point oscillates.

    The angle `theta` is the coordinate of `ParametricPendulumInteraction`, and `theta'` is its angular velocity.

    Args:
        label:
            The label of the pendulum.

        theta:
            The initial angle.

        states:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[float, Period(2 * math.pi)] = 0.1,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.theta = theta


class ParametricPendulumInteraction(LagrangianInteraction):
    """Motion of a pendulum whose suspension point oscillates.

    The point oscillates vertically or horizontally, and the motion is an Euler-Lagrange equation.

    The suspension point accelerates by `ε g cos Ω t`. Vertically, the Lagrangian per moment of inertia is
    `θ'² / 2 + (g / l)(1 + ε cos Ω t) cos θ`, and the acceleration modulates gravity, a parametric forcing.
    Horizontally, it is `θ'² / 2 + (g / l)(cos θ - ε cos Ω t sin θ)`, and the acceleration pushes the bob sideways, an
    external forcing. The Rayleigh dissipation `c θ'² / 2` adds the friction, so the angle follows
    `θ'' + c θ' + (g / l)(1 + ε cos Ω t) sin θ = 0` or `θ'' + c θ' + (g / l)(sin θ + ε cos Ω t cos θ) = 0`, with the
    gravity `g` and the length `l` of the rod.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the pendulum.

        g:
            The gravitational acceleration.

        epsilon:
            The amplitude of the acceleration of the suspension point, relative to `g`.

        Omega:
            The angular frequency of the suspension point.

        c:
            The friction coefficient.

        direction:
            The direction in which the suspension point oscillates, `'vertical'` or `'horizontal'`.

        l:
            The length of the rod.

    Raises:
        ValidationError:
            The direction is unknown.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
        epsilon: float = 0.2,
        Omega: Annotated[float, RealSet.closed_open(0, oo)] = 2 * math.sqrt(9.81),
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        direction: str = 'vertical',
        l: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.epsilon = epsilon
        self.Omega = Omega
        self.c = c
        self.direction = direction
        self.l = l

    def _check(self) -> None:
        """Raise an error for an unknown direction of the suspension point.

        Raises:
            ValidationError:
                The direction is unknown.
        """
        super()._check()
        if self.direction not in DIRECTIONS:
            error_msg = f'Unknown direction {self.direction!r}. Use one of {", ".join(DIRECTIONS)}.'
            raise ValidationError(error_msg)

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angle of the pendulum."""
        return [context.get_value(f'{self.target}.theta')]

    def _get_dissipation(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Rayleigh dissipation `c θ'² / 2` of the friction."""
        return context.get_value('c') * velocities[0] ** 2 / 2

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the parametric pendulum per moment of inertia.

        Args:
            context:
                The namespace of the pendulum, the time `t`, and the constants.

            positions:
                The symbol of the angle.

            velocities:
                The symbol of the angular velocity.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        theta = positions[0]
        drive = context.get_value('epsilon') * cos(context.get_value('Omega') * context.get_value('time'))
        frequency = context.get_value('g') / context.get_value('l')
        if self.direction == 'horizontal':
            return velocities[0] ** 2 / 2 + frequency * (cos(theta) - drive * sin(theta))
        return velocities[0] ** 2 / 2 + frequency * (1 + drive) * cos(theta)


class ParametricPendulumSystem(systems.BaseSystem):
    """A pendulum whose suspension point oscillates vertically or horizontally.

    The suspension point has the acceleration `ε g cos Ω t`.

    Vertically, the acceleration of the suspension point modulates gravity, `θ'' + c θ' + (g / l)(1 + ε cos Ω t) sin θ =
    0`. Small oscillations grow when `Ω` is close to twice the natural frequency `sqrt(g / l)`, the parametric resonance
    of a swing, while a pendulum at rest stays at rest. Horizontally, the acceleration pushes the bob sideways, `θ'' + c
    θ' + (g / l)(sin θ + ε cos Ω t cos θ) = 0`, which for small angles is a harmonic oscillator under an external force.
    Its amplitude grows linearly in time, as `ε Ω t / 2`, when `Ω` equals the natural frequency, the linear resonance,
    and the pendulum starts to swing even from rest. The system has the angle `swing.theta` and the angular velocity
    `swing.theta'`.

    Args:
        theta:
            The initial angle.

        omega:
            The initial angular velocity.

        g:
            The gravitational acceleration.

        l:
            The length of the rod.

        epsilon:
            The amplitude of the acceleration of the suspension point, relative to `g`.

        Omega:
            The angular frequency of the suspension point.

        c:
            The friction coefficient.

        direction:
            The direction in which the suspension point oscillates, `'vertical'` or `'horizontal'`.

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
        - Dilão 2023
    """

    _topics = ('mechanics', 'ode', 'second order', 'forcing', 'parametric resonance')

    def __init__(
        self,
        *,
        theta: float = 0.1,
        omega: float = 0.0,
        g: float = 9.81,
        l: float = 1.0,
        epsilon: float = 0.2,
        Omega: float = 2 * math.sqrt(9.81),
        c: float = 0.0,
        direction: str = 'vertical',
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
        self.theta = theta
        self.omega = omega
        self.g = g
        self.l = l
        self.epsilon = epsilon
        self.Omega = Omega
        self.c = c
        self.direction = direction

    def _build_system(self) -> systems.System:
        """Return the system of a pendulum whose suspension point oscillates."""
        motion = ParametricPendulumInteraction(
            'motion',
            target='swing',
            g=self.g,
            epsilon=self.epsilon,
            Omega=self.Omega,
            c=self.c,
            direction=self.direction,
            l=self.l,
        )
        swing = ParametricPendulumElement('swing', theta=self.theta, states={"theta'": self.omega})
        return systems.System(self.label, components=[swing, motion])


SYSTEM = 'parametric_pendulum'


blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/', contents=['+ /swing/theta'], name='angle'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = ParametricPendulumSystem(theta=0.1, omega=0.0, epsilon=0.2)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=6)
trajectory = system.prepare().simulate(horizon=np.arange(1501) * 0.02, observers=[observer])

# %%
# Exponential growth at resonance
# -------------------------------
# For small swings the pendulum obeys Mathieu's equation, whose amplitude grows at the rate `ε ω0 / 4` at the principal
# resonance `Ω = 2 ω0`. Started at 0.01 radians, the peaks of `|θ|` should rise parallel to that exponential, dashed,
# below it because a start at rest excites the growing and the decaying solutions equally, until the swings are large
# enough for the nonlinearity to detune them. Without the shaking, `ε = 0`, they should stay at 0.01.

natural = np.sqrt(9.81)
fig, ax = plt.subplots(figsize=(6, 4))
for epsilon in [0.2, 0.0]:
    run = (
        ParametricPendulumSystem(theta=0.01, omega=0.0, epsilon=epsilon)
        .prepare()
        .simulate(horizon=np.arange(4001) * 0.01)
    )
    times = np.asarray(run.times)
    angle = np.abs(np.ravel(run.get_values('swing.theta')))
    peaks = (angle[1:-1] > angle[:-2]) & (angle[1:-1] >= angle[2:])
    ax.semilogy(times[1:-1][peaks], angle[1:-1][peaks], 'o', markersize=3, label=f'ε = {epsilon}')
ax.semilogy(times, 0.01 * np.exp(0.2 * natural / 4 * times), '--', color='black', label='0.01 exp(ε ω0 t / 4)')
ax.set_ylim(0.005, 4)
ax.set_xlabel('time')
ax.set_ylabel('peak |θ| (radians)')
ax.set_title('Parametric resonance of a shaken pendulum')
ax.legend()
plt.show()

# %%
# Pivot oscillating horizontally
# ------------------------------
# Shaking the pivot sideways instead pushes the bob directly, a forced oscillator rather than a parametric one. At the
# natural frequency `Ω = ω0` and from rest, the swing should grow linearly as `ε ω0 t / 2`, dashed, while a pivot
# shaken vertically at the same frequency should leave the pendulum at rest.

fig, ax = plt.subplots(figsize=(6, 4))
for direction in ['horizontal', 'vertical']:
    system = ParametricPendulumSystem(theta=0.0, omega=0.0, epsilon=0.002, Omega=natural, direction=direction)
    run = system.prepare().simulate(horizon=np.arange(4001) * 0.01)
    times = np.asarray(run.times)
    ax.plot(times, np.ravel(run.get_values('swing.theta')), label=direction)
ax.plot(times, 0.002 * natural * times / 2, '--', color='black', label='ε ω0 t / 2')
ax.set_xlabel('time')
ax.set_ylabel('θ (radians)')
ax.set_title('Linear resonance of a pendulum shaken sideways')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, small swings grow when the pivot oscillates at twice the
# natural frequency, and a horizontal drive at the natural frequency grows the swing linearly from rest.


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


check_system(ParametricPendulumSystem(theta=0.1, omega=0.0, epsilon=0.2))
G = 9.81
resonant = _run(ParametricPendulumSystem(theta=0.01, epsilon=0.3), 20.0, 0.05)
detuned = _run(ParametricPendulumSystem(theta=0.01, epsilon=0.3, Omega=3.3 * math.sqrt(G)), 20.0, 0.05)
assert np.abs(np.sin(_series(resonant, 'swing.theta')[0])).max() > 0.3
assert np.abs(np.sin(_series(detuned, 'swing.theta')[0])).max() < 0.03
frequency = math.sqrt(9.81)
driven = [
    ParametricPendulumSystem(theta=0.0, epsilon=0.002, Omega=frequency, direction=direction).prepare().system_
    for direction in ('horizontal', 'vertical')
]
horizontal, vertical = (_series(_run(system, 20.0, 0.01), 'swing.theta')[0] for system in driven)
assert math.isclose(np.abs(horizontal[-200:]).max(), 0.002 * frequency * 20.0 / 2, rel_tol=0.05)
assert np.abs(vertical).max() == 0
