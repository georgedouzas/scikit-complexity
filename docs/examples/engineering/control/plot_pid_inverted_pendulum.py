"""
# PID-stabilised inverted pendulum

A PID controller of the angle pushes a cart to keep the pendulum on top of it upright. From a tilt of 0.1 radians the
pendulum swings back to upright within a second and stays there, while the cart drifts away, since the controller
does not watch its position.
"""

# %%
# The example builds `PidInvertedPendulumSystem` with a cart of mass 1, a point mass 0.1 on a rod of length 0.5, and
# the gains `kp = 40`, `ki = 1`, and `kd = 8`. RK4 integrates it with steps of 1 ms, and the controller sets the force
# after every step. The default blueprint shows the angle, the position, and the force in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import clip
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

PID_INVERTED_PENDULUM_SOLVER = RungeKuttaSolver(dt=0.001)


GRAVITY = 9.81


FORCE_LIMIT = 50.0


class CartPendulumInteraction(Interaction):
    """Motion of an inverted pendulum on a cart that a bounded horizontal force pushes.

    It follows Åström and Murray. The cart of mass `M` at position `x` carries a point mass `m` at the end of a rod of
    length `l`, at the angle `theta` from upright, positive towards negative `x`. The equations of motion are
    `(M + m) x'' - m l theta'' cos(theta) + m l theta'^2 sin(theta) = force` and
    `l theta'' - x'' cos(theta) = g sin(theta)`, so upright is unstable and a positive force tilts the pendulum back
    from a positive angle. The cart holds `x`, `theta`, and the control input `force`, and the motion holds the masses
    and the length.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cart.

        g:
            The acceleration of gravity.

        M:
            The mass of the cart.

        m:
            The mass at the end of the rod.

        l:
            The length of the rod.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = GRAVITY,
        M: Annotated[float, RealSet.open(0, oo)] = 1.0,
        m: Annotated[float, RealSet.open(0, oo)] = 0.1,
        l: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.M = M
        self.m = m
        self.l = l

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the equations of motion of the cart and the pendulum.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s, cart, t = context, context.get_value(self.target), context.get_value('time')
        x_acceleration, theta_acceleration = cart.x.diff(t, 2), cart.theta.diff(t, 2)
        spin = cart.theta.diff(t)
        self.laws_: list[DynamicLaw | StaticLaw] = [
            StaticLaw(
                constraint=(s.get_value('M') + s.get_value('m')) * x_acceleration
                - s.get_value('m') * s.get_value('l') * theta_acceleration * cos(cart.theta)
                + s.get_value('m') * s.get_value('l') * spin**2 * sin(cart.theta)
                == cart.force,
            ),
            StaticLaw(
                constraint=s.get_value('l') * theta_acceleration - x_acceleration * cos(cart.theta)
                == s.get_value('g') * sin(cart.theta),
            ),
        ]


class PIDInteraction(Interaction):
    """Proportional-integral-derivative controller of a control input of a plant.

    It sets the control input from the error of a measure. The error is `e = setpoint - y` for the measured state `y`,
    and the controller sets the control input to `u = kp e + ki I - kd y'`, clipped to the limits, with the derivative
    taken on the measure. The integral `I' = e` of the error is the value `value` of the element bound to the role
    `integrator`, such as `Element('memory', values={'value': 0.0})`. The controller sets the control input of the
    plant after every solver step, so it holds within a step like a sampled controller. The derivative term reads
    the first derivative of the measure, so a measure with a derivative term is a state of order 2.

    Args:
        label:
            The label of the controller.

        plant:
            The path of the element that holds the measure and the control input.

        integrator:
            The path of the integrator of the error.

        kp:
            The proportional gain.

        ki:
            The integral gain.

        kd:
            The derivative gain.

        setpoint:
            The value the measure is kept at.

        control:
            The name of the adaptive constant of the plant that the controller sets.

        measure:
            The name of the measured state of the plant.

        limits:
            The lower and upper limit of the control input, or `None` for no limits.
    """

    def __init__(
        self,
        label: str,
        *,
        plant: Role,
        integrator: Role,
        kp: float = 1.0,
        ki: float = 0.0,
        kd: float = 0.0,
        setpoint: float = 0.0,
        control: str = 'u',
        measure: str = 'y',
        limits: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(label)
        self.plant = plant
        self.integrator = integrator
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.control = control
        self.measure = measure
        self.limits = limits

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the integral of the error and the control input it sets.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s, value = context, context.get_value(f'{self.integrator}.value')
        measured = getattr(s.get_value(self.plant), self.measure)
        error = s.get_value('setpoint') - measured
        output = s.get_value('kp') * error + s.get_value('ki') * value
        if self.kd != 0:
            output -= s.get_value('kd') * measured.diff(s.get_value('time'))
        self.laws_: list[DynamicLaw | StaticLaw] = [
            DynamicLaw(target=value.diff(s.get_value('time')), rate=error),
            DynamicLaw(
                target=getattr(s.get_value(self.plant), self.control),
                update=clip(output, *(self.limits or (None, None))),
            ),
        ]


def _get_tilt(s: SimpleNamespace) -> Expression:
    """Return the angle of the pendulum from upright."""
    tilt: Expression = s.cart.theta
    return tilt


class PidInvertedPendulumSystem(BaseSystem):
    """An inverted pendulum on a cart that a PID controller of its angle keeps upright.

    The controller sets the force on the cart to `kp e + ki ∫ e dt - kd theta'` from the error `e = -theta` of the
    angle, within the bounds of the force. Near upright the closed loop is stable when `kp > (M + m) g` and `kd > 0`,
    and the angle returns to upright while the cart drifts. The system has the angle `cart.theta`, the position
    `cart.x`, the force `cart.force`, and the observable `tilt`.

    Args:
        theta:
            The initial angle from upright.

        kp:
            The proportional gain.

        ki:
            The integral gain.

        kd:
            The derivative gain.

        M:
            The mass of the cart.

        m:
            The mass at the end of the rod.

        l:
            The length of the rod.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Åström and Murray 2008
    """

    _topics = ('control', 'feedback', 'pid', 'unstable equilibrium', 'ode')
    _observables = (Observable('tilt', _get_tilt),)

    def __init__(
        self,
        *,
        theta: float = 0.1,
        kp: float = 40.0,
        ki: float = 1.0,
        kd: float = 8.0,
        M: float = 1.0,
        m: float = 0.1,
        l: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = PID_INVERTED_PENDULUM_SOLVER,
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
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.M = M
        self.m = m
        self.l = l

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        values = {'x': 0.0, 'theta': self.theta, 'force': 0.0}
        controller = PIDInteraction(
            'pid',
            plant='cart',
            integrator='memory',
            control='force',
            measure='theta',
            kp=self.kp,
            ki=self.ki,
            kd=self.kd,
            limits=(-FORCE_LIMIT, FORCE_LIMIT),
        )
        return System(
            self.label,
            components=[
                Element('cart', states=values),
                Element('memory', states={'value': 0.0}),
                controller,
                CartPendulumInteraction('motion', target='cart', M=self.M, m=self.m, l=self.l),
            ],
        )


SYSTEM = 'pid_inverted_pendulum'

system = PidInvertedPendulumSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101) * 0.05, observers=[observer])

# %%
# The closed loop near upright
# ----------------------------
# Linearised near upright and without the small integral term, the angle follows
# `M l theta'' = -kd theta' - (kp - (M + m) g) theta`, a damped oscillator. Its solution from the tilt 0.1 should
# follow the simulated angle closely.

M, m, l, g, kp, kd = 1.0, 0.1, 0.5, 9.81, 40.0, 8.0
roots = np.roots([M * l, kd, kp - (M + m) * g])
times = trajectory.times
first, second = roots
linear = 0.1 * (second * np.exp(first * times) - first * np.exp(second * times)) / (second - first)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(times, trajectory.get_values('cart.theta'), label='simulated angle')
ax.plot(times, np.real(linear), '--', label='linear closed loop')
ax.axhspan(-0.01, 0.01, color='gray', alpha=0.2, label='within 0.01 of upright')
ax.set_xlabel('time (s)')
ax.set_ylabel('angle theta from upright')
ax.set_title('The controller restores the upright pendulum')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the controller brings the pendulum back upright, which falls
# without it, and the motion holds the length of the rod.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(PidInvertedPendulumSystem())

checked = PidInvertedPendulumSystem().prepare().simulate(horizon=np.arange(101) * 0.05)
assert np.isclose(checked.get_values('cart.theta')[0], 0.1)
late = checked.times >= 2.0
assert np.all(np.abs(checked.get_values('cart.theta')[late]) < 0.01)
assert np.all(np.abs(checked.get_values('tilt')) <= 0.1 + 1e-12)

cart = Element('cart', states={'x': 0.0, 'theta': 0.1}, constants={'force': 0.0})
falling = System(components=[cart, CartPendulumInteraction('motion', target='cart')])
assert falling.prepare().simulate(horizon=_horizon(1, 0.1)).get_values('cart.theta')[-1] > 0.5

assert PidInvertedPendulumSystem().prepare().system_.get_params()['motion__l'] == 0.5
