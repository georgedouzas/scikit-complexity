"""
# PID control loop

The controller drives the output of a work process to its set point. When a disturbance steps in, the output dips,
and the integral action pulls it back to the set point instead of leaving a lasting error.
"""

# %%
# The example builds `PidLoopSystem` with `Kp = 2`, `Ki = 1`, `Kd = 0.1`, and the set point 1. The
# disturbance -0.5 steps in at time 10. The default blueprint shows the output and the integral of the error in one time
# series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable

DISTURBANCE_TIME = 10.0


CHANGE_TIME = 20.0


class PidLoopSystem(DynamicalSystem):
    """A work process whose output a PID controller keeps at a set point.

    The controller acts against a disturbance. The output follows the first-order process `τ y' = -y + gain u + d(t)`,
    and the controller sets `u = Kp e + Ki ∫ e dt - Kd y'` from the error `e = r(t) - y`, with the derivative taken on
    the output, so `(τ + gain Kd) y' = -y + gain (Kp e + Ki ∫ e dt) + d(t)`. The disturbance `d` steps in at time 10,
    and a coordinator moves the set point `r` by `change` at time 20. The integral action removes the error that the
    disturbance leaves under proportional control alone. The system has the output `process.y` and the integral of the
    error `process.integral`.

    Args:
        y:
            The initial output.

        tau:
            The time constant of the process.

        gain:
            The gain of the actuator.

        Kp:
            The proportional gain.

        Ki:
            The integral gain.

        Kd:
            The derivative gain.

        setpoint:
            The initial set point.

        change:
            The change of the set point at time 20.

        disturbance:
            The size of the disturbance from time 10.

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
        - Mobus 2022
        - Åström and Murray 2008
    """

    _topics = ('control', 'feedback', 'pid', 'governance', 'ode')

    def __init__(
        self,
        *,
        y: float = 0.0,
        tau: float = 1.0,
        gain: float = 1.0,
        Kp: float = 2.0,
        Ki: float = 1.0,
        Kd: float = 0.1,
        setpoint: float = 1.0,
        change: float = 0.0,
        disturbance: float = -0.5,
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
            element='process',
            label=label,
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
        self.y = y
        self.tau = tau
        self.gain = gain
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.change = change
        self.disturbance = disturbance

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'y': self.y,
            'integral': 0.0,
        }

    def _check(self) -> None:
        """Raise an error for a time constant that is not positive or a negative gain of the controller.

        Raises:
            ValidationError:
                The time constant `tau` is not positive, or a gain `Kp`, `Ki`, or `Kd` is negative, named in the
                message.
        """
        super()._check()
        if self.tau <= 0:
            error_msg = f'The tau of the system {self.label!r} must be positive, not {self.tau!r}.'
            raise ValidationError(error_msg)
        for name, value in (('Kp', self.Kp), ('Ki', self.Ki), ('Kd', self.Kd)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'tau': self.tau,
            'gain': self.gain,
            'Kp': self.Kp,
            'Ki': self.Ki,
            'Kd': self.Kd,
            'setpoint': self.setpoint,
            'change': self.change,
            'disturbance': self.disturbance,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the output `y` and of the integral of the error."""
        return {
            'y': lambda s: (
                (
                    -s.get_value('process.y')
                    + s.get_value('gain')
                    * (
                        s.get_value('Kp') * PidLoopSystem._get_error(s)
                        + s.get_value('Ki') * s.get_value('process.integral')
                    )
                    + s.get_value('disturbance') * step(s.get_value('time'), DISTURBANCE_TIME)
                )
                / (s.get_value('tau') + s.get_value('gain') * s.get_value('Kd'))
            ),
            'integral': PidLoopSystem._get_error,
        }

    @staticmethod
    def _get_error(s: SimpleNamespace) -> Expression:
        """Return the error of the controlled process.

        It is the set point after its change less the output.
        """
        return (
            s.get_value('setpoint')
            + s.get_value('change') * step(s.get_value('time'), CHANGE_TIME)
            - s.get_value('process.y')
        )


SYSTEM = 'pid_loop'

system = PidLoopSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.1, observers=[observer])

# %%
# Why the integral action matters
# -------------------------------
# Under proportional control alone, `Ki = 0`, the output should settle below the set point, at
# `gain Kp r / (1 + gain Kp) = 0.67` before the disturbance and lower after it. With the integral action the output
# should return to the set point 1 after every step.

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(trajectory.times, trajectory.get_values('process.y'), label='PID, Ki = 1')
proportional = PidLoopSystem(Ki=0.0, Kd=0.0).prepare().simulate(horizon=np.arange(401) * 0.1)
ax.plot(proportional.times, proportional.get_values('process.y'), label='P only, Ki = 0')
ax.axhline(1.0, color='black', linestyle='--', linewidth=0.8, label='set point')
ax.axhline(2 / 3, color='gray', linestyle=':', linewidth=0.8, label='P-only level 2/3')
ax.axvline(10.0, color='C3', linewidth=0.8, label='disturbance')
ax.set_xlabel('time')
ax.set_ylabel('output y')
ax.set_title('The integral action removes the steady error')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and integral action removes the error left by a disturbance,
# which proportional control keeps.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(PidLoopSystem())

for Ki, final in [(1.0, 1.0), (0.0, 0.5)]:
    checked = PidLoopSystem(Ki=Ki).prepare().simulate(horizon=_horizon(40, 0.1))
    assert np.isclose(checked.get_values('process.y')[-1], final, rtol=0, atol=1e-3)
