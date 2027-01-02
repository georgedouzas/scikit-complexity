"""
# Pendulum swing-up

Pushing the pivot back and forth in time with the swing, the controller pumps energy into a hanging pendulum. Each
swing goes higher than the last until the pendulum reaches its inverted position, with the energy of the upright
pendulum.
"""

# %%
# The example builds `PendulumSwingUpSystem` with the pendulum hanging at rest, the natural frequency
# `omega = 1.565`, and the largest pivot acceleration `mu = 0.1`, and is integrated with RK4 for 100 time units. The
# default blueprint shows the angle and the pivot position with their rates in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, sin

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import sign
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable

PENDULUM_SWING_UP_SOLVER = RungeKuttaSolver(dt=0.01)


class PendulumSwingUpSystem(DynamicalSystem):
    """A pendulum swung up to its inverted position.

    A bang-bang acceleration of its pivot swings it up. The pivot of an acrobat's pendulum moves horizontally with
    acceleration `f'' = u`, so the pendulum follows `θ'' + ω^2 sin θ + u cos θ = 0`. The control
    `u = -μ sign(θ' cos θ) sign(E_s - E)` pumps the energy `E = θ'^2 / 2 - ω^2 cos θ` towards `E_s = ω^2`, the energy of
    the inverted position, from below or from above. The system has the angle `pendulum.theta`, the position of the
    pivot `pendulum.f`, and their velocities.

    Args:
        theta:
            The initial angle from the hanging position.

        omega0:
            The initial angular velocity.

        omega:
            The natural frequency `sqrt(g / l)`, by default for `g = 9.8` and `l = 4`.

        mu:
            The size of the acceleration of the pivot.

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
        - Åström and Furuta 2000
        - Dilão 2023
    """

    _topics = ('control', 'bang-bang', 'pendulum', 'energy', 'ode')

    def __init__(
        self,
        *,
        theta: float = 0.0,
        omega0: float = 0.5,
        omega: float = 1.5652475842498528,
        mu: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = PENDULUM_SWING_UP_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='pendulum',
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
        self.theta = theta
        self.omega0 = omega0
        self.omega = omega
        self.mu = mu

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'theta': self.theta,
            "theta'": self.omega0,
            'f': 0.0,
            "f'": 0.0,
        }

    def _check(self) -> None:
        """Raise an error for a frequency that is not positive or a negative bound of the control.

        Raises:
            ValidationError:
                The frequency `omega` is not positive, or the bound `mu` is negative, named in the message.
        """
        super()._check()
        if self.omega <= 0:
            error_msg = f'The omega of the system {self.label!r} must be positive, not {self.omega!r}.'
            raise ValidationError(error_msg)
        if self.mu < 0:
            error_msg = f'The mu of the system {self.label!r} must not be negative, not {self.mu!r}.'
            raise ValidationError(error_msg)

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'omega': self.omega,
            'mu': self.mu,
        }

    def _get_equations(self) -> Equations:
        """Return the controlled rate of the angle and the rate of the control integral."""
        return {
            "theta''": lambda s: (
                -(s.get_value('omega') ** 2) * sin(s.get_value('pendulum.theta'))
                - PendulumSwingUpSystem._swing_up_control(s) * cos(s.get_value('pendulum.theta'))
            ),
            "f''": PendulumSwingUpSystem._swing_up_control,
        }

    @staticmethod
    def _get_pendulum_energy(s: SimpleNamespace) -> Expression:
        """Return the energy per unit inertia of the pendulum, `θ'^2 / 2 - ω^2 cos θ`."""
        return s.get_value('pendulum.theta', order=1) ** 2 / 2 - s.get_value('omega') ** 2 * cos(
            s.get_value('pendulum.theta'),
        )

    @staticmethod
    def _swing_up_control(s: SimpleNamespace) -> Expression:
        """Return the bang-bang control of the energy of the pendulum.

        It is `u = -μ sign(θ' cos θ) sign(E_s - E)`.
        """
        gap = s.get_value('omega') ** 2 - PendulumSwingUpSystem._get_pendulum_energy(s)
        return (
            -s.get_value('mu')
            * sign(s.get_value('pendulum.theta', order=1) * cos(s.get_value('pendulum.theta')))
            * sign(gap)
        )


SYSTEM = 'pendulum_swing_up'

system = PendulumSwingUpSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = (
    system.set_params(solver=RungeKuttaSolver(dt=0.01))
    .prepare()
    .simulate(horizon=np.arange(1001) * 0.1, observers=[observer])
)

# %%
# Energy pumping
# --------------
# The control law always pushes the energy `E = theta'^2 / 2 - omega^2 cos(theta)` towards `E_s = omega^2`, the energy
# of the inverted pendulum, so `E` should rise in steps from near `-omega^2`, the pendulum hanging almost at rest, to
# `omega^2` and stay there, while the swings in the phase plane grow until they reach the separatrix through the
# inverted position.

omega = 1.5652475842498528
theta, rate = trajectory.get_values('pendulum.theta'), trajectory.get_values("pendulum.theta'")
energy = rate**2 / 2 - omega**2 * np.cos(theta)
fig, (pumping, phase) = plt.subplots(1, 2, figsize=(10, 4))
pumping.plot(trajectory.times, energy)
pumping.axhline(omega**2, color='black', linestyle='--', linewidth=0.8, label='inverted position')
pumping.axhline(-(omega**2), color='gray', linestyle=':', linewidth=0.8, label='hanging at rest')
pumping.set_xlabel('time')
pumping.set_ylabel('energy E')
pumping.set_title('The controller pumps the energy up')
pumping.legend()
grid = np.linspace(-np.pi, np.pi, 300)
phase.plot(np.angle(np.exp(1j * theta)), rate, '.', markersize=1)
for side in (-1, 1):
    phase.plot(grid, side * 2 * omega * np.cos(grid / 2), color='black', linewidth=0.8)
phase.set_xlabel('angle theta (wrapped)')
phase.set_ylabel("angular velocity theta'")
phase.set_title('Swings grow to the separatrix')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the energy control brings the pendulum to its inverted
# position.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(PendulumSwingUpSystem())

checked = PendulumSwingUpSystem(solver=RungeKuttaSolver(dt=0.01)).prepare().simulate(horizon=_horizon(100, 0.1))
theta, omega = checked.get_values('pendulum.theta')[-100:], checked.get_values("pendulum.theta'")[-100:]
np.testing.assert_allclose(np.cos(theta), np.full(100, -1.0), rtol=0, atol=0.01)
assert np.abs(omega[-10:]).max() < 0.01
