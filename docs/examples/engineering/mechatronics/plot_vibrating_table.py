"""
# Electromagnetic vibrating table

A shaker table hangs on a spring and a damper and is pulled by an electromagnet, whose coil a sinusoidal source feeds
through a resistor and a capacitor. After the switch closes, a transient of a few seconds dies out and the table
vibrates steadily at the frequency of the supply. The linearized model of Trzaska gives nearly the same response.
"""

# %%
# The example builds `VibratingTableSystem` with Trzaska's constants, `u = 0.141 sin(1.5915 t)`, `R = 1.5`,
# `L = 0.25`, `C = 0.1`, `K = 500`, `m = 10`, `B = 2`, `k1 = 0.5`, `k2 = 17`, and `alpha = 2.5`, and starts at rest.
# The default blueprint shows the current, the capacitor voltage, and the motion of the table.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, sin, tan

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class VibratingTableSystem(DynamicalSystem):
    """An electromagnetic vibrating table, a shaker driven by a sinusoidal supply.

    The supply drives it after its switch closes. The source `u = U sin(omega t)` feeds a resistor and a capacitor,
    whose voltage drives the current `i2` of the coil of an electromagnet against the back electromotive force `k1 v` of
    the table. The electromagnet pulls the table, held by a spring and a damper, with the force
    `g(i2) = k2 tan(alpha i2) / alpha`, whose slope `k2` at zero current is the one of Trzaska's linearized model. From
    rest, a transient of about 8 s dies out and the table vibrates steadily at the supply frequency, and the linearized
    model, `g(i2) = k2 i2`, gives nearly the same response since the current stays small.

    The system has the current `shaker.i2`, the capacitor voltage `shaker.uC`, the displacement `shaker.x`, and the
    velocity `shaker.v`.

    Args:
        U:
            The amplitude of the supply voltage in V.

        omega:
            The angular frequency of the supply in rad/s.

        R:
            The resistance in Ω.

        L:
            The inductance of the coil in H.

        C:
            The capacitance in F.

        K:
            The stiffness of the spring in N/m.

        m:
            The mass of the table in kg.

        B:
            The damping coefficient in Ns/m.

        k1:
            The electromechanical constant in Wb/m.

        k2:
            The mechanical-electrical constant, the slope of the force of the electromagnet at zero current.

        alpha:
            The scale of the current in the characteristic of the electromagnet in 1/A.

        linear:
            Whether the force of the electromagnet is its linearization `k2 i2`.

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
        - Trzaska 2023
    """

    _topics = ('mechatronics', 'electromagnet', 'vibration', 'forcing', 'ode')

    def __init__(
        self,
        *,
        U: float = 0.141,
        omega: float = 1.5915,
        R: float = 1.5,
        L: float = 0.25,
        C: float = 0.1,
        K: float = 500.0,
        m: float = 10.0,
        B: float = 2.0,
        k1: float = 0.5,
        k2: float = 17.0,
        alpha: float = 2.5,
        linear: bool = False,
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
            element='shaker',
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
        self.U = U
        self.omega = omega
        self.R = R
        self.L = L
        self.C = C
        self.K = K
        self.m = m
        self.B = B
        self.k1 = k1
        self.k2 = k2
        self.alpha = alpha
        self.linear = linear

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'i2': 0.0,
            'uC': 0.0,
            'x': 0.0,
            'v': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'U': self.U,
            'omega': self.omega,
            'R': self.R,
            'L': self.L,
            'C': self.C,
            'K': self.K,
            'm': self.m,
            'B': self.B,
            'k1': self.k1,
            'k2': self.k2,
            'alpha': self.alpha,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the current, the capacitor voltage, and the table motion."""
        return {
            'i2': lambda s: (s.get_value('shaker.uC') - s.get_value('k1') * s.get_value('shaker.v')) / s.get_value('L'),
            'uC': lambda s: (self._supply(s) - s.get_value('shaker.uC')) / (s.get_value('R') * s.get_value('C'))
            - s.get_value('shaker.i2') / s.get_value('C'),
            'x': lambda s: s.get_value('shaker.v'),
            'v': lambda s: (
                self._get_force(s)
                - s.get_value('K') * s.get_value('shaker.x')
                - s.get_value('B') * s.get_value('shaker.v')
            )
            / s.get_value('m'),
        }

    def _supply(self, s: SimpleNamespace) -> Expression:
        """Return `supply` from the namespace of an equation."""
        return s.get_value('U') * sin(s.get_value('omega') * s.get_value('time'))

    def _get_force(self, s: SimpleNamespace) -> Expression:
        """Return the force of the electromagnet.

        It is `k2 tan(alpha i2) / alpha`, or its linearization `k2 i2`.
        """
        force: Expression = (
            s.get_value('k2') * s.get_value('shaker.i2')
            if self.linear
            else s.get_value('k2') * tan(s.get_value('alpha') * s.get_value('shaker.i2')) / s.get_value('alpha')
        )
        return force


SYSTEM = 'vibrating_table'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = VibratingTableSystem().prepare().simulate(horizon=np.arange(251) * 0.16, observers=[observer])

# %%
# Nonlinear and linearized models
# -------------------------------
# The displacement should settle on a sinusoid after about 8 s, and the phase trajectory of the displacement against
# the current should close on an ellipse, nearly the same for the nonlinear and the linearized electromagnet.

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
for linear in (False, True):
    trajectory = VibratingTableSystem(linear=linear).prepare().simulate(horizon=np.arange(4001) * 0.01)
    times = trajectory.times
    x, current = np.ravel(trajectory.get_values('shaker.x')), np.ravel(trajectory.get_values('shaker.i2'))
    label = 'linearized' if linear else 'nonlinear'
    left.plot(times, x, label=label)
    late = times > 20
    right.plot(current[late], x[late], label=label)
left.set_xlabel('time [s]')
left.set_ylabel('displacement x [m]')
left.legend()
right.set_xlabel('current i2 [A]')
right.set_ylabel('displacement x [m]')
right.set_title('Steady phase trajectory')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the table settles on a steady vibration at the supply
# frequency, with nearly the amplitude of the linearized model.

check_system(VibratingTableSystem())

swings = []
for linear in (False, True):
    checked = VibratingTableSystem(linear=linear).prepare().simulate(horizon=np.arange(4001) * 0.01)
    times, x = checked.times, np.ravel(checked.get_values('shaker.x'))
    late = times > 20
    swing = [np.ptp(x[(times > start) & (times < start + 4)]) for start in (20, 28, 36)]
    assert np.ptp(swing) < 1e-3 * swing[0]
    rising = times[late][1:][(x[late][:-1] < 0) & (x[late][1:] >= 0)]
    assert np.isclose(np.mean(np.diff(rising)), 2 * np.pi / 1.5915, rtol=0.01)
    swings.append(swing[0])
assert np.isclose(swings[0], swings[1], rtol=0.05)
