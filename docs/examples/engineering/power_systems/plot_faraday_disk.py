"""
# Faraday disk charger

A motor spins up a Faraday disk until the friction balances the torque of the motor. The disk then turns at a steady
speed, but its voltage stays below that of the battery, so after a first surge the current settles at a small negative
value: the battery discharges slowly through the disk.
"""

# %%
# The example builds `FaradayDiskSystem` with the field `B = 1.5` and the motor torque `M = 4.8`, starting at
# rest, and runs for 50 time units. The default blueprint shows the current, the polarization voltage of the battery,
# and the angular speed in one time series view.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import sign
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class FaradayDiskSystem(DynamicalSystem):
    """A battery charger driven by a Faraday disk generator.

    The own current of the generator strengthens its field. A motor turns the conducting disk of radii `r1` and `r2`
    with a constant torque `M` in the field `B` of a magnet plus the field `μ N I / l` of a coil that the generated
    current flows through. With `a = B (r2^2 - r1^2) / 2` and `b = μ N (r2^2 - r1^2) / (2 l)`, the current, the
    polarization voltage of the battery, and the angular speed follow `L I' = -R1 I - U + (a + b I) ω - E(I)`,
    `C U' = I - U / R2`, and `J ω' = M - alpha sign(ω) - β r2 ω - (a + b I) I`, where the battery voltage is
    `E(I) = a0 + a1 I + a3 I^3` and the last term is the braking torque of the Lorentz force.

    The generator charges the battery only when its voltage `a ω` exceeds the open-circuit voltage `a0 = 8` of the
    battery, at `ω` above 35 for the default field. Below that speed the steady current is a small negative current,
    the battery discharges through the disk and helps the motor, and the steady speed grows linearly with the torque,
    as `(M - alpha) / (β r2)` up to the small Lorentz torque: with the defaults the current settles at -0.040 and the
    speed at 15.7. The coil acts as a negative resistance `b ω` against `R1 + a1`, so above `ω = (R1 + a1) / b`, about
    32 or a torque near 9.5 for the defaults, the steady state loses its stability and the current oscillates around
    zero, swinging between charging and discharging, while the mean braking torque `b <I²>` bends the speed below the
    linear trend. A stronger magnet charges at the default torque: `B = 4` gives a steady current of 0.013.

    The system has the current `charger.I`, the polarization voltage `charger.U`, and the angular speed `charger.omega`.

    Args:
        I:
            The initial charging current.

        U:
            The initial polarization voltage of the battery.

        omega:
            The initial angular speed of the disk.

        B:
            The field of the permanent magnet.

        M:
            The torque of the drive motor.

        N:
            The number of turns of the feedback coil.

        R1:
            The series resistance of the coil, the disk, and the battery.

        R2:
            The polarization resistance of the battery.

        L:
            The inductance of the coil.

        C:
            The polarization capacitance of the battery.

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

    _topics = ('energy', 'electromechanics', 'batteries', 'ode')

    def __init__(
        self,
        *,
        I: float = 0.0,
        U: float = 0.0,
        omega: float = 0.0,
        B: float = 1.5,
        M: float = 4.8,
        N: float = 250.0,
        R1: float = 2.3,
        R2: float = 109.0,
        L: float = 0.2,
        C: float = 0.75,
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
            element='charger',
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
        self.I = I
        self.U = U
        self.omega = omega
        self.B = B
        self.M = M
        self.N = N
        self.R1 = R1
        self.R2 = R2
        self.L = L
        self.C = C

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'I': self.I,
            'U': self.U,
            'omega': self.omega,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'B': self.B,
            'r1': 0.025,
            'r2': 0.55,
            'L': self.L,
            'C': self.C,
            'R1': self.R1,
            'R2': self.R2,
            'alpha': 0.5,
            'beta': 0.5,
            'J': 0.5,
            'mu': 0.00012566370614359174,
            'N': self.N,
            'l': 0.05,
            'M': self.M,
            'a0': 8.0,
            'a1': 0.75,
            'a3': 0.5,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the spin, the current, and the charge of the disk."""
        return {
            'I': lambda s: (
                (
                    -s.get_value('R1') * s.get_value('charger.I')
                    - s.get_value('charger.U')
                    + (
                        s.get_value('B')
                        + s.get_value('mu') * s.get_value('N') * s.get_value('charger.I') / s.get_value('l')
                    )
                    * (s.get_value('r2') ** 2 - s.get_value('r1') ** 2)
                    * s.get_value('charger.omega')
                    / 2
                    - (
                        s.get_value('a0')
                        + s.get_value('a1') * s.get_value('charger.I')
                        + s.get_value('a3') * s.get_value('charger.I') ** 3
                    )
                )
                / s.get_value('L')
            ),
            'U': lambda s: (s.get_value('charger.I') - s.get_value('charger.U') / s.get_value('R2')) / s.get_value('C'),
            'omega': lambda s: (
                (
                    s.get_value('M')
                    - s.get_value('alpha') * sign(s.get_value('charger.omega'))
                    - s.get_value('beta') * s.get_value('r2') * s.get_value('charger.omega')
                    - s.get_value('charger.I')
                    * (
                        s.get_value('B')
                        + s.get_value('mu') * s.get_value('N') * s.get_value('charger.I') / s.get_value('l')
                    )
                    * (s.get_value('r2') ** 2 - s.get_value('r1') ** 2)
                    / 2
                )
                / s.get_value('J')
            ),
        }


SYSTEM = 'faraday_disk'

system = FaradayDiskSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(501) * 0.1, observers=[observer])

# %%
# Steady states against the torque
# --------------------------------
# From rest, the speed and the current should settle on a stable steady state, where the trajectory in the plane of
# speed and current ends. Over a range of torques the steady speed should grow almost linearly with the torque, as the
# viscous friction `beta r2 omega` takes up most of it. Above a torque near 9.5 the self-excitation of the coil makes
# the current oscillate instead, which the sweep stops short of.

torques = np.linspace(3.0, 9.0, 13)
speeds = [
    FaradayDiskSystem(M=torque).prepare().simulate(horizon=np.arange(501) * 0.1).get_values('charger.omega')[-1]
    for torque in torques
]
fig, (settling, speed) = plt.subplots(1, 2, figsize=(10, 4))
settling.plot(trajectory.get_values('charger.omega'), trajectory.get_values('charger.I'))
settling.plot(
    trajectory.get_values('charger.omega')[-1],
    trajectory.get_values('charger.I')[-1],
    'o',
    color='black',
    label='steady state',
)
settling.set_xlabel('angular speed omega')
settling.set_ylabel('current I')
settling.set_title('Spin-up to a steady state')
settling.legend()
speed.plot(torques, speeds, 'o-', markersize=3)
speed.set_xlabel('motor torque M')
speed.set_ylabel('steady angular speed')
speed.set_title('The disk turns faster with more torque')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the charger settles where the drive torque balances friction
# and the braking Lorentz torque, and the disk charges the battery only above its voltage.

check_system(FaradayDiskSystem())

slow = FaradayDiskSystem().prepare().simulate(horizon=np.arange(501) * 0.1)
current, voltage, omega = (slow.get_values(f'charger.{name}')[-1] for name in ('I', 'U', 'omega'))
coupling = (1.5 + 1.2566370614359173e-4 * 250 * current / 0.05) * (0.55**2 - 0.025**2) / 2
assert abs(0.5 + 0.5 * 0.55 * omega + current * coupling - 4.8) <= 1e-4
assert abs(voltage - 109.0 * current) <= 1e-4

fast = FaradayDiskSystem(M=11.0).prepare().simulate(horizon=np.arange(2001) * 0.1)
assert abs(current - (-0.040)) <= 1e-3
assert 1.5 * (0.55**2 - 0.025**2) / 2 * omega < 8.0
assert np.ptp(fast.get_values('charger.I')[-500:]) > 1.0
