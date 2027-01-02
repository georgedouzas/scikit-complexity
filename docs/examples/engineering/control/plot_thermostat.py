"""
# Thermostat

The furnace warms a cold room towards the setting of the thermostat, but heat leaks outside all the time, so the room
settles a little below the setting, at the temperature where the furnace makes up for the leak.
"""

# %%
# The example builds `ThermostatSystem` with the room and the outside at 10 °C, the setting 18 °C, the leak
# 0.1 per hour, and a daily swing of 5 °C outside, and runs for two days. The default blueprint shows the room
# temperature in one time series view.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, pi

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import clip
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable

HOURS_PER_DAY = 24.0


class ThermostatSystem(DynamicalSystem):
    """A room heated by a furnace under a thermostat while heat leaks to the outside.

    The furnace adds the gap between the setting and the room temperature, at most `furnace` degrees per hour, and
    nothing when the room is warmer than the setting. The room loses `leak` of its difference to the outside temperature
    per hour, so it settles below the setting, at `(setting + leak * outside) / (1 + leak)` for a constant outside. The
    outside temperature swings by `swing` around `outside` over a day, warmest at noon. The system has the room
    temperature `room.T` in hours.

    Args:
        T:
            The initial room temperature.

        setting:
            The thermostat setting.

        furnace:
            The largest heating rate of the furnace, in degrees per hour.

        leak:
            The fraction of the difference to the outside lost per hour.

        outside:
            The mean outside temperature.

        swing:
            The amplitude of the daily swing of the outside temperature.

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
        - Meadows 2008
    """

    _topics = ('control', 'feedback', 'stocks and flows', 'ode')

    def __init__(
        self,
        *,
        T: float = 10.0,
        setting: float = 18.0,
        furnace: float = 5.0,
        leak: float = 0.1,
        outside: float = 10.0,
        swing: float = 0.0,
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
            element='room',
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
        self.T = T
        self.setting = setting
        self.furnace = furnace
        self.leak = leak
        self.outside = outside
        self.swing = swing

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'T': self.T,
        }

    def _check(self) -> None:
        """Raise an error for a negative power of the furnace, leak, or swing.

        Raises:
            ValidationError:
                The furnace, the leak, or the swing is negative, named in the message.
        """
        super()._check()
        for name, value in (('furnace', self.furnace), ('leak', self.leak), ('swing', self.swing)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'setting': self.setting,
            'furnace': self.furnace,
            'leak': self.leak,
            'outside': self.outside,
            'swing': self.swing,
        }

    def _get_equations(self) -> Equations:
        """Return the saturated heating and the leak of the temperature `T`."""
        return {
            'T': lambda s: (
                clip(s.get_value('setting') - s.get_value('room.T'), 0, s.get_value('furnace'))
                - s.get_value('leak')
                * (
                    s.get_value('room.T')
                    - s.get_value('outside')
                    - s.get_value('swing') * cos(2 * pi * (s.get_value('time') - HOURS_PER_DAY / 2) / HOURS_PER_DAY)
                )
            ),
        }


SYSTEM = 'thermostat'

system = ThermostatSystem(swing=5.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(193) * 0.25)

# %%
# The steady room temperature
# ---------------------------
# For a constant outside temperature, the room should settle at `(setting + leak outside) / (1 + leak)`, below the
# setting by a gap that grows with the leak. Runs with several leaks, without the daily swing, should end on that line.

leaks = np.linspace(0.02, 0.5, 13)
steady = [
    (ThermostatSystem(leak=leak).prepare().simulate(horizon=np.arange(289) * 0.25).get_values('room.T')[-1])
    for leak in leaks
]
grid = np.linspace(0.0, 0.5, 100)
fig, (day, theory) = plt.subplots(1, 2, figsize=(10, 4))
day.plot(trajectory.times, trajectory.get_values('room.T'), label='room')
day.axhline(18.0, color='black', linestyle='--', linewidth=0.8, label='setting')
day.set_xlabel('time (hours)')
day.set_ylabel('temperature (°C)')
day.set_title('Two days with a swinging outside temperature')
day.legend()
theory.plot(grid, (18.0 + grid * 10.0) / (1 + grid), color='black', label='(setting + leak outside) / (1 + leak)')
theory.plot(leaks, steady, 'o', label='simulation')
theory.set_xlabel('leak per hour')
theory.set_ylabel('steady room temperature (°C)')
theory.set_title('The leak sets the gap below the setting')
theory.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the leaky room settles below the setting.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(ThermostatSystem(swing=5.0))

checked = ThermostatSystem().prepare().simulate(horizon=_horizon(48, 0.25))
assert np.isclose(checked.get_values('room.T')[-1], (18 + 0.1 * 10) / 1.1, rtol=1e-4)
