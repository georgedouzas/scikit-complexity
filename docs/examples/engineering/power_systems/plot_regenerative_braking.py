"""
# Regenerative braking

A Faraday disk on the wheel turns the motion of the car into a current that charges a supercapacitor and brakes the
car. The current is strongest at first and fades as the car slows and the capacitor charges, until the capacitor
starts to push current back.
"""

# %%
# The example builds `RegenerativeBrakingSystem` for a car of 1000 kg at 20 m/s and a supercapacitor of 680 F, and runs
# for one minute. The blueprint shows the speed and the capacitor voltage in one time series view, leaving out the
# current, which is a hundred times larger.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import sign
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class RegenerativeBrakingSystem(DynamicalSystem):
    """A car braked by a Faraday disk generator on its wheel.

    The generator charges a supercapacitor.

    The disk generates the voltage `A v`, with the structural constant `A = |B| R^2 / (2 r_w)` of the disk and the
    wheel, and drives the current through an inductor and a resistor into a supercapacitor, `L I' = A v - R I - V_s` and
    `C V_s' = I`. The current brakes the car with the force `A I`, together with dry and viscous friction, `m v' = -A I
    - alpha sign(v) - β v`, so the kinetic energy of the car ends up in the capacitor and in the losses. The system has
    the speed `car.v`, the current `car.I`, and the capacitor voltage `car.Vs`.

    Args:
        v:
            The initial speed of the car.

        m:
            The mass of the car.

        A:
            The structural constant of the generator, the voltage per unit speed.

        L:
            The inductance of the charging circuit.

        R:
            The resistance of the charging circuit.

        C:
            The capacitance of the supercapacitor.

        alpha:
            The dry friction force.

        beta:
            The viscous friction coefficient.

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

    _topics = ('energy', 'electromechanics', 'vehicles', 'ode')

    def __init__(
        self,
        *,
        v: float = 20.0,
        m: float = 1000.0,
        A: float = 1.2,
        L: float = 0.01,
        R: float = 0.05,
        C: float = 680.0,
        alpha: float = 50.0,
        beta: float = 5.0,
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
            element='car',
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
        self.v = v
        self.m = m
        self.A = A
        self.L = L
        self.R = R
        self.C = C
        self.alpha = alpha
        self.beta = beta

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'v': self.v,
            'I': 0.0,
            'Vs': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'm': self.m,
            'A': self.A,
            'L': self.L,
            'R': self.R,
            'C': self.C,
            'alpha': self.alpha,
            'beta': self.beta,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the speed, the current, and the charge of the car."""
        return {
            'v': lambda s: (
                -(
                    s.get_value('A') * s.get_value('car.I')
                    + s.get_value('alpha') * sign(s.get_value('car.v'))
                    + s.get_value('beta') * s.get_value('car.v')
                )
                / s.get_value('m')
            ),
            'I': lambda s: (
                s.get_value('A') * s.get_value('car.v')
                - s.get_value('R') * s.get_value('car.I')
                - s.get_value('car.Vs')
            )
            / s.get_value('L'),
            'Vs': lambda s: s.get_value('car.I') / s.get_value('C'),
        }


SYSTEM = 'regenerative_braking'

braking = rrb.TimeSeriesView(
    origin='/',
    contents=['/car/v', '/car/Vs'],
    name='speed and capacitor voltage',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    braking,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = RegenerativeBrakingSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(121) * 0.5, observers=[observer])

# %%
# Where the kinetic energy goes
# -----------------------------
# The kinetic energy `m v^2 / 2` of the car should fall while the energy `C V_s^2 / 2` of the capacitor rises. Their
# sum falls too, by the energy lost in the resistor and to friction, and the share of the lost kinetic energy that the
# capacitor holds should reach its maximum when the current changes sign.

m, C = 1000.0, 680.0
kinetic = m * trajectory.get_values('car.v') ** 2 / 2
stored = C * trajectory.get_values('car.Vs') ** 2 / 2
recovered = np.divide(stored, kinetic[0] - kinetic, out=np.zeros_like(stored), where=kinetic[0] > kinetic)
fig, (energies, share) = plt.subplots(1, 2, figsize=(10, 4))
energies.plot(trajectory.times, kinetic / 1e3, label='kinetic energy of the car')
energies.plot(trajectory.times, stored / 1e3, label='energy in the capacitor')
energies.set_xlabel('time (s)')
energies.set_ylabel('energy (kJ)')
energies.set_title('Kinetic energy moves into the capacitor')
energies.legend()
share.plot(trajectory.times, recovered)
share.axvline(
    trajectory.times[np.argmax(trajectory.get_values('car.I') < 0)],
    color='black',
    linestyle='--',
    label='current reverses',
)
share.set_xlabel('time (s)')
share.set_ylabel('stored / kinetic energy lost')
share.set_title('Share of the braking energy recovered')
share.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and braking charges the capacitor, slows the car, and never
# creates energy.

check_system(RegenerativeBrakingSystem())

run = RegenerativeBrakingSystem().prepare().simulate(horizon=np.arange(61) * 0.5)
speed, current, voltage = run.get_values('car.v'), run.get_values('car.I'), run.get_values('car.Vs')
energy = 1000.0 * speed**2 / 2 + 680.0 * voltage**2 / 2 + 0.01 * current**2 / 2
assert np.all(np.diff(energy) < 1e-6)
assert speed[-1] < speed[0] / 2
assert voltage[-1] > 5.0
