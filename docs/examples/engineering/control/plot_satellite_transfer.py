"""
# Satellite orbit transfer

Pushing only along the radius, a bang-bang controller raises the energy of a satellite while keeping its angular
momentum: the orbit swells from a tight ellipse to a wide one with the same angular momentum, and the controller stops
once the target energy is reached.
"""

# %%
# The example builds `SatelliteTransferSystem` at the periapsis of the orbit with energy -0.7 and angular momentum
# 0.7, with the thrust 0.1 and the target energy -0.2, and is integrated with RK4 for 20 time units. The blueprint shows
# the distance from the planet and the effective energy in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable

SATELLITE_TRANSFER_SOLVER = RungeKuttaSolver(dt=0.005)


def _get_energy_of_satellite(s: SimpleNamespace) -> Expression:
    """Return the total effective energy of the satellite of the system, with the momentum of the equations."""
    satellite, momentum = s.satellite, s.equations.Lz
    return satellite.s.diff(s.t) ** 2 / 2 + momentum**2 / (2 * satellite.s**2) - 1 / satellite.s


class SatelliteTransferSystem(DynamicalSystem):
    """A satellite moved between Kepler orbits by radial thrust.

    The orbits have equal angular momentum. In normalised polar coordinates the satellite follows
    `s'' = L_z^2 / s^3 - 1 / s^2 - ε sigma` and `θ' = L_z / s^2`. Radial thrust keeps the angular momentum and changes
    the effective energy `H = s'^2 / 2 + L_z^2 / (2 s^2) - 1 / s` at the rate `-ε sigma s'`, so the controller pushes
    inwards, `sigma = 1`, while the satellite falls and outwards, `sigma = -1`, while it rises, until `H` reaches the
    final energy. From the periapsis of the orbit with `H = -0.7`, the transfer to `H = -0.2` takes about 9.81.

    The system has the distance `satellite.s`, the radial velocity `satellite.s'`, the angle `satellite.theta`, and
    the observable `energy`.

    Args:
        s:
            The initial distance to the planet.

        velocity:
            The initial radial velocity.

        theta:
            The initial angle.

        Lz:
            The angular momentum.

        epsilon:
            The thrust.

        H_final:
            The effective energy of the final orbit.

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
        - Dilão et al. 2022
        - Dilão 2023
    """

    _topics = ('control', 'orbits', 'celestial mechanics', 'ode')
    _observables = (Observable('energy', _get_energy_of_satellite),)

    def __init__(
        self,
        *,
        s: float = 0.314,
        velocity: float = 0.0,
        theta: float = 0.0,
        Lz: float = 0.7,
        epsilon: float = 0.1,
        H_final: float = -0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SATELLITE_TRANSFER_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='satellite',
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
        self.s = s
        self.velocity = velocity
        self.theta = theta
        self.Lz = Lz
        self.epsilon = epsilon
        self.H_final = H_final

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            's': self.s,
            "s'": self.velocity,
            'theta': self.theta,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the distance."""
        return {
            's': RealSet.open(0, oo),
        }

    def _check(self) -> None:
        """Raise an error for a momentum that is not positive or a negative thrust.

        Raises:
            ValidationError:
                The angular momentum `Lz` is not positive, or the thrust `epsilon` is negative, named in the message.
        """
        super()._check()
        if self.Lz <= 0:
            error_msg = f'The Lz of the system {self.label!r} must be positive, not {self.Lz!r}.'
            raise ValidationError(error_msg)
        if self.epsilon < 0:
            error_msg = f'The epsilon of the system {self.label!r} must not be negative, not {self.epsilon!r}.'
            raise ValidationError(error_msg)

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'Lz': self.Lz,
            'epsilon': self.epsilon,
            'H_final': self.H_final,
        }

    def _get_equations(self) -> Equations:
        """Return the radial rate under thrust and the rate of the angle."""
        return {
            "s''": lambda s: (
                s.get_value('Lz') ** 2 / s.get_value('satellite.s') ** 3
                - 1 / s.get_value('satellite.s') ** 2
                - s.get_value('epsilon') * SatelliteTransferSystem._get_thrust_direction(s)
            ),
            'theta': lambda s: s.get_value('Lz') / s.get_value('satellite.s') ** 2,
        }

    @staticmethod
    def _get_satellite_energy(s: SimpleNamespace) -> Expression:
        """Return the total effective energy of the satellite.

        It is `s'^2 / 2 + L_z^2 / (2 s^2) - 1 / s`.
        """
        return (
            s.get_value('satellite.s', order=1) ** 2 / 2
            + s.get_value('Lz') ** 2 / (2 * s.get_value('satellite.s') ** 2)
            - 1 / s.get_value('satellite.s')
        )

    @staticmethod
    def _get_thrust_direction(s: SimpleNamespace) -> Expression:
        """Return the thrust `sigma`.

        It points inwards while the satellite falls, outwards while it rises, to the end energy.
        """
        return where(
            SatelliteTransferSystem._get_satellite_energy(s) < s.get_value('H_final'),
            where(s.get_value('satellite.s', order=1) < 0, 1, -1),
            0,
        )


SYSTEM = 'satellite_transfer'

transfer = rrb.TimeSeriesView(
    origin='/',
    contents=['/satellite/s', '/energy'],
    name='distance and energy',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    transfer,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SatelliteTransferSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = (
    system.set_params(solver=RungeKuttaSolver(dt=0.005))
    .prepare()
    .simulate(horizon=np.arange(401) * 0.05, observers=[observer])
)

# %%
# From one Kepler orbit to another
# --------------------------------
# The energy should rise from -0.7 to the target -0.2 in about 9.81 time units and then stay constant, as the thrust
# switches off. In the plane, the satellite should leave the inner ellipse and settle on the outer one, both with the
# angular momentum 0.7.

s, theta = trajectory.get_values('satellite.s'), trajectory.get_values('satellite.theta')
energy = trajectory.get_values('energy')
fig, (orbit, rise) = plt.subplots(1, 2, figsize=(10, 4.5))
orbit.plot(s * np.cos(theta), s * np.sin(theta), label='satellite')
orbit.plot(0.0, 0.0, 'o', color='black', label='planet')
orbit.set_aspect('equal')
orbit.set_xlabel('x')
orbit.set_ylabel('y')
orbit.set_title('Transfer to a wider orbit')
orbit.legend()
rise.plot(trajectory.times, energy, label='effective energy H')
rise.axhline(-0.2, color='black', linestyle='--', linewidth=0.8, label='target -0.2')
rise.axvline(9.81, color='gray', linestyle=':', label='expected transfer time 9.81')
rise.set_xlabel('time')
rise.set_ylabel('energy')
rise.set_title('The energy rises to the target and stays')
rise.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the transfer from the periapsis reaches the final energy
# after about 9.81.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(SatelliteTransferSystem())

checked = SatelliteTransferSystem(solver=RungeKuttaSolver(dt=0.005)).prepare().simulate(horizon=_horizon(15, 0.05))
energy = checked.get_values('energy')
assert np.isclose(energy[0], -0.7, rtol=0, atol=1e-3)
assert np.isclose(checked.times[np.argmax(energy >= -0.2)], 9.81, rtol=0, atol=0.1)
assert np.isclose(energy[-1], -0.2, rtol=0, atol=1e-3)
