"""
# Gyroscope in a gimbal

A torque on the axis of the inner ring barely tilts the fast rotor. Instead the gimbal turns about the fixed axis at a
steady slow rate, the precession, while the inner ring nods rapidly by a tiny angle, the nutation.
"""

# %%
# The example builds `GimballedGyroscopeSystem` with the rotor spinning at 50 in an inner ring tilted by 0.3 and a
# unit torque on the axis of the inner ring, and runs for 10 time units. The blueprint shows the angle of the outer
# ring, which falls at the steady precession rate, over the whole run.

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
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable, Period, Role


class GyroscopeElement(Element):
    """Gyroscope in a gimbal.

    A rotor in an inner ring turns in an outer ring about a fixed axis.

    The angle `alpha` of the outer ring, `beta` of the inner ring, and `gamma` of the rotor are the coordinates of
    `GyroscopeInteraction`, and their angular velocities are `alpha'`, `beta'`, and `gamma'`.

    Args:
        label:
            The label of the gyroscope.

        alpha:
            The initial angle of the outer ring.

        beta:
            The initial angle of the inner ring.

        gamma:
            The initial angle of the rotor.

        states:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        alpha: Annotated[float, Period(2 * math.pi)] = 0.0,
        beta: float = 0.3,
        gamma: Annotated[float, Period(2 * math.pi)] = 0.0,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma


class GyroscopeInteraction(LagrangianInteraction):
    """Motion of a gimballed gyroscope.

    The motion is the Euler-Lagrange equations of its kinetic energy with a torque on `beta`.

    The Lagrangian is the kinetic energy `[A2 + (A + A1) cos² β + (C + C1) sin² β] alpha'² / 2 + (A + B1) β'² / 2
    + C alpha' gamma' sin β + C gamma'² / 2`, and the torque acts on the axis of the inner ring.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the gyroscope.

        torque:
            The torque on the axis of the inner ring.

        A:
            The equatorial moment of inertia of the rotor.

        C:
            The polar moment of inertia of the rotor.

        A1:
            The first principal moment of inertia of the inner ring.

        B1:
            The second principal moment of inertia of the inner ring.

        C1:
            The third principal moment of inertia of the inner ring.

        A2:
            The moment of inertia of the outer ring about its axis.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        torque: float = 1.0,
        A: Annotated[float, RealSet.open(0, oo)] = 1.0,
        C: Annotated[float, RealSet.open(0, oo)] = 2.0,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        B1: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        C1: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.torque = torque
        self.A = A
        self.C = C
        self.A1 = A1
        self.B1 = B1
        self.C1 = C1
        self.A2 = A2

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angles of the outer ring, the inner ring, and the rotor."""
        return [context.get_value(f'{self.target}.{name}') for name in ('alpha', 'beta', 'gamma')]

    def _get_forces(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> list[Expression]:
        """Return the generalized forces.

        The torque acts on the inner ring and none on the outer ring and the rotor.
        """
        return [0, context.get_value('torque'), 0]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the kinetic energy of the rings and the rotor.

        Args:
            context:
                The namespace of the gyroscope, the time `t`, and the constants.

            positions:
                The symbols of the angles.

            velocities:
                The symbols of the angular velocities.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        A, C, A1, B1, C1, A2 = (context.get_value(name) for name in ('A', 'C', 'A1', 'B1', 'C1', 'A2'))
        beta = positions[1]
        da, db, dc = velocities
        outer = A2 + (A + A1) * cos(beta) ** 2 + (C + C1) * sin(beta) ** 2
        return outer * da**2 / 2 + (A + B1) * db**2 / 2 + C * da * dc * sin(beta) + C * dc**2 / 2


class GimballedGyroscopeSystem(BaseSystem):
    """A gyroscope in a gimbal.

    A rotor in an inner ring turns in an outer ring about a fixed axis.

    The outer ring turns by `alpha` about the fixed axis, the inner ring by `beta` in the outer ring, and the rotor
    spins by `gamma` in the inner ring. The equations are the Lagrange equations of the kinetic energy `[A2 + (A + A1)
    cos² beta + (C + C1) sin² beta] alpha'² / 2 + (A + B1) beta'² / 2 + C alpha' gamma' sin beta + C gamma'² / 2`, with
    a torque on the axis of the inner ring, which makes the fast rotor precess about the fixed axis. The momenta
    conjugate to `alpha` and `gamma` are conserved. The system has the angles `gyroscope.alpha`, `gyroscope.beta`, and
    `gyroscope.gamma`, and their angular velocities, such as `gyroscope.gamma'`.

    Args:
        spin:
            The initial angular velocity of the rotor in the inner ring.

        beta:
            The initial angle of the inner ring.

        A:
            The equatorial moment of inertia of the rotor.

        C:
            The polar moment of inertia of the rotor.

        A1:
            The first principal moment of inertia of the inner ring.

        B1:
            The second principal moment of inertia of the inner ring.

        C1:
            The third principal moment of inertia of the inner ring.

        A2:
            The moment of inertia of the outer ring about its axis.

        torque:
            The torque on the axis of the inner ring.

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

    _topics = ('mechanics', 'ode', 'second order', 'rotation', 'gyroscope', 'lagrangian')

    def __init__(
        self,
        *,
        spin: float = 50.0,
        beta: float = 0.3,
        A: float = 1.0,
        C: float = 2.0,
        A1: float = 0.5,
        B1: float = 0.5,
        C1: float = 0.5,
        A2: float = 1.0,
        torque: float = 1.0,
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
        self.spin = spin
        self.beta = beta
        self.A = A
        self.C = C
        self.A1 = A1
        self.B1 = B1
        self.C1 = C1
        self.A2 = A2
        self.torque = torque

    def _build_system(self) -> System:
        """Return the system of a gyroscope in a gimbal, its rotor spinning."""
        gyroscope = GyroscopeElement('gyroscope', beta=self.beta, states={"gamma'": self.spin})
        motion = GyroscopeInteraction(
            'motion',
            target='gyroscope',
            torque=self.torque,
            A=self.A,
            C=self.C,
            A1=self.A1,
            B1=self.B1,
            C1=self.C1,
            A2=self.A2,
        )
        return System(self.label, components=[gyroscope, motion])


SYSTEM = 'gimballed_gyroscope'

precession = rrb.TimeSeriesView(
    origin='/gyroscope/alpha',
    name='angle of the outer ring',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    precession,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = GimballedGyroscopeSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.01, observers=[observer])

# %%
# Precession and nutation
# -----------------------
# Balancing the torque with the gyroscopic torque gives the mean precession rate `-torque / (C spin cos beta)`, which
# shrinks as the rotor spins faster. The rate itself nutates fast between zero and twice its mean, so it must be
# averaged over the run, not read at a few instants.

early = trajectory.times <= 0.5
spins = np.array([25.0, 50.0, 100.0, 200.0])
rates = [
    GimballedGyroscopeSystem(spin=spin)
    .prepare()
    .simulate(horizon=np.arange(1001) * 0.01)
    .get_values('gyroscope.alpha')[-1]
    / 10
    for spin in spins
]
grid = np.linspace(20.0, 220.0, 100)
fig, (nutation, law) = plt.subplots(1, 2, figsize=(10, 4))
nutation.plot(
    trajectory.times[early],
    trajectory.get_values("gyroscope.alpha'")[early],
    label="precession rate alpha'",
)
nutation.axhline(-1 / (2 * 50 * np.cos(0.3)), color='black', linestyle='--', label='mean rate')
nutation.set_xlabel('time')
nutation.set_ylabel("alpha'")
nutation.set_title('Nutation around the mean precession')
nutation.legend()
law.loglog(spins, -np.array(rates), 'o', label='trajectory')
law.loglog(grid, 1 / (2 * grid * np.cos(0.3)), color='black', label='torque / (C spin cos beta)')
law.set_xlabel('spin of the rotor')
law.set_ylabel('mean precession rate')
law.set_title('Faster rotors precess more slowly')
law.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the mean precession rate is `-torque / (C spin cos
# beta)`, and the gyroscope keeps the momenta of its outer ring and its rotor.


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


check_system(GimballedGyroscopeSystem())
for spin in (25.0, 50.0, 100.0):
    mean_rate = _run(GimballedGyroscopeSystem(spin=spin), 10.0, 0.01).get_values('gyroscope.alpha')[-1] / 10.0
    assert math.isclose(mean_rate, -1.0 / (2.0 * spin * np.cos(0.3)), rel_tol=0.01)
names = ('gyroscope.beta', "gyroscope.alpha'", "gyroscope.gamma'")
beta, d_alpha, d_gamma = _series(_run(GimballedGyroscopeSystem(), 5.0, 0.05), *names)
inertia = 1.0 + 1.5 * np.cos(beta) ** 2 + 2.5 * np.sin(beta) ** 2
assert np.ptp(inertia * d_alpha + 2.0 * d_gamma * np.sin(beta)) < 1e-6
assert np.ptp(2.0 * (d_alpha * np.sin(beta) + d_gamma)) < 1e-6
assert np.abs(d_alpha).max() > 0.005
assert np.ptp(beta) < 0.01
