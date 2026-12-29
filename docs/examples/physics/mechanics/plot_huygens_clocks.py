"""
# Huygens clocks

Two pendulum clocks hang from supports that can move and are joined by a spring. One starts swinging and the other at
rest. The motion of the supports passes energy between them until both swing with the same amplitude in antiphase,
the sympathy of clocks that Huygens observed in 1665.
"""

# %%
# The example builds `HuygensClocksSystem` with two identical clocks, the first released from 0.2, and runs for
# 100 time units. The blueprint shows the angles of both pendulums over the whole run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, cos, oo, sign
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex import systems
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Element, Interaction
from skcomplex.types import Observable, Role


class ClockPendulumElement(Element):
    """Pendulum clock, a pendulum of angle `theta` hanging from a support.

    The support is at the horizontal position `x`. The motion comes from `ClockPendulumInteraction`, and the velocities
    are `theta'` and `x'`.

    Args:
        label:
            The label of the clock.

        theta:
            The initial angle of the pendulum.

        x:
            The initial position of the support.

        constants:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: float = 0.2,
        x: float = 0.0,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.theta = theta
        self.x = x


class ClockPendulumInteraction(LagrangianInteraction):
    """Motion of a pendulum clock on a moving support.

    The motion is the Euler-Lagrange equations with the escapement.

    The Lagrangian is `(M + m) x'² / 2 + m l x' θ' cos θ + m l² θ'² / 2 + m g l cos θ`. The Rayleigh dissipation
    `λ l sgn(|θ| - θ_c) θ'² + rho x'²` damps the support and gives the escapement `2 λ l sgn(|θ| - θ_c) θ'`, which pumps
    energy into the pendulum below the angle `θ_c` and takes it out beyond.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the clock.

        g:
            The gravitational acceleration.

        m:
            The mass of the bob.

        l:
            The length of the pendulum.

        M:
            The mass of the support.

        rho:
            The damping of the support.

        lam:
            The strength of the escapement.

        theta_c:
            The angle below which the escapement pumps energy in.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.8,
        m: Annotated[float, RealSet.open(0, oo)] = 1.0,
        l: Annotated[float, RealSet.open(0, oo)] = 1.0,
        M: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        lam: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        theta_c: Annotated[float, RealSet.open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.m = m
        self.l = l
        self.M = M
        self.rho = rho
        self.lam = lam
        self.theta_c = theta_c

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angle of the pendulum and the position of its support."""
        return [context.get_value(f'{self.target}.theta'), context.get_value(f'{self.target}.x')]

    def _get_dissipation(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Rayleigh dissipation of the escapement and of the support damping."""
        lam, l, theta_c, rho = (context.get_value(name) for name in ('lam', 'l', 'theta_c', 'rho'))
        w, v = velocities
        escapement = lam * l * sign(abs(positions[0]) - theta_c) * w**2
        return escapement + rho * v**2

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the pendulum and its support.

        Args:
            context:
                The namespace of the clock, the time `t`, and the constants.

            positions:
                The symbols of the angle and the position of the support.

            velocities:
                The symbols of the angular velocity and the velocity of the support.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        M, m, l, g = (context.get_value(name) for name in ('M', 'm', 'l', 'g'))
        theta = positions[0]
        w, v = velocities
        kinetic = (M + m) * v**2 / 2 + m * l * v * w * cos(theta) + m * l**2 * w**2 / 2
        return kinetic + m * g * l * cos(theta)


class SupportSpringInteraction(Interaction):
    """Spring of stiffness `k` between the supports of two pendulum clocks.

    The spring pulls the supports with the forces `±k (x2 - x1)`. Every clock answers with the accelerations of its
    support and its pendulum through its mass matrix `[[m l², m l cos θ], [m l cos θ, M + m]]`, so a force `Q` on the
    support gives `θ'' = -m l cos θ Q / D` and `x'' = m l² Q / D`, with the determinant `D = m l² (M + m) - (m l cos
    θ)²`. The interactions `inertia` of the clocks hold their masses `m` and `M` and their length `l`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first clock.

        second:
            The path of the second clock.

        k:
            The stiffness of the spring.

        inertia:
            The labels of the interactions that hold the masses `m` and `M` and the length `l` of the first and of
            the second clock, such as a `ClockPendulumInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        inertia: tuple[str, str] = ('first_motion', 'second_motion'),
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.k = k
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accelerations that the spring gives the supports and the pendulums of the two clocks.

        Args:
            context:
                The namespace of the two clocks, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        first, second, t = s.get_value(self.first), s.get_value(self.second), s.get_value('time')
        pull = s.get_value('k') * (second.x - first.x)
        laws = []
        holders = (s.get_value(label) for label in self.inertia)
        for clock, force, p in zip((first, second), (pull, -pull), holders, strict=True):
            coupling = p.m * p.l * cos(clock.theta)
            determinant = p.m * p.l**2 * (p.M + p.m) - coupling**2
            laws += [
                DynamicLaw(target=clock.theta.diff(t, 2), rate=-coupling * force / determinant),
                DynamicLaw(target=clock.x.diff(t, 2), rate=p.m * p.l**2 * force / determinant),
            ]
        self.laws_ = laws


class HuygensClocksSystem(systems.BaseSystem):
    """Pendulum clocks on supports joined by springs.

    The clocks synchronize through the motion of the supports.

    Every pendulum hangs from a support of mass `M` that moves horizontally with damping `rho`, and neighbouring
    supports are joined by springs of stiffness `k`. A pendulum follows `m l θ'' + f(θ) θ' + m g sin θ = -m x'' cos θ`
    and its support `(M + m) x'' + 2 rho x' + m l θ'' cos θ = m l θ'² sin θ + spring forces`. The escapement `f(θ) = 2 λ
    sgn(|θ| - θ_c)` is `-2 λ` for `|θ| < θ_c`, pumping energy in, and `2 λ` beyond, so every clock has a limit cycle.
    With `λ = 0` the clocks are plain pendulums. Two identical clocks synchronize in antiphase. The first clock starts
    at `theta`, away from the switch of the escapement at `θ_c`, and the others at rest. The system has the angles
    `clock_<i>.theta` and the support positions `clock_<i>.x`, with their velocities `clock_<i>.theta'` and
    `clock_<i>.x'`.

    Args:
        n_clocks:
            The number of clocks in the row.

        theta:
            The initial angle of the first clock. The others start at rest.

        k:
            The stiffness of the springs between neighbouring supports.

        m:
            The mass of every bob.

        l:
            The length of every pendulum.

        M:
            The mass of every support.

        g:
            The gravitational acceleration.

        rho:
            The damping of the supports.

        lam:
            The strength of the escapement.

        theta_c:
            The angle below which the escapement pumps energy in.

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
        - Huygens 1673
        - Dilão 2023
        - Dilão 2023
    """

    _topics = ('mechanics', 'ode', 'second order', 'synchronization', 'limit cycle')

    def __init__(
        self,
        *,
        n_clocks: int = 2,
        theta: float = 0.2,
        k: float = 1.0,
        m: float = 1.0,
        l: float = 1.0,
        M: float = 1.0,
        g: float = 9.8,
        rho: float = 0.1,
        lam: float = 0.1,
        theta_c: float = 0.1,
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
        self.n_clocks = n_clocks
        self.theta = theta
        self.k = k
        self.m = m
        self.l = l
        self.M = M
        self.g = g
        self.rho = rho
        self.lam = lam
        self.theta_c = theta_c

    def _build_system(self) -> systems.System:
        """Return the system of pendulum clocks on supports joined by springs."""
        clocks = [
            ClockPendulumElement(f'clock_{index}', theta=self.theta if index == 0 else 0.0)
            for index in range(self.n_clocks)
        ]
        springs = [
            SupportSpringInteraction(
                f'spring_{index}',
                first=f'clock_{index}',
                second=f'clock_{index + 1}',
                k=self.k,
                inertia=(f'motion_{index}', f'motion_{index + 1}'),
            )
            for index in range(self.n_clocks - 1)
        ]
        motions = [
            ClockPendulumInteraction(
                f'motion_{index}',
                target=f'clock_{index}',
                g=self.g,
                m=self.m,
                l=self.l,
                M=self.M,
                rho=self.rho,
                lam=self.lam,
                theta_c=self.theta_c,
            )
            for index in range(self.n_clocks)
        ]
        return systems.System(self.label, components=[*clocks, *springs, *motions])


SYSTEM = 'huygens_clocks'

angles = rrb.TimeSeriesView(
    origin='/',
    contents=['/clock_0/theta', '/clock_1/theta'],
    name='pendulum angles',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    angles,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = HuygensClocksSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=8)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(2001) * 0.05)

# %%
# Antiphase synchronization
# -------------------------
# The correlation of the two angles over a sliding window of ten time units should move from positive values, while
# the clocks swing independently, to -1, the antiphase state, where the supports stay nearly still and both amplitudes
# settle at the limit cycle of the escapement.

first, second = trajectory.get_values('clock_0.theta'), trajectory.get_values('clock_1.theta')
window = 200
starts = np.arange(0, len(first) - window, 20)
correlations = [np.corrcoef(first[i : i + window], second[i : i + window])[0, 1] for i in starts]
fig, (sync, amplitude) = plt.subplots(1, 2, figsize=(10, 4))
sync.plot(trajectory.times[starts + window // 2], correlations)
sync.axhline(-1.0, color='black', linestyle='--', linewidth=0.8, label='antiphase')
sync.set_ylim(-1.1, 1.1)
sync.set_xlabel('time')
sync.set_ylabel('correlation of the two angles')
sync.set_title('The clocks lock in antiphase')
sync.legend()
for name, label in [('clock_0.theta', 'first clock'), ('clock_1.theta', 'second clock')]:
    values = np.abs(trajectory.get_values(name))
    envelope = [values[i : i + window].max() for i in starts]
    amplitude.plot(trajectory.times[starts + window // 2], envelope, label=label)
amplitude.set_xlabel('time')
amplitude.set_ylabel('amplitude of the angle')
amplitude.set_title('Energy passes between the clocks until they match')
amplitude.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the default clocks lock in antiphase, and pendulums on
# undamped supports joined by a spring keep their total energy.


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


check_system(HuygensClocksSystem())
locked = HuygensClocksSystem().prepare().simulate(horizon=80.0)
late = locked.times >= 60.0
first, second = locked.get_values('clock_0.theta')[late], locked.get_values('clock_1.theta')[late]
assert np.corrcoef(first, second)[0, 1] < -0.95
free = _run(HuygensClocksSystem(n_clocks=2, theta=0.3, k=2.0, M=0.5, rho=0.0, lam=0.0), 10.0, 0.05)
t1, t2, x1, x2 = _series(free, 'clock_0.theta', 'clock_1.theta', 'clock_0.x', 'clock_1.x')
w1, w2, v1, v2 = _series(free, "clock_0.theta'", "clock_1.theta'", "clock_0.x'", "clock_1.x'")
kinetic = sum(0.5 * (w**2 + v**2 + 2 * v * w * np.cos(t)) + 0.25 * v**2 for t, w, v in ((t1, w1, v1), (t2, w2, v2)))
potential = -9.8 * (np.cos(t1) + np.cos(t2)) + (x2 - x1) ** 2
assert np.ptp(kinetic + potential) < 1e-6
assert np.abs(t2).max() > 0.05
