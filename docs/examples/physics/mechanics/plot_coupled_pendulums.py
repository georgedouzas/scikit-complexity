"""
# Coupled pendulums

Two identical pendulums joined by a weak spring pass their energy back and forth: the one set swinging slowly comes to
rest while the other takes over, and then the motion flows back, in beats at the difference of the normal frequencies.
"""

# %%
# The left pendulum starts at 0.2 radians and the right one at rest, with the spring `k = 0.5`. The blueprint shows the
# two angles as time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import cos, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import PendulumSwingInteraction
from skcomplex import systems
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable, Role


class PendulumSpringInteraction(Interaction):
    """Spring between the bobs of two pendulums.

    The spring stretches with the horizontal distance of the bobs.

    The spring of stiffness `k` has the energy `k (l2 sin θ2 - l1 sin θ1)² / 2`. Its torque on every pendulum divides by
    the moment of inertia `m l²` of that pendulum, whose mass and length the interactions `inertia` hold, such as
    the swings of the pendulums, so the first follows `θ1'' = k (l2 sin θ2 - l1 sin θ1) cos θ1 / (m1
    l1)` and the second `θ2'' = -k (l2 sin θ2 - l1 sin θ1) cos θ2 / (m2 l2)`, besides their own swing.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first pendulum, with the angle `theta`.

        second:
            The path of the second pendulum.

        k:
            The stiffness of the spring.

        inertia:
            The labels of the interactions that hold the `mass` and the `length` of the first and of the second
            pendulum, such as a `PendulumSwingInteraction`.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        inertia: tuple[str, str] = ('first_swing', 'second_swing'),
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.k = k
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the angular accelerations that the spring gives the two pendulums.

        Args:
            context:
                The namespace of the two pendulums, the time `t`, and the stiffness.
        """
        super()._prepare(context)
        first, second, t = context.first, context.second, context.t
        one, two = (getattr(context, label) for label in self.inertia)
        stretch = two.length * sin(second.theta) - one.length * sin(first.theta)
        self.laws_ = [
            DynamicLaw(
                target=first.theta.diff(t, 2),
                rate=context.k * stretch * one.length * cos(first.theta) / (one.mass * one.length**2),
            ),
            DynamicLaw(
                target=second.theta.diff(t, 2),
                rate=-context.k * stretch * two.length * cos(second.theta) / (two.mass * two.length**2),
            ),
        ]


class CoupledPendulumsSystem(systems.BaseSystem):
    """Two pendulums whose bobs are joined by a spring.

    The pendulums pass their energy back and forth.

    The spring stretches with the horizontal distance `l2 sin θ2 - l1 sin θ1` of the bobs and adds the torque `k l1 (l2
    sin θ2 - l1 sin θ1) cos θ1` to the first pendulum and the opposite one to the second. Identical pendulums have the
    normal modes `sqrt(g / l)` in phase and `sqrt(g / l + 2 k / m)` in antiphase. The system has the pendulums `left`
    and `right`, their angles `left.theta` and `right.theta`, and their angular velocities `left.theta'` and
    `right.theta'`. The swings `left_swing` and `right_swing` hold the masses and the lengths of the pendulums.

    Args:
        theta1:
            The initial angle of the first pendulum.

        theta2:
            The initial angle of the second pendulum.

        k:
            The stiffness of the spring.

        m1:
            The mass of the first bob.

        m2:
            The mass of the second bob.

        l1:
            The length of the first pendulum.

        l2:
            The length of the second pendulum.

        g:
            The gravitational acceleration.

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

    _topics = ('mechanics', 'ode', 'second order', 'oscillation', 'normal modes')

    def __init__(
        self,
        *,
        theta1: float = 0.2,
        theta2: float = 0.0,
        k: float = 0.5,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        g: float = 9.81,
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
        self.theta1 = theta1
        self.theta2 = theta2
        self.k = k
        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2
        self.g = g

    def _build_system(self) -> systems.System:
        """Return the system of two pendulums whose bobs are joined by a spring."""
        return systems.System(
            self.label,
            elements=[
                Element('left', values={'theta': self.theta1}),
                Element('right', values={'theta': self.theta2}),
            ],
            interactions=[
                PendulumSpringInteraction(
                    'spring',
                    first='left',
                    second='right',
                    k=self.k,
                    inertia=('left_swing', 'right_swing'),
                ),
                PendulumSwingInteraction('left_swing', target='left', mass=self.m1, length=self.l1, g=self.g),
                PendulumSwingInteraction('right_swing', target='right', mass=self.m2, length=self.l2, g=self.g),
            ],
        )


SYSTEM = 'coupled_pendulums'


blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/', contents=['+ /left/theta', '+ /right/theta'], name='angles'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = CoupledPendulumsSystem(theta1=0.2, theta2=0.0, k=0.5)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
trajectory = system.prepare().simulate(observers=[observer], horizon=50)

# %%
# Normal modes and beats
# ----------------------
# For small swings the in-phase mode has the frequency `ω1 = sqrt(g / l)`, which does not stretch the spring, and the
# anti-phase mode `ω2 = sqrt(g / l + 2 k / m)`. Starting one pendulum alone excites both equally, so the left
# displacement should follow `θ0 cos((ω2 - ω1) t / 2) cos((ω1 + ω2) t / 2)`, whose envelope, dashed, beats with the
# period `2π / (ω2 - ω1)`.

times = np.asarray(trajectory.times)
left = np.sin(np.ravel(trajectory.get_values('left.theta')))
right = np.sin(np.ravel(trajectory.get_values('right.theta')))
slow, fast = np.sqrt(9.81), np.sqrt(9.81 + 2 * 0.5)
envelope = 0.2 * np.abs(np.cos((fast - slow) * times / 2))
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(times, left, linewidth=1, label='left')
ax.plot(times, right, linewidth=1, label='right')
ax.plot(times, envelope, '--', color='black', label='beat envelope of the left pendulum')
ax.plot(times, -envelope, '--', color='black')
ax.set_xlabel('time')
ax.set_ylabel('horizontal displacement')
ax.set_title('Energy passes back and forth between the pendulums')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and identical pendulums started in antiphase oscillate
# at `sqrt(g / l + 2 k / m)`.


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


def _upward_crossings(times, values):
    """Return the interpolated times where a series crosses zero upwards."""
    times = np.asarray(times)
    index = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    fraction = -values[index] / (values[index + 1] - values[index])
    return times[index] + fraction * (times[index + 1] - times[index])


check_system(CoupledPendulumsSystem(theta1=0.2, theta2=0.0, k=0.5))
antiphase = _run(CoupledPendulumsSystem(theta1=0.01, theta2=-0.01, k=0.5), 20.0, 0.05)
left, right = (np.sin(angle) for angle in _series(antiphase, 'left.theta', 'right.theta'))
crossings = _upward_crossings(antiphase.times, left)
assert np.allclose(left, -right, atol=1e-9)
assert math.isclose(np.diff(crossings).mean(), 2 * math.pi / math.sqrt(9.81 + 1.0), rel_tol=1e-4)
