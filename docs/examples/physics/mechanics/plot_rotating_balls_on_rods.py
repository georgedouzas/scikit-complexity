"""
# Rotating balls on rods

Two balls turning about a vertical axis spin up when they are pulled closer to it, like a skater drawing in the arms:
their angular momentum is conserved, so halving the distance quadruples the angular velocity.
"""

# %%
# The balls turn at 1 radian per unit time at distance 1 from the axis, and a schedule moves them to distance 0.5 at
# `t = 5`. The default blueprint shows the angles, which lie in `[0, 2π)`: the teeth of the sawtooth become four times
# narrower when the balls are pulled in.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period, Role


class RotatingBallElement(Element):
    """Ball of mass `m` on a rod at the distance `r` from the joint.

    The rod turns about a vertical axis by the angle `theta`.

    The rod is fixed at the angle `beta` to the axis, so the ball is at the distance `r sin β` from it, and `H` is its
    angular momentum about the axis.

    Args:
        label:
            The label of the ball.

        theta:
            The initial angle about the axis.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[float, Period(2 * math.pi)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.theta = theta


class RotationInteraction(Interaction):
    """Rotation of a ball about an axis at the rate fixed by its angular momentum.

    The angle `theta` of the target follows `theta' = H / (m r² sin² β)`, with the angular momentum `H`, the mass `m`,
    the distance `r` from the joint, and the angle `β` of the rod.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the ball.

        m:
            The mass of the ball.

        r:
            The distance of the ball from the joint of the rod.

        beta:
            The angle of the rod to the axis, in radians.

        H:
            The angular momentum of the ball about the axis.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        m: Annotated[float, RealSet.open(0, oo)] = 1.0,
        r: Annotated[float, RealSet.open(0, oo)] = 1.0,
        beta: Annotated[float, RealSet.open(0, oo)] = math.pi / 2,
        H: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.r = r
        self.beta = beta
        self.H = H

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the angle of the ball.

        Args:
            context:
                The namespace of the ball, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.theta').diff(s.get_value('time')),
                rate=s.get_value('H') / (s.get_value('m') * s.get_value('r') ** 2 * sin(s.get_value('beta')) ** 2),
            ),
        ]


class RotatingBallsOnRodsSystem(BaseSystem):
    """Two balls on rods that turn about a vertical axis.

    The balls conserve their angular momentum.

    Each ball sits at the distance `r` along a rod fixed at the angle `β` to the axis, so its distance from the axis is
    `r sin β`. Its angular momentum `H = m ω r² sin² β` is fixed by the initial angular velocity, and the balls turn at
    `θ' = H / (m r² sin² β)`, so changing `r` during a run changes the angular velocity by `1 / r²`. The system has the
    angles `right.theta` and `left.theta` of the two balls.

    Args:
        omega:
            The initial angular velocity.

        r:
            The distance of the balls from the joint of the rods.

        beta:
            The angle of the rods to the vertical axis, in radians.

        m:
            The mass of every ball.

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

    _topics = ('mechanics', 'ode', 'rotation', 'angular momentum')

    def __init__(
        self,
        *,
        omega: float = 1.0,
        r: float = 1.0,
        beta: float = math.pi / 2,
        m: float = 1.0,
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
        self.omega = omega
        self.r = r
        self.beta = beta
        self.m = m

    def _build_system(self) -> System:
        """Return the system of two balls on rods that turn about a vertical axis."""
        momentum = self.m * self.omega * self.r**2 * math.sin(self.beta) ** 2
        return System(
            self.label,
            components=[
                RotatingBallElement('right', theta=0.0),
                RotatingBallElement('left', theta=math.pi),
                *[
                    RotationInteraction(f'{ball}_turn', target=ball, m=self.m, r=self.r, beta=self.beta, H=momentum)
                    for ball in ('right', 'left')
                ],
            ],
        )


SYSTEM = 'rotating_balls_on_rods'


def radius_at(time):
    """Return the distance 1 until `t = 5` and 0.5 afterwards."""
    return 1.0 if time < 5.0 else 0.5


system = RotatingBallsOnRodsSystem(omega=1.0, r=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
frames = np.arange(251) * 0.04
radii = (frames, np.array([radius_at(time) for time in frames]))
trajectory = system.prepare().simulate(
    horizon=frames,
    data={'right_turn.r': radii, 'left_turn.r': radii},
    observers=[observer],
)

# %%
# Angular velocity against the radius
# -----------------------------------
# With the angular momentum `H = m ω r^2` fixed, the angular velocity is `ω0 r0^2 / r^2`. Runs that pull the balls in
# to different distances at `t = 5` should turn at 1 before and at `1 / r^2`, dashed, after.

fig, ax = plt.subplots(figsize=(6, 4))
for radius in [0.9, 0.7, 0.5]:
    frames = np.arange(501) * 0.02
    pulled = {'right_turn.r': (frames, np.where(frames < 5.0, 1.0, radius))}
    run = RotatingBallsOnRodsSystem(omega=1.0, r=1.0).prepare().simulate(horizon=frames, data=pulled)
    times = np.asarray(run.times)
    angle = np.unwrap(np.ravel(run.get_values('right.theta')))
    line = ax.plot(times[1:], np.diff(angle) / np.diff(times), label=f'r = {radius} after t = 5')[0]
    ax.hlines(1 / radius**2, 5, 10, linestyles='--', colors=line.get_color())
ax.set_xlabel('time')
ax.set_ylabel('angular velocity')
ax.set_title('Pulling the balls in spins them up as 1 / r²')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and halving the radius of the balls quadruples their
# angular velocity.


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


check_system(RotatingBallsOnRodsSystem(omega=1.0, r=1.0))
radius = {'right_turn.r': lambda t: 1.0 if t < 1 else 0.5}
pulled = _run(RotatingBallsOnRodsSystem(omega=1.0, r=1.0), 2.0, 0.1, schedule=radius)
theta = np.unwrap(_series(pulled, 'right.theta')[0])
early, late = np.diff(theta[:10]).mean(), np.diff(theta[-5:]).mean()
assert math.isclose(late / early, 4.0, rel_tol=1e-6)
