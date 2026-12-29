"""
# Ballistic pendulum

A bullet buries itself in a block hanging on a rod, and the block swings up. The collision loses most of the energy,
but it conserves momentum, so the height of the swing measures the speed of the bullet.
"""

# %%
# A bullet of mass 0.01 at speed 200 hits a block of mass 1 after 1 unit of flight. The default blueprint plots the
# bullet's position and speed on one axis, where the speed of 200 dwarfs the swing, so the blueprint below shows the
# angle of the pendulum alone.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, cos, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex import systems
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Element, Interaction
from skcomplex.types import Observable, Period, Role


class BallisticPendulumElement(Element):
    """Bullet at the position `x` flying towards the block of a pendulum.

    The pendulum has the angle `theta`, and the masses and the length are constants of `BulletImpactInteraction`.

    The bullet flies freely, the pendulum swings, and the impact transfers the momentum of the bullet to the pendulum.
    The velocities are `x'` and `theta'`.

    Args:
        label:
            The label of the bullet and pendulum.

        x:
            The initial position of the bullet, negative before the block.

        theta:
            The initial angle of the pendulum.

        states:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = -1.0,
        theta: Annotated[float, Period(2 * math.pi)] = 0.0,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.x = x
        self.theta = theta


class BlockSwingInteraction(LagrangianInteraction):
    """Swing of the block of a ballistic pendulum, the Euler-Lagrange equation of `L = l θ'² / 2 + g cos θ`.

    The angle `theta` of the target follows `l θ'' = -g sin θ`, with the length `l` and the gravity `g`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the bullet and pendulum.

        g:
            The gravitational acceleration.

        l:
            The length of the rod.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
        l: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.l = l

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angle of the pendulum."""
        return [context.get_value(f'{self.target}.theta')]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian `l θ'² / 2 + g cos θ` of the block.

        Args:
            context:
                The namespace of the pendulum and the time `t`.

            positions:
                The symbol of the angle.

            velocities:
                The symbol of the angular velocity.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        return context.get_value('l') * velocities[0] ** 2 / 2 + context.get_value('g') * cos(positions[0])


class BulletImpactInteraction(Interaction):
    """Free flight of a bullet that sticks in the block of a pendulum.

    The position `x` of the bullet follows `x'' = 0` until it reaches the block at `x = 0`. The impact stops the bullet
    and gives the pendulum the angular velocity `m x' / ((m + M) l)`, which conserves momentum, with the masses `m` of
    the bullet and `M` of the block and the length `l` of the rod, which the interaction `swing` holds.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the bullet and pendulum.

        m:
            The mass of the bullet.

        M:
            The mass of the block.

        swing:
            The label of the interaction that holds the length `l` of the rod, such as a `BlockSwingInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        m: Annotated[float, RealSet.open(0, oo)] = 0.01,
        M: Annotated[float, RealSet.open(0, oo)] = 1.0,
        swing: str = 'swing',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.M = M
        self.swing = swing

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the free flight of the bullet and the event of the impact.

        Args:
            context:
                The namespace of the bullet and pendulum, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        t, p = s.get_value('time'), s.get_value(self.target)
        velocity = p.x.diff(t)
        reset = {
            velocity: 0,
            p.theta.diff(t): s.get_value('m')
            * velocity
            / ((s.get_value('m') + s.get_value('M')) * s.get_value(f'{self.swing}.l')),
        }
        self.laws_ = [
            DynamicLaw(target=p.x.diff(t, 2), rate=0),
            DynamicLaw(events={'event': {'when': p.x, 'reset': reset, 'direction': 1}}),
        ]


class BallisticPendulumSystem(systems.BaseSystem):
    """A bullet that sticks in the block of a pendulum at rest.

    The pendulum then swings up.

    The bullet flies horizontally towards the block, and the impact is an event. Momentum is conserved in the perfectly
    inelastic collision, so the pendulum starts with the speed `m v / (m + M)` and rises to the height `(m v / (m + M))²
    / (2 g)`. The bullet position stops at the block after the impact. The system has the bullet position `pendulum.x`
    and the angle `pendulum.theta`, and their velocities `pendulum.x'` and `pendulum.theta'`.

    Args:
        speed:
            The speed of the bullet.

        distance:
            The initial distance of the bullet from the block.

        m:
            The mass of the bullet.

        M:
            The mass of the block.

        l:
            The length of the rod.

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

    _topics = ('mechanics', 'events', 'impacts', 'momentum', 'hybrid')

    def __init__(
        self,
        *,
        speed: float = 200.0,
        distance: float = 1.0,
        m: float = 0.01,
        M: float = 1.0,
        l: float = 1.0,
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
        self.speed = speed
        self.distance = distance
        self.m = m
        self.M = M
        self.l = l
        self.g = g

    def _build_system(self) -> systems.System:
        """Return the system of a bullet that sticks in the block of a pendulum at rest."""
        pendulum = BallisticPendulumElement('pendulum', x=-self.distance, states={"x'": self.speed})
        return systems.System(
            self.label,
            components=[
                pendulum,
                BlockSwingInteraction('swing', target='pendulum', g=self.g, l=self.l),
                BulletImpactInteraction('impact', target='pendulum', m=self.m, M=self.M),
            ],
        )


SYSTEM = 'ballistic_pendulum'

blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/', contents=['+ /pendulum/theta'], name='angle'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = BallisticPendulumSystem(speed=200.0, distance=1.0, m=0.01, M=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=4.0)

# %%
# Height of the swing against the speed of the bullet
# ---------------------------------------------------
# Momentum conservation gives the block the speed `m v / (m + M)` after the impact, so it rises to the height
# `h = (m v / (m + M))^2 / (2 g)`. The highest point `l (1 - cos θ_max)` of runs over a range of bullet speeds should
# lie on that parabola.

speeds = np.linspace(50.0, 400.0, 8)
heights = []
for speed in speeds:
    run = (
        BallisticPendulumSystem(speed=speed, distance=1.0, m=0.01, M=1.0)
        .prepare()
        .simulate(horizon=np.arange(401) * 0.005)
    )
    angle = np.ravel(run.get_values('pendulum.theta'))
    heights.append(1 - np.cos(np.abs(angle).max()))
grid = np.linspace(0.0, 400.0, 200)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, (0.01 * grid / 1.01) ** 2 / (2 * 9.81), color='black', label='momentum conservation')
ax.plot(speeds, heights, 'o', label='simulated')
ax.set_xlabel('bullet speed v')
ax.set_ylabel('height of the swing')
ax.set_title('The swing measures the bullet speed')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the pendulum hit by the bullet rises to the height
# `(m v / (m + M))² / (2 g)` that the conservation of momentum gives.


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


check_system(BallisticPendulumSystem(speed=200.0, distance=1.0, m=0.01, M=1.0))
hit = _run(BallisticPendulumSystem(speed=200.0), 2.0, 0.002)
height = 1 - np.cos(_series(hit, 'pendulum.theta')[0]).min()
assert math.isclose(hit.events[0].time, 1.0 / 200.0, rel_tol=1e-6)
assert math.isclose(height, (0.01 * 200 / 1.01) ** 2 / (2 * 9.81), rel_tol=1e-4)
