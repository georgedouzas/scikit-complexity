"""
# Light-sensitive robots

Robots slow down in the light and speed up in the dark, but they react to the light they measured five time units
ago, and they shuttle from wall to wall of their well across the light at its centre. They cross the light at the fast
speed they measured in the dark and linger outside it at the slow speed they measured in the light, so the delay
drives them out of the light.
"""

# %%
# The example builds `LightSeekingRobotsSystem` with 20 robots that start at the centre of a well of radius 2, the
# light of width 1, and the sensory delay 5, and runs for 100 time units. The robots' positions are vector states, so
# the blueprint shows their distances along `x` on the range of the well, without a legend.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, cos, exp, oo, sin, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period, Role


class LightSensitiveRobotElement(Element):
    """Robot at the position `x`, `y` that moves in the direction `phi`.

    `LightSensitivityInteraction` sets its speed from the light it measures.

    Args:
        label:
            The label of the robot or the group.

        x:
            The initial horizontal position.

        y:
            The initial vertical position.

        phi:
            The initial direction of motion.

        n_members:
            The number of robots, or `None` for one.

        space:
            The plane, a continuous space whose axes `x` and `y` make the position of a robot its place, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        y: object = 0.0,
        phi: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.y = y
        self.phi = phi


class LightSensitivityInteraction(Interaction):
    """Motion of a robot in a Gaussian light field that slows down in light.

    It reacts to the light it measured a delay ago. The robot moves at the speed
    `v = V_inf + (V0 - V_inf) exp(-I(t - delay))` in the direction `phi`, which diffuses with time scale `tau`,
    `dphi = sqrt(2 / tau) dW`. The light is `I(x, y) = I0 exp(-(x^2 + y^2) / r0^2)`, and a wall at radius `R` reflects
    the robot back into a circular well.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the robot or the group of robots.

        V0:
            The speed in the dark.

        V_inf:
            The speed in strong light.

        I0:
            The intensity at the centre of the light.

        r0:
            The width of the light.

        tau:
            The time scale of rotational diffusion.

        R:
            The radius of the well.

        delay:
            The sensory delay, 0 for a robot that reacts to the light it measures now.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        V0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        V_inf: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        I0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        r0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
        R: Annotated[float, RealSet.open(0, oo)] = 2.0,
        delay: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.V0 = V0
        self.V_inf = V_inf
        self.I0 = I0
        self.r0 = r0
        self.tau = tau
        self.R = R
        self.delay = delay

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the motion at the light-dependent speed, the rotational noise, and the reflecting wall.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, y, phi = (s.get_value(f'{self.target}.{name}') for name in ('x', 'y', 'phi'))
        sensed = (
            LightSensitivityInteraction._get_light(s, x(t=t - self.delay), y(t=t - self.delay))
            if self.delay
            else LightSensitivityInteraction._get_light(s, x, y)
        )
        v_inf, radius = s.get_value('V_inf'), s.get_value('R')
        speed = v_inf + (s.get_value('V0') - v_inf) * exp(-sensed)
        reach = where(sqrt(x**2 + y**2) > radius, sqrt(x**2 + y**2), radius)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=s.get_value(f'{self.target}.x', order=1), rate=speed * cos(phi)),
            DynamicLaw(target=s.get_value(f'{self.target}.y', order=1), rate=speed * sin(phi)),
            DynamicLaw(target=phi, noise=sqrt(2 / s.get_value('tau'))),
            DynamicLaw(target=x, update=x * radius / reach),
            DynamicLaw(target=y, update=y * radius / reach),
        ]

    @staticmethod
    def _get_light(s: SimpleNamespace, x: Expression, y: Expression) -> Expression:
        """Return the Gaussian light intensity `I0 exp(-(x^2 + y^2) / r0^2)` at a point."""
        return s.get_value('I0') * exp(-(x**2 + y**2) / s.get_value('r0') ** 2)


class LightSeekingRobotsSystem(BaseSystem):
    """Light-sensitive robots in a circular well.

    Their sensory delay decides whether they gather in the light. Each robot moves at
    `V_inf + (V0 - V_inf) exp(-I(t - delay))` in a direction that diffuses with time scale `tau`, in the Gaussian light
    `I = I0 exp(-(x^2 + y^2) / r0^2)` at the centre of a well of radius `R`. The robots start at the centre, in
    directions spread around the circle, and do not interact. A positive delay drives them out of the light: a robot
    crosses the light at the fast speed it measured in the dark and lingers outside at the slow speed it measured in the
    light, so robots with a delay spend less time in the light than robots without one.

    The system has the group `robots` of positions `x`, `y` and directions `phi`.

    Args:
        n_robots:
            The number of robots.

        delay:
            The sensory delay.

        V0:
            The speed in the dark.

        V_inf:
            The speed in strong light.

        I0:
            The intensity at the centre of the light.

        r0:
            The width of the light.

        tau:
            The time scale of rotational diffusion.

        R:
            The radius of the well.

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
        - Mijalkov et al. 2016
        - Argun et al. 2021
    """

    _topics = ('robotics', 'active matter', 'delay', 'sde')

    def __init__(
        self,
        *,
        n_robots: int = 20,
        delay: float = 5.0,
        V0: float = 1.0,
        V_inf: float = 0.1,
        I0: float = 1.0,
        r0: float = 1.0,
        tau: float = 1.0,
        R: float = 2.0,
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
        self.n_robots = n_robots
        self.delay = delay
        self.V0 = V0
        self.V_inf = V_inf
        self.I0 = I0
        self.r0 = r0
        self.tau = tau
        self.R = R

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        headings = np.linspace(0.0, 2 * np.pi, self.n_robots, endpoint=False)
        robots = LightSensitiveRobotElement(
            'robots',
            x=np.zeros(self.n_robots),
            y=np.zeros(self.n_robots),
            phi=headings,
            n_members=self.n_robots,
            space=ContinuousSpace(n_dim=2),
        )
        light = LightSensitivityInteraction(
            'light',
            target='robots',
            V0=self.V0,
            V_inf=self.V_inf,
            I0=self.I0,
            r0=self.r0,
            tau=self.tau,
            R=self.R,
            delay=self.delay,
        )
        return System(self.label, components=[robots, light])


SYSTEM = 'light_seeking_robots'

positions = rrb.TimeSeriesView(
    origin='/robots/x',
    name='x of the robots',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
    axis_y=rrb.ScalarAxis(range=(-2.0, 2.0)),
    plot_legend=rrb.PlotLegend(visible=False),
)
blueprint = rrb.Blueprint(
    positions,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
solver = SDESolver(dt=0.01)
system = LightSeekingRobotsSystem(solver=solver, random_state=0).prepare()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.simulate(observers=[observer], horizon=np.arange(201) * 0.5)

# %%
# The delay decides
# -----------------
# Without delay a robot slows down as soon as it enters the light. With a positive delay it reacts late, so the light
# intensity at the robots `exp(-r^2 / r0^2)`, averaged after a transient, should fall from about 0.17 for delays up to
# 1 to about 0.13 for delays of 3 and more, and with a long delay the robots should come near the centre less often.

delays = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
intensities, distances = [], {}
for delay in delays:
    system = LightSeekingRobotsSystem(n_robots=40, delay=delay, solver=solver, random_state=1)
    trajectory = system.prepare().simulate(horizon=np.arange(301) * 0.5)
    r = np.hypot(trajectory.get_values('robots.x'), trajectory.get_values('robots.y'))[trajectory.times > 50]
    intensities.append(np.exp(-(r**2)).mean())
    distances[delay] = r.ravel()
fig, (light, radii) = plt.subplots(1, 2, figsize=(10, 4))
light.plot(delays, intensities, 'o-')
light.set_xlabel('sensory delay')
light.set_ylabel('mean light intensity at the robots')
light.set_title('A longer delay keeps the robots out of the light')
for delay in (0.0, 8.0):
    radii.hist(distances[delay], bins=20, range=(0, 2), histtype='step', density=True, label=f'delay {delay:g}')
radii.set_yscale('log')
radii.set_xlabel('distance from the light')
radii.set_ylabel('probability density')
radii.set_title('Distances after t = 50')
radii.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, robots with a sensory delay spend less time in the light, and
# the wall keeps every robot inside the well.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(LightSeekingRobotsSystem(solver=solver, random_state=0))

intensities = []
for delay in (0.0, 5.0):
    checked = (
        LightSeekingRobotsSystem(n_robots=40, delay=delay, solver=SDESolver(dt=0.01), random_state=1)
        .prepare()
        .simulate(horizon=_horizon(150, 0.5))
    )
    x, y = checked.get_values('robots.x'), checked.get_values('robots.y')
    intensities.append(np.exp(-(x**2 + y**2))[checked.times > 50].mean())
assert intensities[1] < 0.9 * intensities[0]

checked = LightSeekingRobotsSystem(n_robots=10, random_state=0).prepare().simulate(horizon=np.arange(21.0))
assert np.hypot(checked.get_values('robots.x'), checked.get_values('robots.y')).max() <= 2.0 + 1e-9
