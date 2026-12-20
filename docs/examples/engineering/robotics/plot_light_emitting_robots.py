"""
# Light-emitting robots with sensory delay

Each robot emits a Gaussian light, measures the total light of the others, and slows down in the light. The robots
react to the light with a delay. A robot that reacts late crosses dark regions fast and slows down only once it is in
the light of others, so the robots gather into clusters. A robot that predicts the light from its trend slows down
before it arrives and speeds up before it leaves, so the robots avoid each other and spread over the arena.
"""

# %%
# The example builds `LightEmittingRobotsSystem` with the values of Argun et al.: 50 robots in a periodic square of
# side 10, the intensity `I0 = 5`, the width `r0 = 1`, the speeds 1 in the dark and 0.1 in strong light, the time scale
# `tau = 2` of rotational diffusion, and a delay of 10 s. Every step lasts 0.5 s. The default blueprint shows the
# robots in the arena, colored by the light they measure.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Period, Role, check_random_state


class LightEmittingRobotView(AgentViewProtocol, Protocol):
    """View of a light-emitting robot, with its states as attributes."""

    phi: float
    light: float
    speed: float


class LightEmittingRobotElement(Element):
    """Light-emitting robot that moves in the direction `phi`.

    Its speed is set by the light of the others it senses.

    Args:
        label:
            The label of the agent or group.

        phi:
            The initial direction of motion.

        light:
            The light of the other robots the robot measures now.

        speed:
            The speed the robot moves at.

        values:
            Further values by name, such as the position `x` and `y` of every robot.

        n_members:
            The number of robots, or `None` for one.

        space:
            The arena, a continuous space whose axes `x` and `y` place the robots, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'light'})

    def __init__(
        self,
        label: str,
        *,
        phi: Annotated[object, Period(2 * math.pi)] = 0.0,
        light: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.phi = phi
        self.light = light
        self.speed = speed


class SensoryDelayInteraction(Interaction):
    """Motion of light-emitting robots whose speed follows the light of the others.

    The light is sensed with a delay. Every robot emits the Gaussian light `I0 exp(-d^2 / r0^2)` at the distance `d`,
    and measures the total light `I_i` of the other robots, at the shortest distances on the torus. It moves at the
    speed `V_inf + (V0 - V_inf) exp(-I_i(t - delay))` in its direction, which diffuses with the time scale `tau`,
    `phi <- phi + sqrt(2 step / tau) w` with a standard normal `w`. A positive delay reads the light measured that long
    ago, and a negative delay predicts it by the linear extrapolation `I(t) - delay I'(t)`, never below 0. Before the
    delay has passed, a robot uses the earliest light it measured. Every step of the rule lasts `step`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of robots.

        I0:
            The intensity of the light of every robot.

        r0:
            The width of the light of every robot.

        V0:
            The speed in the dark.

        V_inf:
            The speed in strong light.

        tau:
            The time scale of rotational diffusion.

        delay:
            The sensory delay, negative for a prediction.

        step:
            The time of one step.

        side:
            The side of the periodic square arena.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        I0: float = 5.0,
        r0: float = 1.0,
        V0: float = 1.0,
        V_inf: float = 0.1,
        tau: float = 2.0,
        delay: float = 0.0,
        step: float = 0.5,
        side: float = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.I0 = I0
        self.r0 = r0
        self.V0 = V0
        self.V_inf = V_inf
        self.tau = tau
        self.delay = delay
        self.step = step
        self.side = side

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the motion of the robots, once per step for the whole arena.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._move)]

    def _move(self, system: SystemView) -> None:
        """Measure the light of the others, set the speeds, and move the robots.

        The speeds follow the delayed or predicted light.
        """
        robots = cast(list[LightEmittingRobotView], system.get_agents('target'))
        positions = np.array([np.asarray(robot.location, dtype=float) for robot in robots])
        light = self._get_light(positions)
        history = cast('list[Array]', system.storage.setdefault('light', []))
        history.append(light)
        sensed = self._get_sensed(history)
        speeds = self.V_inf + (self.V0 - self.V_inf) * np.exp(-sensed)
        spread = math.sqrt(2 * self.step / self.tau)
        for robot, position, measured, speed in zip(robots, positions, light, speeds, strict=True):
            step = speed * self.step * np.array([math.cos(robot.phi), math.sin(robot.phi)])
            robot.move_to(tuple(np.mod(position + step, self.side)))
            robot.phi = float(robot.phi + spread * system.random_state.normal())
            robot.light = float(measured)
            robot.speed = float(speed)

    def _get_light(self, positions: Array) -> Array:
        """Return the total light every robot measures from the others.

        The light is taken at the shortest distances on the torus.
        """
        offsets = positions[:, None, :] - positions[None, :, :]
        offsets -= self.side * np.round(offsets / self.side)
        glow = self.I0 * np.exp(-(offsets**2).sum(axis=-1) / self.r0**2)
        np.fill_diagonal(glow, 0.0)
        light: Array = glow.sum(axis=1)
        return light

    def _get_sensed(self, history: list[Array]) -> Array:
        """Return the light the robots react to.

        It is measured a delay ago, or predicted ahead for a negative delay.
        """
        lag = round(abs(self.delay) / self.step)
        if self.delay >= 0:
            sensed: Array = history[max(len(history) - 1 - lag, 0)]
            return sensed
        slope = (history[-1] - history[-2]) / self.step if len(history) > 1 else np.zeros_like(history[-1])
        predicted: Array = np.maximum(history[-1] - self.delay * slope, 0.0)
        return predicted


class LightEmittingRobotsSystem(BaseSystem):
    """Light-emitting robots that cluster or spread by their sensing of light.

    They cluster when they sense the light of the others late and spread when early. Every robot emits a Gaussian light
    and measures the total light of the others, `I_i = sum_j I0 exp(-d_ij^2 / r0^2)` over the shortest distances on a
    periodic square arena. It moves at the speed `V_inf + (V0 - V_inf) exp(-I_i(t - delay))` in a direction that
    diffuses with the time scale `tau`. A robot with a positive delay crosses a dark region at the fast speed it sensed
    earlier in the dark and slows down only once it is in the light, so the robots linger near each other and form
    clusters. A negative delay, a prediction of the light by its trend, makes a robot slow down before it reaches the
    light and speed up before it leaves it, so the robots avoid each other and spread over the arena. Every step lasts
    `step`, so the default run of 400 steps covers 200 s.

    The system has the group `robots` of directions `phi`, measured lights `light`, and speeds `speed`, at positions in
    the arena.

    Args:
        n_robots:
            The number of robots.

        delay:
            The sensory delay, negative for a prediction.

        side:
            The side of the periodic square arena.

        I0:
            The intensity of the light of every robot.

        r0:
            The width of the light of every robot.

        V0:
            The speed in the dark.

        V_inf:
            The speed in strong light.

        tau:
            The time scale of rotational diffusion.

        step:
            The time of one step.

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

    _topics = ('robotics', 'active matter', 'delay', 'agents', 'swarms')

    def __init__(
        self,
        *,
        n_robots: int = 50,
        delay: float = 10.0,
        side: float = 10.0,
        I0: float = 5.0,
        r0: float = 1.0,
        V0: float = 1.0,
        V_inf: float = 0.1,
        tau: float = 2.0,
        step: float = 0.5,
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
        self.side = side
        self.I0 = I0
        self.r0 = r0
        self.V0 = V0
        self.V_inf = V_inf
        self.tau = tau
        self.step = step

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        positions = rng.uniform(0.0, self.side, (self.n_robots, 2))
        arena = ContinuousSpace(extent=(self.side, self.side), boundary='periodic')
        robots = LightEmittingRobotElement(
            'robots',
            phi=rng.uniform(0.0, 2 * np.pi, self.n_robots),
            speed=self.V0,
            values={'x': positions[:, 0], 'y': positions[:, 1]},
            n_members=self.n_robots,
            space=arena,
        )
        motion = SensoryDelayInteraction(
            'motion',
            target='robots',
            I0=self.I0,
            r0=self.r0,
            V0=self.V0,
            V_inf=self.V_inf,
            tau=self.tau,
            delay=self.delay,
            step=self.step,
            side=self.side,
        )
        return System(
            self.label,
            elements=[robots],
            interactions=[motion],
            space=arena,
        )


SYSTEM = 'light_emitting_robots'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = LightEmittingRobotsSystem(random_state=0).prepare().simulate(horizon=400, observers=[observer])

# %%
# Delay against prediction
# ------------------------
# With 50 robots the arena is so bright that every robot moves near its slowest speed, so the comparison uses 20
# robots. After 300 s, the robots should sit in clusters with a delay of 10 s, loosely with no delay, and spread out
# with a prediction 10 s ahead, as in figure 10.6 of Argun et al.

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, delay in zip(axes, (10.0, 0.0, -10.0), strict=True):
    trajectory = LightEmittingRobotsSystem(n_robots=20, delay=delay, random_state=0).prepare().simulate(horizon=600)
    snapshot = trajectory.get_agents('robots', 600)
    positions = np.asarray(snapshot.locations)
    ax.scatter(positions[:, 0], positions[:, 1], c=snapshot.values['light'], vmin=0, vmax=10)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.set_title(f'delay {delay:+.0f} s')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, robots sensing the light late gather in brighter places than
# robots predicting it, and the robots stay in the arena at speeds between those in light and in the dark.

check_system(LightEmittingRobotsSystem(random_state=0))


def _mean_light(delay):
    """Return the light the robots measure, averaged over the robots and the second half of a run of 600 steps."""
    checked = LightEmittingRobotsSystem(n_robots=20, delay=delay, random_state=0).prepare().simulate(horizon=600)
    return np.mean([checked.get_agents('robots', frame).values['light'].mean() for frame in range(300, 601, 10)])


late, now, early = (_mean_light(delay) for delay in (10.0, 0.0, -10.0))
assert late > now > early
assert late > 1.5 * early

checked = LightEmittingRobotsSystem(random_state=0).prepare().simulate(horizon=50)
snapshot = checked.get_agents('robots', 50)
positions = np.asarray(snapshot.locations)
assert positions.min() >= 0
assert positions.max() <= 10
speeds = snapshot.values['speed']
assert speeds.min() >= 0.1
assert speeds.max() <= 1.0
