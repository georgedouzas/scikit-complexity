"""Robot systems: autonomous robots.

They react to light and to each other.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import numpy as np
from sage.all__sagemath_symbolics import NN, Expression, cos, exp, oo, sin, sqrt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import where
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Period, Role, check_random_state

EDGE_FRACTION = 1e-9
BEACON_MARGIN = 5.0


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

    Examples:
        >>> from skcomplex.systems.engineering.robotics import LightSensitiveRobotElement
        >>> LightSensitiveRobotElement('robot', phi=1.0).phi
        1.0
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
        super().__init__(label, n_members=n_members, space=space)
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

    Examples:
        >>> from skcomplex.systems.engineering.robotics import LightSensitivityInteraction
        >>> LightSensitivityInteraction('light', target='robots', delay=5.0).delay
        5.0
    """

    _law_classes = (RateLaw, NoiseLaw, UpdateLaw)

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
                The namespace of the robots, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x, y, phi = s.target.x, s.target.y, s.target.phi
        sensed = (
            LightSensitivityInteraction._get_light(s, x(t=t - self.delay), y(t=t - self.delay))
            if self.delay
            else LightSensitivityInteraction._get_light(s, x, y)
        )
        speed = s.V_inf + (s.V0 - s.V_inf) * exp(-sensed)
        reach = where(sqrt(x**2 + y**2) > s.R, sqrt(x**2 + y**2), s.R)
        self.laws_: list[BaseLaw] = [
            RateLaw(x.diff(t), speed * cos(phi)),
            RateLaw(y.diff(t), speed * sin(phi)),
            NoiseLaw(phi, sqrt(2 / s.tau)),
            UpdateLaw(x, x * s.R / reach),
            UpdateLaw(y, y * s.R / reach),
        ]

    @staticmethod
    def _get_light(s: SimpleNamespace, x: Expression, y: Expression) -> Expression:
        """Return the Gaussian light intensity `I0 exp(-(x^2 + y^2) / r0^2)` at a point."""
        return s.I0 * exp(-(x**2 + y**2) / s.r0**2)


class SwarmRobotView(AgentViewProtocol, Protocol):
    """View of a robot of the swarmtaxis algorithm, with its states as attributes."""

    heading: float
    connections: float
    illuminated: float


class SwarmRobotElement(Element):
    """Robot of the swarmtaxis algorithm.

    It keeps in radio contact with the swarm and avoids its neighbours, by the rule of `SwarmtaxisInteraction`.

    Args:
        label:
            The label of the agent or group.

        heading:
            The direction of motion.

        connections:
            The number of robots within radio range at the last step.

        illuminated:
            Whether the robot sees the beacon.

        values:
            Further values by name, such as the position `x` and `y` of every robot.

        n_members:
            The number of robots, or `None` for one.

        space:
            The arena, a continuous space whose axes `x` and `y` place the robots, or `None` for none.

    Examples:
        >>> from skcomplex.systems.engineering.robotics import SwarmRobotElement
        >>> SwarmRobotElement('robots', values={'x': [1.0, 2.0], 'y': 1.0}, n_members=2).n_members
        2
    """

    _visual = ('agents', {'color_by': 'illuminated', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        heading: Annotated[object, Period(2 * math.pi)] = 0.0,
        connections: Annotated[float, NN] = 0.0,
        illuminated: Annotated[float, FiniteEnumeratedSet([0, 1])] = 1.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.heading = heading
        self.connections = connections
        self.illuminated = illuminated


class SwarmtaxisInteraction(Interaction):
    """Rule of the swarmtaxis algorithm, which moves a swarm of robots towards a beacon.

    Every step a robot counts the robots within its radio range. When it loses a connection and has fewer than `alpha`
    connections, it turns around to stay with the swarm, and when it gains one it turns at random. A robot closer than
    its avoidance radius to another turns away from it. A robot is shadowed when another robot lies between it and the
    beacon, within the radio range and `shadow_angle` of the bearing to the beacon, and it is illuminated otherwise.
    Illuminated robots avoid at a larger radius than shadowed ones, so they move away from the swarm towards the beacon,
    and the swarm follows. The robot then moves forward at its speed.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of robots.

        speed:
            The distance moved per step.

        radio_range:
            The range of the radio pings.

        alpha:
            The number of connections below which a robot that loses one turns around.

        avoid_illuminated:
            The avoidance radius of illuminated robots.

        avoid_shadowed:
            The avoidance radius of shadowed robots.

        shadow_angle:
            The half angle of the cone towards the beacon in which another robot casts a shadow.

        beacon_x:
            The horizontal position of the beacon.

        beacon_y:
            The vertical position of the beacon.

        arena:
            The side of the square arena, whose walls stop the robot.

    Examples:
        >>> from skcomplex.systems.engineering.robotics import SwarmtaxisInteraction
        >>> SwarmtaxisInteraction('swarmtaxis', target='robots').target
        'robots'
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        radio_range: Annotated[float, RealSet.open(0, oo)] = 4.0,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        avoid_illuminated: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        avoid_shadowed: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        shadow_angle: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        beacon_x: float = 95.0,
        beacon_y: float = 50.0,
        arena: Annotated[float, RealSet.open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.speed = speed
        self.radio_range = radio_range
        self.alpha = alpha
        self.avoid_illuminated = avoid_illuminated
        self.avoid_shadowed = avoid_shadowed
        self.shadow_angle = shadow_angle
        self.beacon_x = beacon_x
        self.beacon_y = beacon_y
        self.arena = arena

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the swarmtaxis rule of every robot.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._move)]

    def _is_shadowed(self, agent: SwarmRobotView, system: SystemView, neighbors: Sequence[AgentViewProtocol]) -> bool:
        """Return whether a neighbour lies in the cone from the robot towards the beacon."""
        x, y = SwarmtaxisInteraction._get_position(agent)
        bearing = SwarmtaxisInteraction._get_bearing(
            system.get_parameter('beacon_x') - x,
            system.get_parameter('beacon_y') - y,
        )
        return any(
            SwarmtaxisInteraction._get_angle_between(
                SwarmtaxisInteraction._get_bearing(
                    SwarmtaxisInteraction._get_position(other)[0] - x,
                    SwarmtaxisInteraction._get_position(other)[1] - y,
                ),
                bearing,
            )
            < system.get_parameter('shadow_angle')
            for other in neighbors
        )

    def _turn(self, agent: SwarmRobotView, system: SystemView, count: int) -> float:
        """Return the new heading.

        It turns back to the swarm after a lost connection, or at random after a new one.
        """
        if count < agent.connections and count < system.get_parameter('alpha'):
            return agent.heading + math.pi
        if count > agent.connections:
            return float(system.random_state.uniform(0.0, 2 * math.pi))
        return agent.heading

    def _avoid(
        self,
        agent: SwarmRobotView,
        system: SystemView,
        neighbors: Sequence[AgentViewProtocol],
        heading: float,
    ) -> float:
        """Return the heading away from the nearest neighbour inside the avoidance radius.

        Without such a neighbour the heading is unchanged.
        """
        x, y = SwarmtaxisInteraction._get_position(agent)
        radius = (
            system.get_parameter('avoid_illuminated') if agent.illuminated else system.get_parameter('avoid_shadowed')
        )
        distances = [
            math.hypot(
                SwarmtaxisInteraction._get_position(other)[0] - x,
                SwarmtaxisInteraction._get_position(other)[1] - y,
            )
            for other in neighbors
        ]
        close = [(distance, other) for distance, other in zip(distances, neighbors, strict=True) if distance < radius]
        if not close:
            return heading
        _, nearest = min(close, key=lambda pair: pair[0])
        return SwarmtaxisInteraction._get_bearing(
            x - SwarmtaxisInteraction._get_position(nearest)[0],
            y - SwarmtaxisInteraction._get_position(nearest)[1],
        )

    def _move(self, agent: SwarmRobotView, system: SystemView) -> None:
        """Update the connections, the shadow, and the heading, and move forward.

        Args:
            agent:
                The robot.

            system:
                The system.
        """
        neighbors = agent.get_neighbors(system.get_parameter('radio_range'))
        count = len(neighbors)
        agent.illuminated = 0.0 if self._is_shadowed(agent, system, neighbors) else 1.0
        heading = self._avoid(agent, system, neighbors, self._turn(agent, system, count))
        agent.connections = count
        agent.heading = heading % (2 * math.pi)
        x, y = SwarmtaxisInteraction._get_position(agent)
        edge = system.get_parameter('arena') * (1 - EDGE_FRACTION)
        x = min(max(x + system.get_parameter('speed') * math.cos(heading), 0.0), edge)
        y = min(max(y + system.get_parameter('speed') * math.sin(heading), 0.0), edge)
        agent.move_to((x, y))

    @staticmethod
    def _get_position(agent: AgentViewProtocol) -> tuple[float, float]:
        """Return the position of an agent in a continuous space."""
        x, y = np.asarray(agent.location, dtype=float)
        return float(x), float(y)

    @staticmethod
    def _get_bearing(dx: float, dy: float) -> float:
        """Return the angle of a vector."""
        return math.atan2(dy, dx)

    @staticmethod
    def _get_angle_between(first: float, second: float) -> float:
        """Return the absolute difference of two angles, between 0 and pi."""
        return abs((first - second + math.pi) % (2 * math.pi) - math.pi)


class LightSeekingRobotsSystem(BaseSystem):
    """Light-sensitive robots in a circular well.

    Their sensory delay decides whether they gather in the light. Each robot moves at
    `V_inf + (V0 - V_inf) exp(-I(t - delay))` in a direction that diffuses with time scale `tau`, in the Gaussian light
    `I = I0 exp(-(x^2 + y^2) / r0^2)` at the centre of a well of radius `R`. The robots start at the centre, in
    directions spread around the circle, and do not interact. A positive delay drives them out of the light: a robot
    crosses the light at the fast speed it measured in the dark and lingers outside at the slow speed it measured in the
    light, so robots with a delay spend less time in the light than robots without one.

    The system has the group `robots` of positions `x`, `y` and directions `phi`.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.robotics import LightSeekingRobotsSystem
        >>> LightSeekingRobotsSystem(n_robots=4).prepare().system_.elements[0].n_members
        4
    """

    _horizon = np.arange(201) * 0.5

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
        """Return the components of the system built from its model parameters."""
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
        return System(self.label, elements=[robots], interactions=[light])


class SwarmtaxisSystem(BaseSystem):
    """The swarmtaxis algorithm, which moves a swarm of robots towards a beacon.

    Only some of the robots see the beacon. The robots start in a cluster near the left edge of a square arena, with the
    beacon at the middle of the right edge. Each robot keeps radio contact with the swarm by turning around when it
    loses a connection, and avoids its neighbours. Robots that see the beacon avoid at a larger radius than shadowed
    robots, which moves the centre of the swarm towards the beacon. The system has the group `robots` of headings
    `heading` and illumination `illuminated`.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
        n_robots:
            The number of robots.

        size:
            The side of the arena.

        spread:
            The standard deviation of the initial positions around the start.

        speed:
            The distance a robot moves per step.

        radio_range:
            The range of the radio pings.

        avoid_illuminated:
            The avoidance radius of illuminated robots.

        avoid_shadowed:
            The avoidance radius of shadowed robots.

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
        - Bjerknes, Winfield, and Melhuish 2007
        - Varughese et al. 2019

    Examples:
        >>> from skcomplex.systems.engineering.robotics import SwarmtaxisSystem
        >>> SwarmtaxisSystem(n_robots=5, random_state=0).prepare().system_.elements[0].n_members
        5
    """

    _horizon = 300

    _topics = ('robotics', 'swarms', 'agents', 'taxis')

    def __init__(
        self,
        *,
        n_robots: int = 20,
        size: float = 100.0,
        spread: float = 3.0,
        speed: float = 0.2,
        radio_range: float = 4.0,
        avoid_illuminated: float = 1.5,
        avoid_shadowed: float = 1.0,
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
        self.size = size
        self.spread = spread
        self.speed = speed
        self.radio_range = radio_range
        self.avoid_illuminated = avoid_illuminated
        self.avoid_shadowed = avoid_shadowed

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        start = np.array([self.size / 5, self.size / 2])
        points = np.clip(start + rng.normal(0.0, self.spread, (self.n_robots, 2)), 0.0, self.size)
        arena = ContinuousSpace(extent=(self.size, self.size))
        robots = SwarmRobotElement(
            'robots',
            heading=rng.uniform(0.0, 2 * np.pi, self.n_robots),
            values={'x': points[:, 0], 'y': points[:, 1]},
            n_members=self.n_robots,
            space=arena,
        )
        swarmtaxis = SwarmtaxisInteraction(
            'swarmtaxis',
            target='robots',
            speed=self.speed,
            radio_range=self.radio_range,
            alpha=float(self.n_robots),
            avoid_illuminated=self.avoid_illuminated,
            avoid_shadowed=self.avoid_shadowed,
            beacon_x=self.size - BEACON_MARGIN,
            beacon_y=self.size / 2,
            arena=self.size,
        )
        return System(
            self.label,
            elements=[robots],
            interactions=[swarmtaxis],
            space=arena,
        )
