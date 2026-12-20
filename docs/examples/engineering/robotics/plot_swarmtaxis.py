"""
# Swarmtaxis

A swarm of robots that only keep radio contact and avoid each other drifts as a whole towards a beacon that only the
robots on its side can see: the illuminated robots keep a wider berth, which pushes the swarm towards the light.
"""

# %%
# The example builds `SwarmtaxisSystem` with 20 robots starting in a cluster near the left edge of an arena of
# size 100, with the beacon at the middle of the right edge, and runs for 3000 steps. The blueprint shows the robots in
# the left half of the arena, drawn larger than the system's visual so they read in the thumbnail.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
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
from skcomplex.core.types import Observable, Period, Role, check_random_state

EDGE_FRACTION = 1e-9


BEACON_MARGIN = 5.0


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


class SwarmtaxisSystem(BaseSystem):
    """The swarmtaxis algorithm, which moves a swarm of robots towards a beacon.

    Only some of the robots see the beacon. The robots start in a cluster near the left edge of a square arena, with the
    beacon at the middle of the right edge. Each robot keeps radio contact with the swarm by turning around when it
    loses a connection, and avoids its neighbours. Robots that see the beacon avoid at a larger radius than shadowed
    robots, which moves the centre of the swarm towards the beacon. The system has the group `robots` of headings
    `heading` and illumination `illuminated`.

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
    """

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


SYSTEM = 'swarmtaxis'

arena = rrb.Spatial2DView(
    origin='/robots',
    name='arena',
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 60.0), y_range=(-70.0, -30.0)),
    overrides={'robots': rr.Points2D.from_fields(radii=0.8).visualizer()},
)
blueprint = rrb.Blueprint(
    arena,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SwarmtaxisSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 15.0)

# %%
# Drift towards the beacon
# ------------------------
# The centre of the swarm should move steadily towards the beacon at `x = 100`, while its spread stays bounded because
# the robots keep radio contact, and at any time only part of the swarm should see the beacon.

frames = range(len(trajectory.times))
centres = np.array([trajectory.get_agents('robots', frame).locations.mean(axis=0) for frame in frames])
spreads = [trajectory.get_agents('robots', frame).locations.std(axis=0).mean() for frame in frames]
lit = [trajectory.get_agents('robots', frame).values['illuminated'].mean() for frame in frames]
fig, (drift, shares) = plt.subplots(1, 2, figsize=(10, 4))
drift.plot(trajectory.times, centres[:, 0], label='x of the centre')
drift.plot(trajectory.times, spreads, label='spread of the swarm')
drift.set_xlabel('step')
drift.set_ylabel('distance')
drift.set_title('The swarm moves towards the beacon at x = 100')
drift.legend()
shares.plot(trajectory.times, lit)
shares.set_ylim(0, 1)
shares.set_xlabel('step')
shares.set_ylabel('share of robots that see the beacon')
shares.set_title('Only part of the swarm is illuminated')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the centre of the swarm moves towards the beacon while
# the swarm stays together.

check_system(SwarmtaxisSystem(random_state=0))

checked = SwarmtaxisSystem(random_state=0).prepare().simulate(horizon=300)
start = np.asarray(checked.get_agents('robots', 0).locations).mean(axis=0)
end = np.asarray(checked.get_agents('robots', 300).locations)
assert end.mean(axis=0)[0] - start[0] > 1.0
assert end.std(axis=0).max() < 10.0
