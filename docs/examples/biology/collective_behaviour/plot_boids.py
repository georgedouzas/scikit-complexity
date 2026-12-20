"""
# Boids

The boids start scattered with random headings and gather into flocks that fly in one direction. Within a flock the
boids share a colour, which shows their horizontal velocity.
"""

# %%
# The boids fly on a square torus. The blueprint shows the whole torus and draws the boids larger than the system's
# visual does, so they read in the gallery thumbnail.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.collective_behaviour import ZoneCouplingInteraction
from shared.checks import check_system, expect_error
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace, LatticeSpace, NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

DIMENSIONS = (2, 3)


class BoidElement(Element):
    """Boid of Reynolds, a bird that steers by three rules.

    The rules steer it toward, away from, and along its neighbours.

    Every step a boid sees the boids within `radius`. `FlockingInteraction` steers it by cohesion toward their center,
    by separation away from those closer than `separation_radius`, and by alignment toward their mean velocity, with
    its speed between `min_speed` and `max_speed`, and `FlightInteraction` moves it on a torus of side `width` by
    `height`. Its position is `x` and `y`, and its velocity `"x'"` and `"y'"`, which its rules read and change as
    `agent.get_value("x'")` and `agent.set_value("x'", value)`.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial horizontal position.

        y:
            The initial vertical position.

        values:
            Further values by name, such as the velocity `{"x'": 1.0, "y'": 0.0}`.

        n_members:
            The number of boids, or `None` for one.

        space:
            The space of the boids, or `None` for none.
    """

    _visual = ('agents', {'color_by': "x'"})

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = 0.0,
        y: float | Array = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.x = x
        self.y = y


class SpatialBoidElement(Element):
    """Boid in three dimensions, a bird that steers by the boids it sees.

    It steers by the velocity and the position of those boids.

    Every step `HeadingInteraction` steers a boid by cohesion, separation, and alignment with the boids within `radius`,
    with its speed between `min_speed` and `max_speed`, and `SpatialFlightInteraction` moves it along its velocity. Its
    position is `x`, `y`, and `z`, and its velocity `"x'"`, `"y'"`, and `"z'"`, which its rules read and
    change as `agent.get_value("x'")` and `agent.set_value("x'", value)`.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial position along the first axis.

        y:
            The initial position along the second axis.

        z:
            The initial position along the third axis.

        values:
            Further values by name, such as the velocity `{"x'": 1.0, "y'": 0.0, "z'": 0.0}`.

        n_members:
            The number of boids, or `None` for one.

        space:
            The space of the boids, or `None` for none.
    """

    _visual = ('agents', {})

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = 0.0,
        y: float | Array = 0.0,
        z: float | Array = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.x = x
        self.y = y
        self.z = z


class FlightInteraction(MovementInteraction):
    """Flight of every boid by its velocity `("x'", "y'")` in one step.

    The boids fly on the torus of side `width` by `height`.

    Every boid moves in its own activation, after the rules and member interactions listed before it.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of boids.

        width:
            The width of the torus.

        height:
            The height of the torus.

        probability:
            The probability that a boid moves in a step.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        width: Annotated[float, RealSet.open(0, oo)] = 30.0,
        height: Annotated[float, RealSet.open(0, oo)] = 30.0,
        probability: Annotated[float, RealSet.closed(0, 1)] = 1.0,
    ) -> None:
        super().__init__(label, target=target, step=self._fly, probability=probability, schedule='member')
        self.width = width
        self.height = height

    @staticmethod
    def _get_velocity(boid: AgentViewProtocol) -> Array:
        """Return the velocity of a boid as a vector."""
        return np.array([boid.get_value("x'"), boid.get_value("y'")], dtype=float)

    @staticmethod
    def _fly(agent: AgentViewProtocol, system: SystemViewProtocol) -> tuple[float, ...]:
        """Return the position of a boid after one step along its velocity."""
        size = np.array([system.get_parameter('width'), system.get_parameter('height')])
        position = np.asarray(agent.location, dtype=float) + FlightInteraction._get_velocity(agent)
        return tuple(float(item) for item in np.mod(position, size))


class FlockingInteraction(ZoneCouplingInteraction):
    """Reynolds' steering of every boid by the boids it sees, with a bounded speed.

    It steers a boid toward, away from, and along those boids.

    The velocity of a boid gains the mean offset to the boids within `radius` weighted by `cohesion`, loses the summed
    offset to the boids within `separation_radius` weighted by `separation`, and gains the mean difference of their
    velocities from its own weighted by `alignment`. Its speed is then clipped between `min_speed` and `max_speed`.
    Offsets are the shortest ones on the torus of side `width` by `height`. It is the agent form of coupling over two
    radii of one priority, with a clamp of the norm.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of boids.

        radius:
            The distance within which a boid sees others.

        separation_radius:
            The distance within which a boid avoids others.

        cohesion:
            The weight of cohesion.

        separation:
            The weight of separation.

        alignment:
            The weight of alignment.

        min_speed:
            The smallest speed.

        max_speed:
            The largest speed.

        width:
            The width of the torus.

        height:
            The height of the torus.

        phase:
            The phase of the step the steering runs in, or `None` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        radius: Annotated[float, RealSet.open(0, oo)] = 5.0,
        separation_radius: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        cohesion: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        separation: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        alignment: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        min_speed: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        max_speed: Annotated[float, RealSet.open(0, oo)] = 1.0,
        width: Annotated[float, RealSet.open(0, oo)] = 30.0,
        height: Annotated[float, RealSet.open(0, oo)] = 30.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(
            label,
            target=target,
            write=("x'", "y'"),
            radii=(
                ('radius', self._get_cohesion, 'mean', 0),
                ('separation_radius', self._get_separation, 'sum', 0),
                ('radius', self._get_alignment, 'mean', 0),
            ),
            min_norm='min_speed',
            max_norm='max_speed',
            phase=phase,
        )
        self.radius = radius
        self.separation_radius = separation_radius
        self.cohesion = cohesion
        self.separation = separation
        self.alignment = alignment
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.width = width
        self.height = height

    @staticmethod
    def _get_offset(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemView) -> Array:
        """Return the shortest offset from a boid to another on the torus."""
        size = np.array([system.get_parameter('width'), system.get_parameter('height')])
        offset = np.asarray(other.location, dtype=float) - np.asarray(agent.location, dtype=float)
        return (offset + size / 2) % size - size / 2

    def _get_cohesion(self, agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemView) -> Array:
        """Return the pull of a boid toward another."""
        return system.get_parameter('cohesion') * self._get_offset(agent, other, system)

    def _get_separation(self, agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemView) -> Array:
        """Return the push of a boid away from a close one."""
        return -system.get_parameter('separation') * self._get_offset(agent, other, system)

    @staticmethod
    def _get_alignment(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemView) -> Array:
        """Return the turn of a boid toward the velocity of another."""
        velocities = FlightInteraction._get_velocity(other) - FlightInteraction._get_velocity(agent)
        return system.get_parameter('alignment') * velocities


class HeadingInteraction(Interaction):
    """Steering of the velocity of every boid by cohesion, separation, and alignment.

    The speed stays bounded.

    The velocity of a boid gains the mean offset to the boids within `radius` weighted by `cohesion`, loses the summed
    offset to the boids within `separation_radius` weighted by `separation`, and gains the mean difference of their
    velocities from its own weighted by `alignment`. Its speed is then clipped between `min_speed` and `max_speed`.
    Offsets are the shortest ones of the space. Every boid steers in its own activation.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of boids.

        radius:
            The distance within which a boid sees others.

        separation_radius:
            The distance within which a boid avoids others.

        cohesion:
            The weight of cohesion.

        separation:
            The weight of separation.

        alignment:
            The weight of alignment.

        min_speed:
            The smallest speed.

        max_speed:
            The largest speed.

        phase:
            The phase of the step the steering runs in, or `None` for the default phase.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        radius: Annotated[float, RealSet.open(0, oo)] = 5.0,
        separation_radius: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        cohesion: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        separation: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        alignment: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        min_speed: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        max_speed: Annotated[float, RealSet.open(0, oo)] = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.radius = radius
        self.separation_radius = separation_radius
        self.cohesion = cohesion
        self.separation = separation
        self.alignment = alignment
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the steering rule of every boid.

        Args:
            context:
                The namespace of the boids.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._steer, phase=self.phase)]

    @staticmethod
    def _get_velocity(boid: AgentViewProtocol) -> Array:
        """Return the velocity of a boid as a vector."""
        return np.array([boid.get_value(name) for name in ("x'", "y'", "z'")], dtype=float)

    @staticmethod
    def _get_steering(boid: AgentViewProtocol, others: list[AgentViewProtocol], system: SystemView) -> Array:
        """Return the change of the velocity of a boid from the boids it sees."""
        offsets = np.array([boid.get_displacement_to(other) for other in others])
        velocities = np.array([HeadingInteraction._get_velocity(other) for other in others])
        close = np.linalg.norm(offsets, axis=1) < system.get_parameter('separation_radius')
        return (
            system.get_parameter('cohesion') * offsets.mean(axis=0)
            - system.get_parameter('separation') * offsets[close].sum(axis=0)
            + system.get_parameter('alignment') * (velocities.mean(axis=0) - HeadingInteraction._get_velocity(boid))
        )

    def _steer(self, agent: AgentViewProtocol, system: SystemView) -> None:
        """Steer a boid by the boids it sees, with its speed clipped.

        Args:
            agent:
                The boid.

            system:
                The system.
        """
        if not agent.alive:
            return
        others = list(agent.get_neighbors(system.get_parameter('radius')))
        velocity = self._get_velocity(agent)
        if others:
            velocity = velocity + self._get_steering(agent, others, system)
        speed = float(np.linalg.norm(velocity))
        bounds = system.get_parameter('min_speed'), system.get_parameter('max_speed')
        velocity = velocity * np.clip(speed, *bounds) / speed if speed else velocity
        for name, item in zip(("x'", "y'", "z'"), velocity, strict=True):
            agent.set_value(name, float(item))


class SpatialFlightInteraction(MovementInteraction):
    """Flight of every boid by its velocity in one step.

    The boundary of its space acts on the new position.

    Every boid moves in its own activation, after the rules and member interactions listed before it.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of boids.

        probability:
            The probability that a boid moves in a step.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        probability: Annotated[float, RealSet.closed(0, 1)] = 1.0,
    ) -> None:
        super().__init__(label, target=target, step=self._fly, probability=probability, schedule='member')

    @staticmethod
    def _fly(agent: AgentViewProtocol, system: SystemViewProtocol) -> Array:
        """Return the position of a boid after one step along its velocity."""
        return np.asarray(agent.location, dtype=float) + HeadingInteraction._get_velocity(agent)


class BoidsSystem(BaseSystem):
    """Reynolds' boids in two or three dimensions.

    They are birds that flock by local rules without a leader.

    The boids start at random positions with random headings on a torus, the square of side `size` in two dimensions
    or the cube of side `size` in three. Alignment makes neighbours fly in the same direction and cohesion pulls them
    together, so the flock becomes polarized while separation keeps the birds apart. In three dimensions a flock with
    alignment alone turns to one heading and keeps its spread in depth. The system has the group `flock` and the
    velocities `"x'"` and `"y'"` of its boids, and `"z'"` in three dimensions.

    Args:
        n_dim:
            The number of dimensions of the torus, 2 or 3.

        n_boids:
            The number of boids.

        size:
            The side of the torus.

        radius:
            The distance within which a boid sees others.

        cohesion:
            The weight of cohesion.

        separation:
            The weight of separation.

        alignment:
            The weight of alignment.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and headings.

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
        - Reynolds 1987
        - Downey 2018
    """

    _topics = ('agents', 'flocking', 'self-organization', 'continuous space', 'three dimensions')

    def __init__(
        self,
        *,
        n_dim: int = 2,
        n_boids: int = 40,
        size: float = 30.0,
        radius: float = 5.0,
        cohesion: float = 0.01,
        separation: float = 0.1,
        alignment: float = 0.1,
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
        self.n_dim = n_dim
        self.n_boids = n_boids
        self.size = size
        self.radius = radius
        self.cohesion = cohesion
        self.separation = separation
        self.alignment = alignment

    def _check(self) -> None:
        """Raise an error for a number of dimensions other than 2 or 3.

        Raises:
            ValidationError:
                The number of dimensions is not 2 or 3.
        """
        super()._check()
        if self.n_dim not in DIMENSIONS:
            error_msg = f'The n_dim of BoidsSystem {self.label!r} is {self.n_dim!r}. Use one of 2, 3.'
            raise ValidationError(error_msg)

    def _get_flat_flock(self, rng: np.random.Generator, space: ContinuousSpace) -> BoidElement:
        """Return the flock of boids on a square torus, with random positions and headings."""
        headings = rng.uniform(0.0, 2 * math.pi, self.n_boids)
        positions = rng.uniform(0.0, self.size, (self.n_boids, 2))
        return BoidElement(
            'flock',
            x=positions[:, 0],
            y=positions[:, 1],
            values={"x'": np.cos(headings), "y'": np.sin(headings)},
            n_members=self.n_boids,
            space=space,
        )

    def _get_spatial_flock(self, rng: np.random.Generator, space: ContinuousSpace) -> SpatialBoidElement:
        """Return the flock of boids in a periodic cube, with random positions and unit velocities."""
        headings = rng.normal(size=(self.n_boids, 3))
        velocities = headings / np.linalg.norm(headings, axis=1, keepdims=True)
        positions = rng.uniform(0.0, self.size, (self.n_boids, 3))
        return SpatialBoidElement(
            'flock',
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            values={"x'": velocities[:, 0], "y'": velocities[:, 1], "z'": velocities[:, 2]},
            n_members=self.n_boids,
            space=space,
        )

    def _build_system(self) -> System:
        """Return the system of Reynolds' boids."""
        rng = check_random_state(self.random_state)
        space = ContinuousSpace(extent=(float(self.size),) * self.n_dim, boundary='periodic')
        size = float(self.size)
        if self.n_dim == DIMENSIONS[0]:
            flock: Element = self._get_flat_flock(rng, space)
            interactions: list[Interaction] = [
                FlockingInteraction(
                    'flocking',
                    target='flock',
                    radius=self.radius,
                    cohesion=self.cohesion,
                    separation=self.separation,
                    alignment=self.alignment,
                    width=size,
                    height=size,
                ),
                FlightInteraction('flight', target='flock', width=size, height=size),
            ]
        else:
            flock = self._get_spatial_flock(rng, space)
            interactions = [
                HeadingInteraction(
                    'heading',
                    target='flock',
                    radius=self.radius,
                    cohesion=self.cohesion,
                    separation=self.separation,
                    alignment=self.alignment,
                ),
                SpatialFlightInteraction('flight', target='flock'),
            ]
        return System(
            self.label,
            elements=[flock],
            interactions=interactions,
            space=space,
        )


SYSTEM = 'boids'

flock = rrb.Spatial2DView(
    origin='/flock',
    name='flock',
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 40.0), y_range=(-40.0, 0.0)),
    overrides={'flock': rr.Points2D.from_fields(radii=0.55).visualizer()},
)
blueprint = rrb.Blueprint(
    flock,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = BoidsSystem(n_boids=150, size=40.0, random_state=0).prepare().simulate(observers=[observer], horizon=200)

# %%
# Polarization
# ------------
# The polarization, the length of the mean heading of the boids, is near zero for random headings and one when all
# boids fly in the same direction. It should rise as alignment spreads through each flock. Separate flocks may fly
# in different directions, so it need not reach one.

polarization = []
for frame in range(len(trajectory.times)):
    boids = trajectory.get_agents('flock', frame)
    headings = np.column_stack([boids.values["x'"], boids.values["y'"]])
    headings /= np.linalg.norm(headings, axis=1, keepdims=True)
    polarization.append(np.linalg.norm(headings.mean(axis=0)))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(trajectory.times, polarization)
ax.set_ylim(0, 1)
ax.set_xlabel('step')
ax.set_ylabel('polarization')
ax.set_title('Headings align')
plt.show()

# %%
# Boids in three dimensions
# -------------------------
# With `n_dim=3` the boids fly in a periodic cube. Cohesion and separation are switched off to isolate alignment. The
# polarization should rise from near zero to one, while the spread of the boids along the third axis stays near the
# side of the cube, as the boids do not collapse onto a plane.

spatial = (
    BoidsSystem(n_dim=3, n_boids=100, size=20.0, radius=6.0, cohesion=0.0, separation=0.0, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101))
)
polarization, depth = [], []
for frame in range(len(spatial.times)):
    boids = spatial.get_agents('flock', frame)
    velocity = np.column_stack([boids.values[name] for name in ("x'", "y'", "z'")])
    headings = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    polarization.append(np.linalg.norm(headings.mean(axis=0)))
    depth.append(np.ptp(boids.locations[:, 2]))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].plot(spatial.times, polarization)
axes[0].set_ylim(0, 1.05)
axes[0].set_xlabel('step')
axes[0].set_ylabel('polarization')
axes[0].set_title('Headings align')
axes[1].plot(spatial.times, depth)
axes[1].set_ylim(0, 20)
axes[1].set_xlabel('step')
axes[1].set_ylabel('spread along the third axis')
axes[1].set_title('The flock keeps its depth')
plt.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, boids with random headings become a polarized flock in two and
# three dimensions, the heading, flocking, and flight interactions steer and move the boids as their rules say, and the
# general movement that the flight builds on steps, charges, and checks as it must.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _get_velocity(values):
    """Return the velocities of boids in three dimensions, one row per boid."""
    return np.stack([values[name] for name in ("x'", "y'", "z'")], axis=1)


def _velocities(values, locations, interactions, until=1):
    """Return the group of boids at the last frame of a run in a periodic cube of side 10."""
    velocity = np.asarray(values['velocity'])
    points = np.asarray(locations)
    space = ContinuousSpace(extent=(10.0, 10.0, 10.0), boundary='periodic')
    flock = SpatialBoidElement(
        'flock',
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        values={"x'": velocity[:, 0], "y'": velocity[:, 1], "z'": velocity[:, 2]},
        n_members=len(locations),
        space=space,
    )
    run = (
        System(elements=[flock], interactions=interactions, space=space, random_state=0)
        .prepare()
        .simulate(horizon=until)
    )
    return run.get_agents('flock', until)


def _polarization(run, frame):
    """Return the length of the mean heading of the boids at a frame, in two dimensions."""
    snapshot = run.get_agents('flock', frame)
    velocity = np.stack([snapshot.values["x'"], snapshot.values["y'"]], axis=1)
    return np.hypot(*(velocity / np.hypot(velocity[:, :1], velocity[:, 1:])).mean(axis=0))


def _polarization_3d(run, frame):
    """Return the length of the mean heading of the boids at a frame, in three dimensions."""
    velocity = _get_velocity(run.get_agents('flock', frame).values)
    return np.linalg.norm((velocity / np.linalg.norm(velocity, axis=1, keepdims=True)).mean(axis=0))


# The former tests of the general `MovementInteraction`, which these boids fly with.


class BoldWalkInteraction(MovementInteraction):
    """Walk whose move probability is the parameter `boldness`."""

    def __init__(self, label: str, *, target: Role, boldness: float):
        super().__init__(label, target=target)
        self.boldness = boldness

    def _get_parameter(self, name: str) -> str:
        """Return `boldness` for the move probability."""
        return {'probability': 'boldness'}.get(name, name)


class SureWalkInteraction(MovementInteraction):
    """Walk whose move probability is fixed to 1 without a parameter."""

    def __init__(self, label: str, *, target: Role):
        super().__init__(label, target=target, probability=1.0)


def _walkers(space: BaseSpace, places: Sequence[object], **values: object) -> Element:
    """Return walkers that start at places of a space, given by their values named after its axes.

    A place is a point or a cell, or a node of a network.
    """
    axes = space.prepare().axes_
    points = [place if isinstance(place, tuple) else (place,) for place in places]
    located = {axis: [point[index] for point in points] for index, axis in enumerate(axes)}
    return Element('walkers', values={**values, **located}, n_members=len(places), space=space)


def _budget_walkers(space: BaseSpace, places: Sequence[object], level: object = 10.0) -> Element:
    """Return walkers with a level that their steps cost, ten by default, that start at places of a space."""
    return _walkers(space, places, level=np.broadcast_to(np.asarray(level, dtype=float), len(places)).copy())


def _run_movement(walkers: Element, walk: MovementInteraction, until: int) -> TrajectoryResult:
    """Return the trajectory of walkers under a movement run to a time."""
    return System(elements=[walkers], interactions=[walk], random_state=0).prepare().simulate(until)


def _lattice_walk(until: int, walk: MovementInteraction, size: int = 4) -> TrajectoryResult:
    """Return the trajectory of walkers that start at the middle of a 9 by 9 lattice."""
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * size)
    return _run_movement(walkers, walk, until)


@runtime_checkable
class BudgetView(Protocol):
    """View of a walker, with the level its steps cost."""

    level: float


def _cost(amount: float) -> Callable[[AgentViewProtocol, SystemViewProtocol], None]:
    """Return the cost of a step, which takes an amount of the level of a walker."""

    def pay(agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        del system
        assert isinstance(agent, BudgetView)
        agent.level -= amount

    return pay


def test_move_gaussian_steps_spread_as_diffusion() -> None:
    """Test that 10,000 Gaussian walkers of variance `2 D` per step have the mean squared displacement `4 D t`."""
    D, until, size = 0.5, 20, 1000.0
    middle = (size / 2, size / 2)
    walkers = _walkers(ContinuousSpace(extent=(size, size), boundary='periodic'), [middle] * 10_000)
    walk = MovementInteraction('walk', target='walkers', step='gaussian', scale=np.sqrt(2 * D))
    trajectory = _run_movement(walkers, walk, until)
    displacements = np.asarray(trajectory.get_agents('walkers', until).locations, dtype=float) - middle
    assert np.allclose((displacements**2).sum(axis=1).mean(), 4 * D * until, rtol=0.05, atol=0)


def test_move_levy_steps_are_at_least_the_scale() -> None:
    """Test that every Lévy step moves a walker by at least the scale."""
    middle = (50.0, 50.0)
    walkers = _walkers(ContinuousSpace(extent=(100.0, 100.0), boundary='periodic'), [middle] * 200)
    walk = MovementInteraction('walk', target='walkers', step='levy', scale=0.5, exponent=1.5)
    trajectory = _run_movement(walkers, walk, 1)
    lengths = np.linalg.norm(np.asarray(trajectory.get_agents('walkers', 1).locations, dtype=float) - middle, axis=1)
    assert lengths.min() >= 0.5


def test_move_neighbor_steps_move_to_adjacent_cells() -> None:
    """Test that neighbour steps on a lattice move every walker to one of the four adjacent cells."""
    trajectory = _lattice_walk(5, MovementInteraction('walk', target='walkers'))
    locations = np.asarray([trajectory.get_agents('walkers', frame).locations for frame in range(6)], dtype=int)
    steps = np.abs(np.diff(locations, axis=0)).sum(axis=-1)
    assert np.all(steps == 1)


def test_move_neighbor_steps_follow_the_edges_of_a_network() -> None:
    """Test that neighbour steps on a network move every walker along an edge of the graph."""
    graph = nx.path_graph(6)
    walkers = _walkers(NetworkSpace(graph), [2, 3, 4])
    walk = MovementInteraction('walk', target='walkers')
    trajectory = _run_movement(walkers, walk, 10)
    nodes = np.asarray([trajectory.get_agents('walkers', frame).locations for frame in range(11)], dtype=int)
    assert np.all(np.abs(np.diff(nodes, axis=0)) == 1)


def test_move_charges_a_cost_for_every_step() -> None:
    """Test that every step takes the amount of the cost from the level of the walker."""
    trajectory = _lattice_walk(3, MovementInteraction('walk', target='walkers', cost=_cost(1.5)))
    assert trajectory.get_agents('walkers', 3).values['level'].tolist() == [5.5] * 4


def test_move_charges_a_function_for_every_step() -> None:
    """Test that every step runs a cost function of the walker and the system view."""

    def charge(walker, system):
        """Halve the level of a walker."""
        walker.level = walker.level / 2

    trajectory = _lattice_walk(2, MovementInteraction('walk', target='walkers', cost=charge))
    assert trajectory.get_agents('walkers', 2).values['level'].tolist() == [2.5] * 4


def test_move_without_probability_keeps_walkers_in_place() -> None:
    """Test that walkers whose step probability is zero never move or pay."""
    trajectory = _lattice_walk(5, MovementInteraction('walk', target='walkers', probability=0.0, cost=_cost(1.0)))
    assert np.all(np.asarray(trajectory.get_agents('walkers', 5).locations) == 4)
    assert trajectory.get_agents('walkers', 5).values['level'].tolist() == [10.0] * 4


def test_move_rate_draws_a_poisson_number_of_steps() -> None:
    """Test that walkers with a rate take a Poisson number of steps of that mean, as their spent level counts."""
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * 500, level=0.0)
    walk = MovementInteraction('walk', target='walkers', rate=2.0, cost=_cost(1.0))
    trajectory = _run_movement(walkers, walk, 10)
    steps = -trajectory.get_agents('walkers', 10).values['level']
    assert np.allclose(steps.mean(), 20.0, rtol=0.05, atol=0)
    assert np.allclose(steps.var(), 20.0, rtol=0.2, atol=0)


def test_move_condition_moves_only_the_agents_where_it_holds() -> None:
    """Test that only the walkers whose condition holds move."""
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * 2, level=[1.0, 0.0])
    walk = MovementInteraction('walk', target='walkers', condition=lambda walker, system: walker.level > 0)
    trajectory = _run_movement(walkers, walk, 1)
    locations = np.asarray(trajectory.get_agents('walkers', 1).locations)
    assert np.abs(locations - 4).sum(axis=1).tolist() == [1, 0]


def test_move_accept_rejects_every_step_of_zero_probability() -> None:
    """Test that an acceptance of zero keeps every walker in place."""
    walk = MovementInteraction('walk', target='walkers', accept=lambda walker, cell, system: 0.0)
    trajectory = _lattice_walk(3, walk)
    assert np.all(np.asarray(trajectory.get_agents('walkers', 3).locations) == 4)


def test_move_best_steps_climb_a_score() -> None:
    """Test that best steps move walkers up a score to its maximum and keep them there."""
    walk = MovementInteraction('walk', target='walkers', step='best', score=lambda walker, cell, system: cell[0])
    trajectory = _lattice_walk(6, walk, size=1)
    assert np.asarray(trajectory.get_agents('walkers', 4).locations).tolist() == [[8, 4]]


def test_move_exclusive_steps_never_share_a_cell() -> None:
    """Test that exclusive walkers on a crowded lattice never stand in one cell."""
    cells = [(row, column) for row in range(3) for column in range(3)][:6]
    walkers = _walkers(LatticeSpace((3, 3), metric='chebyshev'), cells)
    walk = MovementInteraction('walk', target='walkers', exclusive=True)
    trajectory = _run_movement(walkers, walk, 10)
    for frame in range(11):
        locations = {tuple(cell) for cell in np.asarray(trajectory.get_agents('walkers', frame).locations).tolist()}
        assert len(locations) == 6


def test_move_function_steps_go_to_the_returned_location() -> None:
    """Test that a step function moves every walker to the location it returns."""
    walk = MovementInteraction('walk', target='walkers', step=lambda walker, system: (0, 0))
    trajectory = _lattice_walk(1, walk)
    assert np.asarray(trajectory.get_agents('walkers', 1).locations).tolist() == [[0, 0]] * 4


def test_move_best_steps_with_vision_look_along_the_axes() -> None:
    """Test that a best step with a vision of 3 reaches the cell 3 away along an axis, the nearest among ties."""
    walk = MovementInteraction(
        'walk',
        target='walkers',
        step='best',
        score=lambda walker, cell, system: min(cell[0], 7),
        vision=3,
    )
    trajectory = _lattice_walk(2, walk, size=1)
    assert np.asarray(trajectory.get_agents('walkers', 1).locations).tolist() == [[7, 4]]
    assert np.asarray(trajectory.get_agents('walkers', 2).locations).tolist() == [[7, 4]]


def _ring_score(walker: object, cell: tuple[int, int], system: object) -> float:
    """Return 1 for the four cells two steps from the middle of the lattice along an axis, and 0 elsewhere."""
    return float(sorted((abs(cell[0] - 4), abs(cell[1] - 4))) == [0, 2])


def test_move_best_steps_with_vision_take_the_first_tied_cell_by_the_nearest_and_first_ties() -> None:
    """Test that a best step with a vision takes the first of the tied cells by the ties `'nearest'` and `'first'`."""
    for ties in ['nearest', 'first', None]:
        walk = MovementInteraction('walk', target='walkers', step='best', score=_ring_score, vision=2, ties=ties)
        trajectory = _lattice_walk(1, walk, size=20)
        assert {tuple(cell) for cell in np.asarray(trajectory.get_agents('walkers', 1).locations).tolist()} == {(6, 4)}


def test_move_best_steps_with_vision_draw_tied_cells_uniformly_by_the_random_ties() -> None:
    """Test that a best step with a vision and the ties `'random'` takes each tied cell equally often."""
    walk = MovementInteraction('walk', target='walkers', step='best', score=_ring_score, vision=2, ties='random')
    trajectory = _lattice_walk(1, walk, size=4000)
    cells, counts = np.unique(np.asarray(trajectory.get_agents('walkers', 1).locations), axis=0, return_counts=True)
    assert sorted(map(tuple, cells.tolist())) == [(2, 4), (4, 2), (4, 6), (6, 4)]
    np.testing.assert_allclose(counts / counts.sum(), [0.25] * 4, atol=0.03)


def test_move_member_schedule_charges_every_walker_in_its_activation() -> None:
    """Test that a movement of the member schedule moves every walker once and charges its cost."""
    walk = MovementInteraction('walk', target='walkers', cost=_cost(1.0), schedule='member')
    trajectory = _lattice_walk(3, walk)
    assert trajectory.get_agents('walkers', 3).values['level'].tolist() == [7.0] * 4


def test_check_rejects_invalid_arguments_of_movement() -> None:
    """Test that an unknown step, a bad rate, a best step without score, and bad functions are rejected."""
    for arguments in [
        {'schedule': 'parallel'},
        {'vision': 'far'},
        {'step': 'cauchy'},
        {'rate': 0.0},
        {'rate': True},
        {'step': 'best'},
        {'condition': 3},
        {'cost': 'level'},
        {'ties': 'last'},
    ]:
        with expect_error(ValidationError):
            MovementInteraction('walk', target='walkers', **arguments).prepare()


class StrollInteraction(MovementInteraction):
    """Stroll of every walker to a neighbouring cell, a movement whose role has a name of its own."""

    def __init__(
        self,
        label: str,
        *,
        strollers: Role,
        probability: float = 1.0,
        schedule: str = 'random-sequential',
    ) -> None:
        super().__init__(label, target=strollers, probability=probability, schedule=schedule)
        self.strollers = strollers

    def _get_role(self, role: str) -> str:
        """Return the strollers as the target."""
        return 'strollers' if role == 'target' else role


def test_move_subclass_resolves_its_own_role_name() -> None:
    """Test that a subclass that names its role otherwise moves its agents under both schedules."""
    for schedule in ['random-sequential', 'member']:
        trajectory = _lattice_walk(1, StrollInteraction('stroll', strollers='walkers', schedule=schedule))
        assert [int(abs(cell - 4).sum()) for cell in trajectory.get_agents('walkers', 1).locations] == [1, 1, 1, 1]


def test_get_parameter_reads_a_renamed_move_probability() -> None:
    """Test that a walk that names its move probability `boldness` moves as the plain walk with that probability."""
    plain = _lattice_walk(10, MovementInteraction('walk', target='walkers', probability=0.3), size=50)
    bold = _lattice_walk(10, BoldWalkInteraction('walk', target='walkers', boldness=0.3), size=50)
    np.testing.assert_array_equal(plain.get_agents('walkers', 10).locations, bold.get_agents('walkers', 10).locations)


def test_get_parameter_value_reads_a_fixed_move_probability() -> None:
    """Test that a walk that fixes its move probability to 1 without a parameter moves every walker every step."""
    trajectory = _lattice_walk(1, SureWalkInteraction('walk', target='walkers'), size=50)
    locations = np.asarray(trajectory.get_agents('walkers', 1).locations)
    assert (np.abs(locations - 4).sum(axis=1) == 1).all()


def test_step_refuses_an_unknown_value_and_lists_what_it_takes() -> None:
    """Test that a step refuses a value that is no name and no function, and lists its names and functions."""
    with expect_error(ValidationError, r'Unknown step .*a function'):
        MovementInteraction('a', target='b', step=object()).prepare()


def test_move_functions_read_the_parameters_of_the_interaction() -> None:
    """Test that a cost reads a parameter of the movement, which `set_params` changes."""

    def pay(walker, system):
        """Take the fare of the movement from the level of a walker."""
        walker.level -= system.get_parameter('fare')

    walk = MovementInteraction('walk', target='walkers', cost=pay, params={'fare': 1.5})
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * 2)
    system = System(elements=[walkers], interactions=[walk], random_state=0)
    assert system.prepare().simulate(2).get_agents('walkers', 2).values['level'].tolist() == [7.0, 7.0]
    system.set_params(walk__fare=0.5)
    assert system.prepare().simulate(2).get_agents('walkers', 2).values['level'].tolist() == [9.0, 9.0]


check_system(BoidsSystem(n_boids=150, size=40.0, random_state=0))

run = (
    BoidsSystem(random_state=0)
    .prepare()
    .system_.set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101.0))
)
assert _polarization(run, 0) < 0.3
assert _polarization(run, 100) > 0.7

built = (
    BoidsSystem(
        n_dim=3,
        n_boids=50,
        size=20.0,
        radius=6.0,
        cohesion=0.0,
        separation=0.0,
        alignment=0.1,
        random_state=0,
    )
    .prepare()
    .system_
)
run = built.set_params(random_state=0).prepare().simulate(horizon=np.arange(201.0))
assert _polarization_3d(run, 0) < 0.3
assert _polarization_3d(run, 200) > 0.9
depths = run.get_agents('flock', 200).locations[:, 2]
assert run.get_agents('flock', 200).locations.shape == (50, 3)
assert np.ptp(depths) > built.space.extent[2] / 2

values = {'velocity': np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])}
locations = [(1.0, 1.0, 9.5), (2.0, 2.0, 2.0)]
snapshot = _velocities(values, locations, [SpatialFlightInteraction('flight', target='flock')])
np.testing.assert_allclose(snapshot.locations, [[1.0, 1.0, 0.5], [3.0, 2.0, 2.0]])

values = {'velocity': np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])}
heading = HeadingInteraction('heading', target='flock', cohesion=0.0, separation=0.0, alignment=0.5)
locations = [(5.0, 5.0, 4.0), (5.0, 5.0, 6.0)]
velocities = _get_velocity(_velocities(values, locations, [heading]).values)
assert velocities[0][2] > 0.0
assert velocities[1][0] > 0.0
assert np.linalg.norm(velocities, axis=1).max() <= 1.0 + 1e-12
assert np.linalg.norm(velocities, axis=1).min() >= 0.5

values = {'velocity': np.array([[0.5, 0.0, 0.0]] * 2)}
far = HeadingInteraction('heading', target='flock', cohesion=0.1, separation=0.0, alignment=0.0)
locations = [(5.0, 5.0, 3.0), (5.0, 5.0, 6.0)]
velocities = _get_velocity(_velocities(values, locations, [far]).values)
assert abs(velocities[0][2] + velocities[1][2]) <= 0.5 * abs(velocities[1][2])
assert min(velocities[0][2], -velocities[1][2]) > 0.0
close = HeadingInteraction('heading', target='flock', cohesion=0.0, separation=0.5, alignment=0.0)
locations = [(5.0, 5.0, 4.8), (5.0, 5.0, 5.2)]
velocities = _get_velocity(_velocities(values, locations, [close]).values)
assert velocities[0][2] < 0.0
assert velocities[1][2] > 0.0

values = {'velocity': np.array([[0.6, 0.0, 0.0]])}
lone = _velocities(values, [(5.0, 5.0, 5.0)], [HeadingInteraction('heading', target='flock')]).values
np.testing.assert_allclose(_get_velocity(lone), [[0.6, 0.0, 0.0]])

torus = ContinuousSpace(extent=(30.0, 30.0), boundary='periodic')
flock = BoidElement(
    'flock',
    x=[29.6, 0.4],
    y=[1.0, 1.0],
    values={"x'": [0.5, 0.0], "y'": [0.0, 0.5]},
    n_members=2,
    space=torus,
)
built = System(
    elements=[flock],
    interactions=[FlockingInteraction('flocking', target='flock', cohesion=0.1, separation=0.5, alignment=0.0)],
    space=torus,
    random_state=0,
)
snapshot = built.prepare().simulate(horizon=1).get_agents('flock', 1)
found = np.stack([snapshot.values["x'"], snapshot.values["y'"]], axis=1)
pull = (0.1 - 0.5) * np.array([0.8, 0.0])
steered = [np.array([0.5, 0.0]) + pull, np.array([0.0, 0.5]) - pull]
expected = [vector * max(np.hypot(*vector), 0.5) / np.hypot(*vector) for vector in steered]
np.testing.assert_allclose(found, expected)

flock = BoidElement(
    'flock',
    x=[29.5, 1.0],
    y=[1.0, 2.0],
    values={"x'": [1.0, -2.0], "y'": [0.5, 0.0]},
    n_members=2,
    space=torus,
)
built = System(
    elements=[flock],
    interactions=[FlightInteraction('flight', target='flock')],
    space=torus,
    random_state=0,
)
snapshot = built.prepare().simulate(horizon=1).get_agents('flock', 1)
np.testing.assert_allclose(snapshot.locations, [[0.5, 1.5], [29.0, 2.0]])

test_move_gaussian_steps_spread_as_diffusion()
test_move_levy_steps_are_at_least_the_scale()
test_move_neighbor_steps_move_to_adjacent_cells()
test_move_neighbor_steps_follow_the_edges_of_a_network()
test_move_charges_a_cost_for_every_step()
test_move_charges_a_function_for_every_step()
test_move_without_probability_keeps_walkers_in_place()
test_move_rate_draws_a_poisson_number_of_steps()
test_move_condition_moves_only_the_agents_where_it_holds()
test_move_accept_rejects_every_step_of_zero_probability()
test_move_best_steps_climb_a_score()
test_move_exclusive_steps_never_share_a_cell()
test_move_function_steps_go_to_the_returned_location()
test_move_best_steps_with_vision_look_along_the_axes()
test_move_best_steps_with_vision_take_the_first_tied_cell_by_the_nearest_and_first_ties()
test_move_best_steps_with_vision_draw_tied_cells_uniformly_by_the_random_ties()
test_move_member_schedule_charges_every_walker_in_its_activation()
test_check_rejects_invalid_arguments_of_movement()
test_move_subclass_resolves_its_own_role_name()
test_get_parameter_reads_a_renamed_move_probability()
test_get_parameter_value_reads_a_fixed_move_probability()
test_step_refuses_an_unknown_value_and_lists_what_it_takes()
test_move_functions_read_the_parameters_of_the_interaction()
