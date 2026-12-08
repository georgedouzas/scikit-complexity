"""Flocks and swarms that move together."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, exp, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw, UpdateLaw
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.agents import MovementInteraction
from ...general.elements import PointElement
from ._zones import ZoneCouplingInteraction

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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import BoidElement
        >>> BoidElement('flock', x=5.0, y=5.0, values={"x'": 1.0, "y'": 0.0}, n_members=10).n_members
        10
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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import SpatialBoidElement
        >>> SpatialBoidElement('flock', n_members=10).n_members
        10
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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import FlightInteraction
        >>> FlightInteraction('flight', target='flock').schedule
        'member'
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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import FlockingInteraction
        >>> [radius[0] for radius in FlockingInteraction('flocking', target='flock').radii]
        ['radius', 'separation_radius', 'radius']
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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import HeadingInteraction
        >>> HeadingInteraction('heading', target='flock').target
        'flock'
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


class MorsePotentialInteraction(Interaction):
    """Attraction at long range and repulsion at short range.

    The potential is `U(r) = C_r exp(-r / l_r) - C_a exp(-r / l_a)`, and every member feels the force `-U'(r)` along
    the line of centres from each member within the cutoff, `x_i'' += sum_j -U'(r_ij) (x_i - x_j) / r_ij`. It holds a
    flock of birds, a school of fish, or a swarm of robots together at a spacing.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of members.

        cutoff:
            The distance beyond which pairs do not interact.

        C_a:
            The strength of the attraction.

        l_a:
            The range of the attraction.

        C_r:
            The strength of the repulsion.

        l_r:
            The range of the repulsion.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import MorsePotentialInteraction
        >>> MorsePotentialInteraction('flocking', target='birds', cutoff=10.0).l_a
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1.0,
        C_a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        l_a: Annotated[float, RealSet.open(0, oo)] = 2.0,
        C_r: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        l_r: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.C_a = C_a
        self.l_a = l_a
        self.C_r = C_r
        self.l_r = l_r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the force of the members within the cutoff on every member.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, x = context, context.target.x
        separation = x - s.target.other.x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = s.C_r * exp(-distance / s.l_r) - s.C_a * exp(-distance / s.l_a)
        slope = energy.diff(distance).subs({distance: r})
        force = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))
        self.laws_ = [RateLaw(x.diff(s.t, 2), force)]


class SelfPropulsionInteraction(Interaction):
    """Rayleigh self-propulsion, `x'' = (alpha - beta |x'|²) x'`, which drives points to the speed `sqrt(alpha / beta)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or group.

        alpha:
            The propulsion.

        beta:
            The friction at high speed.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import SelfPropulsionInteraction
        >>> SelfPropulsionInteraction('flight', target='birds', alpha=1.5).alpha
        1.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propulsion of the velocity of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x = s.target.x
        velocity = x.diff(t)
        self.laws_ = [RateLaw(x.diff(t, 2), (s.alpha - s.beta * velocity.dot_product(velocity)) * velocity)]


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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import SpatialFlightInteraction
        >>> SpatialFlightInteraction('flight', target='flock').schedule
        'member'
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

    `simulate()` runs to time 100 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import BoidsSystem
        >>> BoidsSystem(n_boids=10, random_state=0).prepare().system_.elements[0].n_members
        10
        >>> BoidsSystem(n_dim=3, n_boids=10, size=20.0, random_state=0).prepare().system_.space.extent
        (20.0, 20.0, 20.0)
    """

    _horizon = np.arange(101.0)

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


class BirdSwarmSystem(BaseSystem):
    """A swarm of self-propelled birds held together by a pair potential.

    The potential attracts far and repels near.

    Every bird is driven to the speed `sqrt(alpha / beta)` and feels the Morse-type potential of every other bird, so
    the swarm stays together and organizes into a flock or a rotating mill. The system has the positions `birds.x` and
    the velocities `birds.x'`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_birds:
            The number of birds.

        alpha:
            The propulsion.

        beta:
            The friction at high speed.

        C_a:
            The strength of the attraction.

        l_a:
            The range of the attraction.

        C_r:
            The strength of the repulsion.

        l_r:
            The range of the repulsion.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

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
        - D'Orsogna et al. 2006
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import BirdSwarmSystem
        >>> BirdSwarmSystem(n_birds=5, random_state=0).prepare().system_.elements[0].n_members
        5
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('swarms', 'particles', 'active matter', 'self-propulsion')

    def __init__(
        self,
        *,
        n_birds: int = 30,
        alpha: float = 1.0,
        beta: float = 0.5,
        C_a: float = 1.0,
        l_a: float = 2.0,
        C_r: float = 2.0,
        l_r: float = 0.5,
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
        self.n_birds = n_birds
        self.alpha = alpha
        self.beta = beta
        self.C_a = C_a
        self.l_a = l_a
        self.C_r = C_r
        self.l_r = l_r

    def _build_system(self) -> System:
        """Return the birds at random places and velocities held together by a pair potential."""
        rng = check_random_state(self.random_state)
        positions, velocities = rng.uniform(-3.0, 3.0, (self.n_birds, 2)), rng.normal(0.0, 1.0, (self.n_birds, 2))
        plane = ContinuousSpace(n_dim=2)
        birds = PointElement('birds', x=positions, values={"x'": velocities}, n_members=self.n_birds, space=plane)
        potential = MorsePotentialInteraction(
            'flocking',
            target='birds',
            cutoff=10 * self.l_a,
            C_a=self.C_a,
            l_a=self.l_a,
            C_r=self.C_r,
            l_r=self.l_r,
        )
        flight = SelfPropulsionInteraction('flight', target='birds', alpha=self.alpha, beta=self.beta)
        return System(self.label, elements=[birds], interactions=[potential, flight], space=plane)
