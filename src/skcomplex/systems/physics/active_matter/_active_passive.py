"""Flocking of active agents among passive ones.

The agents combine self-propulsion, flocking, noise, and a soft repulsion between all.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo, sqrt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.interactions import Interaction
from ....core.components.laws import NoiseLaw, RateLaw
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from ....core.engine.backends import BaseBackend, NumbaBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ...general.elements import PointElement

SOFTENING = 1e-12
SMALLEST_GROUP = 2
TIME_STEP = 0.01
ACTIVE_AGENT, PASSIVE_AGENT = 1.0, 0.0


class FlockingAgentElement(PointElement):
    """Agent of a crowd, a point whose propulsion holds whether it is active or passive.

    Args:
        label:
            The label of the agent or the group.

        x:
            The initial position.

        values:
            Further values by name, such as the starting velocity `"x'"`.

        n_members:
            The number of agents, or `None` for one.

        space:
            The continuous space of the agents, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import FlockingAgentElement
        >>> FlockingAgentElement('agent', x=[0.5, 0.5]).label
        'agent'
    """

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = 0.0,
        *,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, values=values, n_members=n_members, space=space)


class SoftRepulsionInteraction(Interaction):
    """Soft repulsion of agents of radius `radius` that overlap.

    Two agents closer than `2 radius` push each other apart along their line of centres with the force
    `epsilon (1 - r / (2 radius))^exponent`, the slope of the energy `epsilon 2 radius (1 - r / (2 radius))^(exponent +
    1) / (exponent + 1)`. It is the contact of soft discs, of cells in a tissue, or of people in a dense crowd, and the
    radius is the one the agents are drawn with.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents, whose value is `x`.

        epsilon:
            The strength of the repulsion.

        exponent:
            The exponent of the overlap.

        radius:
            The radius of an agent.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import SoftRepulsionInteraction
        >>> SoftRepulsionInteraction('repulsion', target='agents', radius=0.5).radius
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        exponent: Annotated[float, RealSet.closed_open(0, oo)] = 2.5,
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon
        self.exponent = exponent
        self.radius = radius

    @staticmethod
    def _get_energy(r: Expression, *, epsilon: Expression, radius: Expression, exponent: Expression) -> Expression:
        """Return the energy of the soft repulsion between two agents at the distance `r`."""
        overlap = 1 - r / (2 * radius)
        return epsilon * 2 * radius * overlap ** (exponent + 1) / (exponent + 1)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the push of every agent by the agents that overlap it.

        The push of one agent is minus the slope of the energy along the line of centres, summed over the agents
        within two radii.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x = s.target.x
        separation = x - s.target.other.x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = self._get_energy(distance, epsilon=s.epsilon, radius=s.radius, exponent=s.exponent)
        slope = SR(energy).diff(distance).subs({distance: r})
        push = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': 2 * self.radius}))
        self.laws_ = [RateLaw(x.diff(s.t, 2), push)]


class TargetSpeedInteraction(Interaction):
    """Propulsion towards a target speed with a random force, which only active agents feel at full strength.

    Every agent feels `mu (active v0 - |v|) v / |v|` on its velocity `v = x'`, so active agents speed up to `v0` and
    passive ones slow to rest, and a random force of amplitude `active eta`. It is a self-propelled bacterium among
    dead ones, a walking pedestrian among standing ones, or a running fan in a crowd.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents, whose value is `x`.

        mu:
            The strength of the propulsion.

        v0:
            The target speed of the active agents.

        eta:
            The amplitude of the random force on an active agent.

        active:
            The mark of every agent, 1 for an active agent or 0 for a passive one.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import TargetSpeedInteraction
        >>> TargetSpeedInteraction('propulsion', target='agents', v0=0.5).v0
        0.5
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 10.0,
        v0: float = 0.02,
        eta: float = 0.0,
        active: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([PASSIVE_AGENT, ACTIVE_AGENT])] = (
            ACTIVE_AGENT
        ),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.v0 = v0
        self.eta = eta
        self.active = active

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propulsion and the random force on the velocity of the agents.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x = s.target.x
        velocity = x.diff(t)
        speed = sqrt(velocity.dot_product(velocity) + SOFTENING)
        self.laws_ = [
            RateLaw(x.diff(t, 2), velocity * (s.mu * (s.active * s.v0 - speed) / speed)),
            NoiseLaw(x.diff(t, 2), s.active * s.eta),
        ]


class VelocityFlockingInteraction(Interaction):
    """Flocking force of size `alpha` along the summed velocities of the neighbours, felt by active agents.

    The force is `active alpha V / |V|`, with `V` the sum of the velocities `x'` of the other agents within `reach`. It
    is the alignment of birds in a flock, of fish in a school, or of marching locusts.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents, whose value is `x`.

        alpha:
            The size of the flocking force.

        reach:
            The radius within which an agent reads the velocities of the others.

        activity:
            The label of the interaction that holds the mark `active` of every agent, such as a
            `TargetSpeedInteraction`, or `None` for a force that every agent feels.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import VelocityFlockingInteraction
        >>> VelocityFlockingInteraction('flocking', target='agents', reach=0.2).reach
        0.2
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: float = 1.0,
        reach: float = 0.1,
        activity: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.reach = reach
        self.activity = activity

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flocking force on the velocity of the agents.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x = s.target.x
        summed = neighbors(s.target.other.x.diff(t), neighborhood=Neighborhood('radius', {'radius': self.reach}))
        active = 1 if self.activity is None else getattr(s, self.activity).active
        force = summed * (active * s.alpha / sqrt(summed.dot_product(summed) + SOFTENING))
        self.laws_ = [RateLaw(x.diff(t, 2), force)]


class ActivePassiveFlockingSystem(BaseSystem):
    """The active and passive agents of Charbonneau (2017) in a periodic box.

    The system is that of section 10.4.

    All agents repel each other within `2 r_0` with the force `epsilon (1 - r / (2 r_0))^exponent`, and all feel the
    force `mu (v_t - |v|) v / |v|`, with the target speed `v_t = v0` for an active agent and 0 for a passive one. An
    active agent also feels the flocking force `alpha V / |V|`, with `V` the sum of the velocities of the agents of both
    kinds within the flocking radius, itself excluded, and a random force. Agents start at uniform random positions with
    velocity components uniform up to `initial_speed`. The defaults are those of figure 10.7 at the compactness `C = pi
    N r_0^2 / size^2 = 0.672`. The values `exponent=2.5`, `epsilon=100`, `mu=0.05`, `radius=1`, `flocking_radius=4`, and
    `v0=1` are those of Silverberg et al. (2013). The system has the group `agents` that holds the active agents first,
    the positions `agents.x`, the velocities `agents.x'`, the marks `propulsion.active`, and the observables
    `polarization`, `active_distance`, and `passive_distance`.

    Args:
        n_agents:
            The number of agents.

        n_active:
            The number of active agents.

        size:
            The side of the periodic box.

        radius:
            The radius `r_0` of an agent, so agents overlap below the distance `2 r_0`.

        epsilon:
            The strength of the repulsion.

        exponent:
            The exponent of the repulsion.

        flocking_radius:
            The radius within which an active agent reads the velocities of the others.

        alpha:
            The size of the flocking force on an active agent, 0 for no flocking.

        v0:
            The target speed of the active agents.

        mu:
            The strength of the propulsion.

        eta:
            The half-width of the uniform random force per step of the book. The noise is a Wiener process with the
            same variance per step, of amplitude `eta sqrt(time_step / 3)`.

        time_step:
            The step of the solver that `eta` refers to.

        initial_speed:
            The largest size of a component of an initial velocity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem: `'auto'` for Euler-Maruyama with the step `time_step`, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for Numba, the name of a backend, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The number of active agents is not between 1 and `n_agents`.

    References:
        - Charbonneau 2017
        - Silverberg et al. 2013

    Examples:
        >>> from skcomplex.systems.physics.active_matter import ActivePassiveFlockingSystem
        >>> [element.label for element in ActivePassiveFlockingSystem(n_agents=114).prepare().system_.elements]
        ['agents']
    """

    _topics = ('active matter', 'sde', 'flocking', 'phase separation', 'pair interaction')

    @staticmethod
    def _get_velocity_x(member: SimpleNamespace) -> Expression:
        """Return the first velocity component of a member when active, and 0 otherwise."""
        return member.propulsion.active * member.x.diff(member.t)[0]

    @staticmethod
    def _get_velocity_y(member: SimpleNamespace) -> Expression:
        """Return the second velocity component of a member when active, and 0 otherwise."""
        return member.propulsion.active * member.x.diff(member.t)[1]

    @staticmethod
    def _get_speed(member: SimpleNamespace) -> Expression:
        """Return the speed of a member when active, and 0 otherwise."""
        velocity = member.x.diff(member.t)
        return member.propulsion.active * sqrt(velocity.dot_product(velocity))

    @staticmethod
    def _get_polarization(s: SimpleNamespace) -> Expression:
        """Return the modulus of the mean active velocity over the mean active speed."""
        return sqrt(s.velocity_x**2 + s.velocity_y**2) / s.mean_speed

    @staticmethod
    def _get_mean_distance(t: float, values: Mapping[str, object], *, mark: float, size: float) -> float:
        """Return the mean distance between the agents of a mark in a periodic box.

        The distance is 0 for fewer than two agents.
        """
        del t
        positions = np.asarray(values['agents.x'], dtype=float)[np.asarray(values['propulsion.active']) == mark]
        count = len(positions)
        if count < SMALLEST_GROUP:
            return 0.0
        separations = positions[:, None, :] - positions[None, :, :]
        separations -= size * np.round(separations / size)
        distances: Array = np.sqrt((separations**2).sum(axis=-1))
        return float(distances.sum() / (count * (count - 1)))

    def __init__(
        self,
        *,
        n_agents: int = 342,
        n_active: int = 45,
        size: float = 1.0,
        radius: float = 0.025,
        epsilon: float = 25.0,
        exponent: float = 1.5,
        flocking_radius: float = 0.1,
        alpha: float = 1.0,
        v0: float = 0.02,
        mu: float = 10.0,
        eta: float = 0.1,
        time_step: float = TIME_STEP,
        initial_speed: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 50.0,
        dt: float | None = 0.5,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_agents = n_agents
        self.n_active = n_active
        self.size = size
        self.radius = radius
        self.epsilon = epsilon
        self.exponent = exponent
        self.flocking_radius = flocking_radius
        self.alpha = alpha
        self.v0 = v0
        self.mu = mu
        self.eta = eta
        self.time_step = time_step
        self.initial_speed = initial_speed

    @staticmethod
    def _get_observables(system: System) -> list[Observable]:
        """Return the observables of the agents.

        They are the velocity of the active agents, their polarization, and the mean distance within each kind.
        """
        if not isinstance(system.space, ContinuousSpace):
            error_msg = (
                'The observables of `ActivePassiveFlockingSystem` read the periodic box of its continuous space.'
            )
            raise ValidationError(error_msg)
        size = float(system.space.extent[0])
        return [
            Observable('velocity_x', ActivePassiveFlockingSystem._get_velocity_x, group='agents'),
            Observable('velocity_y', ActivePassiveFlockingSystem._get_velocity_y, group='agents'),
            Observable('mean_speed', ActivePassiveFlockingSystem._get_speed, group='agents'),
            Observable('polarization', ActivePassiveFlockingSystem._get_polarization),
            Observable(
                'active_distance',
                function=functools.partial(
                    ActivePassiveFlockingSystem._get_mean_distance,
                    mark=ACTIVE_AGENT,
                    size=size,
                ),
            ),
            Observable(
                'passive_distance',
                function=functools.partial(
                    ActivePassiveFlockingSystem._get_mean_distance,
                    mark=PASSIVE_AGENT,
                    size=size,
                ),
            ),
        ]

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of active agents is not between 1 and `n_agents`.
        """
        super()._check()
        if not 1 <= self.n_active <= self.n_agents:
            error_msg = (
                f'The n_active of {self._get_owner()} is {self.n_active!r} among {self.n_agents} agents. Give at least '
                'one, and at most all.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the active and passive agents at random places and velocities in a periodic box."""
        rng = check_random_state(self.random_state)
        box = ContinuousSpace(extent=(self.size, self.size), boundary='periodic')
        agents = FlockingAgentElement(
            'agents',
            x=rng.uniform(0.0, self.size, (self.n_agents, 2)),
            values={"x'": rng.uniform(-self.initial_speed, self.initial_speed, (self.n_agents, 2))},
            n_members=self.n_agents,
            space=box,
        )
        interactions = [
            SoftRepulsionInteraction(
                'repulsion',
                target='agents',
                epsilon=self.epsilon,
                exponent=self.exponent,
                radius=self.radius,
            ),
            TargetSpeedInteraction(
                'propulsion',
                target='agents',
                mu=self.mu,
                v0=self.v0,
                eta=self.eta * math.sqrt(self.time_step / 3),
                active=np.where(np.arange(self.n_agents) < self.n_active, ACTIVE_AGENT, PASSIVE_AGENT),
            ),
            VelocityFlockingInteraction(
                'flocking',
                target='agents',
                alpha=self.alpha,
                reach=self.flocking_radius,
                activity='propulsion',
            ),
        ]
        system = System(
            self.label,
            elements=[agents],
            interactions=interactions,
            space=box,
            solver=SDESolver(dt=self.time_step),
            backend=NumbaBackend(),
        )
        return system.set_params(observables=tuple(self._get_observables(system)))
