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


class FlockingAgentElement(PointElement):
    """Agent of a crowd, a point with a position and a velocity.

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
    """Propulsion towards a target speed with a random force, each of its own size for every agent.

    Every agent feels `mu (v0 - |v|) v / |v|` on its velocity `v = x'`, so it speeds up or slows down to its target
    speed `v0`, and a random force of amplitude `eta`. An agent with `v0 = 0` and `eta = 0` is passive and slows to
    rest. It is a self-propelled bacterium among dead ones, a walking pedestrian among standing ones, or a running fan
    in a calm crowd.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents, whose value is `x`.

        mu:
            The strength of the propulsion, one number for every agent or one value per agent.

        v0:
            The target speed, one number for every agent or one value per agent.

        eta:
            The amplitude of the random force, one number for every agent or one value per agent.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import TargetSpeedInteraction
        >>> TargetSpeedInteraction('propulsion', target='agents', v0=0.5).v0
        0.5
        >>> TargetSpeedInteraction('propulsion', target='agents', v0=[0.02, 0.0], eta=[0.1, 0.0]).eta
        [0.1, 0.0]
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 10.0,
        v0: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.02,
        eta: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.v0 = v0
        self.eta = eta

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
            RateLaw(x.diff(t, 2), velocity * (s.mu * (s.v0 - speed) / speed)),
            NoiseLaw(x.diff(t, 2), s.eta),
        ]


class VelocityFlockingInteraction(Interaction):
    """Flocking force of size `alpha` along the summed velocities of the neighbours, of its own size for every agent.

    The force is `alpha V / |V|`, with `V` the sum of the velocities `x'` of the other agents within `reach`, so an
    agent with `alpha = 0` does not flock. It is the alignment of birds in a flock, of fish in a school, or of marching
    locusts.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents, whose value is `x`.

        alpha:
            The size of the flocking force, one number for every agent or one value per agent.

        reach:
            The radius within which an agent reads the velocities of the others.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import VelocityFlockingInteraction
        >>> VelocityFlockingInteraction('flocking', target='agents', reach=0.2).reach
        0.2
        >>> VelocityFlockingInteraction('flocking', target='agents', alpha=[1.0, 0.0]).alpha
        [1.0, 0.0]
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        reach: float = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.reach = reach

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
        force = summed * (s.alpha / sqrt(summed.dot_product(summed) + SOFTENING))
        self.laws_ = [RateLaw(x.diff(t, 2), force)]


class ActivePassiveFlockingSystem(BaseSystem):
    """The active and passive agents of Charbonneau (2017) in a periodic box.

    The system is that of section 10.4, and with its second population that of section 10.5.

    All agents repel each other within `2 r_0` with the force `epsilon (1 - r / (2 r_0))^exponent`, and all feel the
    force `mu (v0 - |v|) v / |v|` towards the target speed `v0` of their population. They also feel the flocking force
    `alpha V / |V|`, with `V` the sum of the velocities of the agents of both populations within the flocking radius,
    itself excluded, and a random force of amplitude `eta`. The first `n_active` agents form the first population, of
    the parameters `alpha`, `v0`, `mu`, and `eta`, and the others the second, of the parameters `passive_alpha`,
    `passive_v0`, `passive_mu`, and `passive_eta`. The defaults of the second population are those of the passive
    agents of section 10.4, which neither move by themselves nor flock nor feel noise. Section 10.5 gives them their own
    motion instead: the first population is the calm crowd, `(alpha, v0, eta) = (1, 0.02, 0.1)`, and the second the
    panicked agents, `(passive_alpha, passive_v0, passive_eta) = (0.1, 0.05, 10)`.

    Agents start at uniform random positions with velocity components uniform up to `initial_speed`. The defaults are
    those of figure 10.7 at the compactness `C = pi N r_0^2 / size^2 = 0.672`. The values `exponent=2.5`,
    `epsilon=100`, `mu=0.05`, `radius=1`, `flocking_radius=4`, and `v0=1` are those of Silverberg et al. (2013). The
    system has the group `agents` that holds the first population first, the positions `agents.x`, the velocities
    `agents.x'`, the parameters per agent `propulsion.mu`, `propulsion.v0`, `propulsion.eta`, and `flocking.alpha`, and
    the observables `velocity_x`, `velocity_y`, `mean_speed`, and `polarization` of the first population and
    `active_distance` and `passive_distance` of each.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_agents:
            The number of agents.

        n_active:
            The number of agents of the first population, the active agents of section 10.4.

        size:
            The side of the periodic box.

        radius:
            The radius `r_0` of an agent, so agents overlap below the distance `2 r_0`.

        epsilon:
            The strength of the repulsion.

        exponent:
            The exponent of the repulsion.

        flocking_radius:
            The radius within which an agent reads the velocities of the others.

        alpha:
            The size of the flocking force on an agent of the first population, 0 for no flocking.

        v0:
            The target speed of the first population.

        mu:
            The strength of the propulsion of the first population.

        eta:
            The half-width of the uniform random force per step of the book on the first population. The noise is a
            Wiener process with the same variance per step, of amplitude `eta sqrt(time_step / 3)`.

        passive_alpha:
            The size of the flocking force on an agent of the second population, 0 for no flocking.

        passive_v0:
            The target speed of the second population, 0 for agents that slow to rest.

        passive_mu:
            The strength of the propulsion of the second population, or `None` for `mu`.

        passive_eta:
            The half-width of the uniform random force per step of the book on the second population, scaled as `eta`.

        time_step:
            The step of the solver that `eta` and `passive_eta` refer to.

        initial_speed:
            The largest size of a component of an initial velocity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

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
            The number of agents of the first population is not between 0 and `n_agents`.

    References:
        - Charbonneau 2017
        - Silverberg et al. 2013

    Examples:
        >>> from skcomplex.systems.physics.active_matter import ActivePassiveFlockingSystem
        >>> [element.label for element in ActivePassiveFlockingSystem(n_agents=114).prepare().system_.elements]
        ['agents']

        The calm and panicked crowd of section 10.5, with one agent in ten panicked:

        >>> crowd = ActivePassiveFlockingSystem(
        ...     n_agents=100, n_active=90, passive_alpha=0.1, passive_v0=0.05, passive_eta=10.0
        ... ).prepare()
        >>> crowd.system_.get_params()['propulsion__v0'][88:92].tolist()
        [0.02, 0.02, 0.05, 0.05]
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('active matter', 'sde', 'flocking', 'phase separation', 'pair interaction')

    @staticmethod
    def _get_velocity(t: float, values: Mapping[str, object], *, n_active: int, axis: int) -> float:
        """Return a velocity component of the first population summed and divided by the number of all agents."""
        del t
        velocities = np.asarray(values["agents.x'"], dtype=float)
        return float(velocities[:n_active, axis].sum() / len(velocities))

    @staticmethod
    def _get_speed(t: float, values: Mapping[str, object], *, n_active: int) -> float:
        """Return the speeds of the first population summed and divided by the number of all agents."""
        del t
        velocities = np.asarray(values["agents.x'"], dtype=float)
        return float(np.sqrt((velocities[:n_active] ** 2).sum(axis=-1)).sum() / len(velocities))

    @staticmethod
    def _get_polarization(t: float, values: Mapping[str, object], *, n_active: int) -> float:
        """Return the modulus of the summed velocity of the first population over its summed speed.

        The polarization is 0 for an empty or resting first population.
        """
        del t
        velocities = np.asarray(values["agents.x'"], dtype=float)[:n_active]
        speed = np.sqrt((velocities**2).sum(axis=-1)).sum()
        if speed == 0.0:
            return 0.0
        return float(np.sqrt((velocities.sum(axis=0) ** 2).sum()) / speed)

    @staticmethod
    def _get_mean_distance(t: float, values: Mapping[str, object], *, n_active: int, first: bool, size: float) -> float:
        """Return the mean distance between the agents of one population in a periodic box.

        The distance is 0 for fewer than two agents.
        """
        del t
        positions = np.asarray(values['agents.x'], dtype=float)
        positions = positions[:n_active] if first else positions[n_active:]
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
        passive_alpha: float = 0.0,
        passive_v0: float = 0.0,
        passive_mu: float | None = None,
        passive_eta: float = 0.0,
        time_step: float = TIME_STEP,
        initial_speed: float = 1.0,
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
        self.passive_alpha = passive_alpha
        self.passive_v0 = passive_v0
        self.passive_mu = passive_mu
        self.passive_eta = passive_eta
        self.time_step = time_step
        self.initial_speed = initial_speed

    @staticmethod
    def _get_observables(system: System, n_active: int) -> list[Observable]:
        """Return the observables of the agents.

        They are the velocity of the first population, its polarization, and the mean distance within each population.
        """
        if not isinstance(system.space, ContinuousSpace):
            error_msg = (
                'The observables of `ActivePassiveFlockingSystem` read the periodic box of its continuous space.'
            )
            raise ValidationError(error_msg)
        size = float(system.space.extent[0])
        cls = ActivePassiveFlockingSystem
        return [
            Observable('velocity_x', function=functools.partial(cls._get_velocity, n_active=n_active, axis=0)),
            Observable('velocity_y', function=functools.partial(cls._get_velocity, n_active=n_active, axis=1)),
            Observable('mean_speed', function=functools.partial(cls._get_speed, n_active=n_active)),
            Observable('polarization', function=functools.partial(cls._get_polarization, n_active=n_active)),
            Observable(
                'active_distance',
                function=functools.partial(cls._get_mean_distance, n_active=n_active, first=True, size=size),
            ),
            Observable(
                'passive_distance',
                function=functools.partial(cls._get_mean_distance, n_active=n_active, first=False, size=size),
            ),
        ]

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of agents of the first population is not between 0 and `n_agents`.
        """
        super()._check()
        if not 0 <= self.n_active <= self.n_agents:
            error_msg = (
                f'The n_active of {self._get_owner()} is {self.n_active!r} among {self.n_agents} agents. Give a number '
                'with 0 <= n_active <= n_agents.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the two populations of agents at random places and velocities in a periodic box."""
        rng = check_random_state(self.random_state)
        box = ContinuousSpace(extent=(self.size, self.size), boundary='periodic')
        agents = FlockingAgentElement(
            'agents',
            x=rng.uniform(0.0, self.size, (self.n_agents, 2)),
            values={"x'": rng.uniform(-self.initial_speed, self.initial_speed, (self.n_agents, 2))},
            n_members=self.n_agents,
            space=box,
        )
        first = np.arange(self.n_agents) < self.n_active
        scale = math.sqrt(self.time_step / 3)
        passive_mu = self.mu if self.passive_mu is None else self.passive_mu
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
                mu=np.where(first, self.mu, passive_mu),
                v0=np.where(first, self.v0, self.passive_v0),
                eta=np.where(first, self.eta * scale, self.passive_eta * scale),
            ),
            VelocityFlockingInteraction(
                'flocking',
                target='agents',
                alpha=np.where(first, self.alpha, self.passive_alpha),
                reach=self.flocking_radius,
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
        return system.set_params(observables=tuple(self._get_observables(system, self.n_active)))
