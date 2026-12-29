"""
# Flocking with active and passive agents

Forty-five active agents move among 297 passive ones in a dense periodic box, the setting of figure 10.7 of Charbonneau
(2017). Active agents keep a target speed and follow the velocities of the agents around them, while passive agents only
slow down. All agents repel each other when they overlap. The active agents gather into flocks that open channels
through the crowd, and the passive agents settle into still patches. The two kinds have different colours in the
primary view.
"""

# %%
# The agents start at uniform random positions, with velocity components up to 1. The radius `r_0 = 0.025`, the
# repulsion `epsilon = 25`, the flocking radius 0.1, the flocking amplitude 1, the target speed 0.02, the propulsion
# `mu = 10`, and the random force `eta = 0.1` are those of table 10.1, which give the compactness 0.672. Passive agents
# do not flock, as Silverberg et al. (2013) state and as the still passive agents of the figure require.

import functools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import SR, Expression, oo, sqrt
from sage.sets.real_set import RealSet

import shared
from shared.checks import check_system, expect_error
from shared.general.elements import PointElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state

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

        constants:
            Further values by name, such as the starting velocity `"x'"`.

        n_members:
            The number of agents, or `None` for one.

        space:
            The continuous space of the agents, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = 0.0,
        *,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, constants=constants, space=space)
        self.n_members = n_members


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
    """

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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        x = s.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = self._get_energy(
            distance,
            epsilon=s.get_value('epsilon'),
            radius=s.get_value('radius'),
            exponent=s.get_value('exponent'),
        )
        slope = SR(energy).diff(distance).subs({distance: r})
        push = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': 2 * self.radius}))
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=push)]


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
    """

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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        velocity = x.diff(t)
        speed = sqrt(velocity.dot_product(velocity) + SOFTENING)
        self.laws_ = [
            DynamicLaw(target=x.diff(t, 2), rate=velocity * (s.get_value('mu') * (s.get_value('v0') - speed) / speed)),
            DynamicLaw(target=x.diff(t, 2), noise=s.get_value('eta')),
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
    """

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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        summed = neighbors(
            s.get_value(f'{self.target}.other').x.diff(t),
            neighborhood=Neighborhood('radius', {'radius': self.reach}),
        )
        force = summed * (s.get_value('alpha') / sqrt(summed.dot_product(summed) + SOFTENING))
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=force)]


class ActivePassiveFlockingSystem(BaseSystem):
    """The active and passive agents of Charbonneau (2017) in a periodic box.

    The system is that of section 10.4, and with its second population that of section 10.5.

    All agents repel each other within `2 r_0` with the force `epsilon (1 - r / (2 r_0))^exponent`, and all feel the
    force `mu (v0 - |v|) v / |v|` towards the target speed `v0` of their population. They also feel the flocking force
    `alpha V / |V|`, with `V` the sum of the velocities of the agents of both populations within the flocking radius,
    itself excluded, and a random force of amplitude `eta`. The first `n_active` agents form the first population, of
    the constants `alpha`, `v0`, `mu`, and `eta`, and the others the second, of the constants `passive_alpha`,
    `passive_v0`, `passive_mu`, and `passive_eta`. The defaults of the second population are those of the passive
    agents of section 10.4, which neither move by themselves nor flock nor feel noise. Section 10.5 gives them their own
    motion instead: the first population is the calm crowd, `(alpha, v0, eta) = (1, 0.02, 0.1)`, and the second the
    panicked agents, `(passive_alpha, passive_v0, passive_eta) = (0.1, 0.05, 10)`.

    Agents start at uniform random positions with velocity components uniform up to `initial_speed`. The defaults are
    those of figure 10.7 at the compactness `C = pi N r_0^2 / size^2 = 0.672`. The values `exponent=2.5`,
    `epsilon=100`, `mu=0.05`, `radius=1`, `flocking_radius=4`, and `v0=1` are those of Silverberg et al. (2013). The
    system has the group `agents` that holds the first population first, the positions `agents.x`, the velocities
    `agents.x'`, the constants per agent `propulsion.mu`, `propulsion.v0`, `propulsion.eta`, and `flocking.alpha`, and
    the observables `velocity_x`, `velocity_y`, `mean_speed`, and `polarization` of the first population and
    `active_distance` and `passive_distance` of each.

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
    """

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
        """Raise an error for a model constant the system cannot take.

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
            constants={"x'": rng.uniform(-self.initial_speed, self.initial_speed, (self.n_agents, 2))},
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
            components=[agents, *interactions],
            space=box,
            solver=SDESolver(dt=self.time_step),
            backend=NumbaBackend(),
        )
        return system.set_params(observables=tuple(self._get_observables(system, self.n_active)))


SYSTEM = 'active_passive_flocking'
N_AGENTS = 300
CALM = {'alpha': 1.0, 'v0': 0.02, 'eta': 0.1}
PANICKED = {'passive_alpha': 0.1, 'passive_v0': 0.05, 'passive_eta': 10.0}


system = ActivePassiveFlockingSystem(backend=NumbaBackend(), random_state=0).prepare()
size = system.system_.space.extent[0]
box = rrb.Spatial2DView(
    origin='/',
    name='agents',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, size), y_range=(-size, 0.0)),
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.simulate(horizon=np.arange(101) * 0.5, observers=[observer])

# %%
# Snapshot and mean distances
# ---------------------------
# The left panel shows the agents at the end of the primary run. The right panel compares the mean distance within each
# kind of agent with and without the flocking force. From a uniform start both distances are near 0.38. With flocking
# on, the mean distance between the active agents should fall below the one between the passive agents, and with
# flocking off the two should stay together. The mean distance is a coarse measure in a periodic box, so the snapshot
# is the better guide to the flocks.

positions = trajectory.get_values('agents.x')[-1]
# The group holds the 45 active agents first, so the kinds come from the order of the agents.
active = np.arange(len(positions)) < system.n_active
fig, (snapshot, distance) = plt.subplots(1, 2, figsize=(10, 4.5))
snapshot.scatter(*positions[~active].T, s=14, color='tab:green', label='passive')
snapshot.scatter(*positions[active].T, s=14, color='tab:red', label='active')
snapshot.set_xlim(0.0, size)
snapshot.set_ylim(0.0, size)
snapshot.set_aspect('equal')
snapshot.set_title('Agents after 50 time units')
snapshot.legend(loc='upper right')
without = (
    ActivePassiveFlockingSystem(alpha=0.0, backend=NumbaBackend(), random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101) * 0.5)
)
distance.plot(trajectory.times, trajectory.get_values('active_distance'), color='tab:red', label='active, flocking on')
distance.plot(
    trajectory.times,
    trajectory.get_values('passive_distance'),
    color='tab:green',
    label='passive, flocking on',
)
distance.plot(
    without.times,
    without.get_values('active_distance'),
    color='tab:red',
    linestyle=':',
    label='active, flocking off',
)
distance.plot(
    without.times,
    without.get_values('passive_distance'),
    color='tab:green',
    linestyle=':',
    label='passive, flocking off',
)
distance.set_xlabel('time')
distance.set_ylabel('mean distance')
distance.set_title('Active agents gather only with the flocking force')
distance.legend()
fig.tight_layout()
plt.show()

# %%
# Panic in a flocking crowd
# -------------------------
# The second population need not be passive. In section 10.5 of Charbonneau (2017) three hundred agents fill the box.
# Calm agents, the first `n_active`, have the flocking amplitude, target speed, and noise `(alpha, v0, eta) = (1, 0.02,
# 0.1)`, and panicked agents, the others, `(0.1, 0.05, 10)`: they run faster, barely flock, and feel a strong random
# force. The left panel shows the crowd at the end of a run with one agent in ten panicked, the panicked agents in red.
# The right panel shows the polarization of the calm agents, the modulus of their mean velocity over their mean speed,
# for no panicked agent, one in ten, and one in five. Without panic the calm agents should align almost at once and stay
# at a polarization near 1, while their speed settles near 0.12, above the target 0.02 since the flocking force pushes
# them on. Each panicked agent should run faster than the calm ones and lower their polarization, the more so the more
# of them there are.


def crowd(n_panicked):
    """Return the crowd of section 10.5 with the given number of panicked agents, ready to run."""
    system = ActivePassiveFlockingSystem(
        n_agents=N_AGENTS,
        n_active=N_AGENTS - n_panicked,
        **CALM,
        **PANICKED,
        backend=NumbaBackend(),
        random_state=0,
    )
    return system.prepare()


panic = crowd(30).simulate(horizon=np.arange(101) * 0.5)
positions = panic.get_values('agents.x')[-1]
panicked = np.arange(N_AGENTS) >= N_AGENTS - 30
fig, (snapshot, order) = plt.subplots(1, 2, figsize=(10, 4.5))
snapshot.scatter(*positions[~panicked].T, s=14, color='tab:blue', label='calm')
snapshot.scatter(*positions[panicked].T, s=14, color='tab:red', label='panicked')
snapshot.set_xlim(0.0, size)
snapshot.set_ylim(0.0, size)
snapshot.set_aspect('equal')
snapshot.set_title('Crowd after 50 time units, one agent in ten panicked')
snapshot.legend(loc='upper right')
for n_panicked, color in ((0, 'tab:blue'), (30, 'tab:orange'), (60, 'tab:red')):
    run = panic if n_panicked == 30 else crowd(n_panicked).simulate(horizon=np.arange(101) * 0.5)
    speeds = np.linalg.norm(run.get_values("agents.x'")[-20:], axis=-1)
    calm_speed = speeds[:, : N_AGENTS - n_panicked].mean()
    label = f'{n_panicked} panicked, calm speed {calm_speed:.3f}'
    if n_panicked:
        label += f', panicked speed {speeds[:, N_AGENTS - n_panicked :].mean():.3f}'
    order.plot(run.times, run.get_values('polarization'), color=color, label=label)
order.set_xlabel('time')
order.set_ylabel('polarization of the calm agents')
order.set_ylim(0.0, 1.05)
order.set_title('Panicked agents break the order of the calm ones')
order.legend(loc='lower right', fontsize='small')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The propulsion brings every agent to its own target speed and
# gives it its own noise, and the flocking gives it its own strength, on both backends. The defaults keep the saved
# trajectory, a second population of the constants of the first flocks with it, panicked agents move faster, and a
# crowd of the second population alone runs. With flocking on the active agents gather and with it off they do not,
# passive agents stay near rest and slow at the rate of the propulsion, active ones reach their speed, follow the
# velocities of both kinds, and feel the repulsion of the book, the populations are ordered, the noise has the
# variance of the book and moves active agents alone, distances wrap in the box, and a wrong number of active agents
# is refused.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


LAST_TEN_TIME_UNITS = 20


def _crowd(positions, velocities, interactions, *, backend, crowd_solver='auto', size=100.0):
    """Return a crowd of agents in a periodic box under the given interactions, ready to run."""
    box = ContinuousSpace(extent=(size, size), boundary='periodic')
    agents = FlockingAgentElement(
        'agents',
        x=np.asarray(positions, dtype=float),
        constants={"x'": np.asarray(velocities, dtype=float)},
        n_members=len(positions),
        space=box,
    )
    crowd = System(
        'crowd',
        components=[agents, *interactions],
        space=box,
        solver=crowd_solver,
        backend=backend,
        random_state=0,
    )
    return crowd.prepare()


def _distances(alpha, seed):
    """Return the mean distances within the active and the passive agents at the end of a run of figure 10.7."""
    found = ActivePassiveFlockingSystem(alpha=alpha, random_state=seed).prepare().simulate(horizon=_horizon(50, 0.5))
    return tuple(
        found.get_values(name)[-LAST_TEN_TIME_UNITS:].mean() for name in ('active_distance', 'passive_distance')
    )


def _velocities(run):
    """Return the velocities of the agents at the last frame of a run."""
    return run.get_values("agents.x'")[-1]


check_system(ActivePassiveFlockingSystem(backend=NumbaBackend(), random_state=0))
for backend in (NumbaBackend(), 'auto'):
    propulsion = TargetSpeedInteraction('propulsion', target='agents', mu=10.0, v0=[0.0, 0.02, 0.05], eta=0.0)
    positions = [[10.0, 10.0], [50.0, 50.0], [90.0, 90.0]]
    velocities = [[0.03, 0.0], [0.01, 0.0], [0.0, 0.03]]
    crowd = _crowd(positions, velocities, [propulsion], backend=backend, crowd_solver=SDESolver(dt=0.01))
    speeds = np.linalg.norm(_velocities(crowd.simulate(horizon=_horizon(2, 0.5))), axis=-1)
    assert abs(speeds[0]) <= 1e-6
    np.testing.assert_allclose(speeds[1:], [0.02, 0.05], rtol=1e-3)

    propulsion = TargetSpeedInteraction('propulsion', target='agents', v0=0.0, eta=[0.0, 1.0])
    crowd = _crowd(
        [[10.0, 10.0], [60.0, 60.0]],
        np.zeros((2, 2)),
        [propulsion],
        backend=backend,
        crowd_solver=SDESolver(dt=0.01),
    )
    velocities = _velocities(crowd.simulate(horizon=_horizon(0.01, 0.01)))
    assert velocities[0].tolist() == [0.0, 0.0]
    assert np.linalg.norm(velocities[1]) > 0.0

    flocking = VelocityFlockingInteraction('flocking', target='agents', alpha=[1.0, 0.0], reach=0.2)
    crowd = _crowd([[0.5, 0.5], [0.55, 0.5]], [[1.0, 0.0], [0.0, 1.0]], [flocking], backend=backend, size=1.0)
    velocities = _velocities(crowd.simulate(horizon=_horizon(0.01, 0.01)))
    np.testing.assert_allclose(velocities[0], [1.0, 0.01], atol=1e-6)
    np.testing.assert_allclose(velocities[1], [0.0, 1.0], atol=1e-6)

run = ActivePassiveFlockingSystem(n_agents=114, random_state=0).prepare().simulate(horizon=_horizon(5, 0.5))
# mkdocs-gallery runs a script without `__file__`, so the data file is found from the gallery package.
saved = np.load(Path(shared.__file__).parents[1] / 'physics' / 'active_matter' / 'active_passive_defaults.npz')
np.testing.assert_allclose(run.times, saved['times'], rtol=0.0, atol=1e-10)
names = {'positions': 'agents.x', 'velocities': "agents.x'"}
for name in set(saved.files) - {'times'}:
    np.testing.assert_allclose(run.get_values(names.get(name, name)), saved[name], rtol=0.0, atol=1e-10, err_msg=name)

calm = {'n_agents': 114, 'random_state': 1, 'alpha': 1.0, 'v0': 0.02, 'eta': 0.1}
second = {'passive_alpha': 1.0, 'passive_v0': 0.02, 'passive_eta': 0.1}
halves = ActivePassiveFlockingSystem(n_active=57, **calm, **second).prepare().simulate(horizon=_horizon(30, 0.5))
active = ActivePassiveFlockingSystem(n_active=114, **calm).prepare().simulate(horizon=_horizon(30, 0.5))
for name in ('agents.x', "agents.x'"):
    np.testing.assert_allclose(halves.get_values(name), active.get_values(name), rtol=0.0, atol=1e-10)
polarization = active.get_values('polarization')
assert polarization[0] < 0.3
assert polarization[-LAST_TEN_TIME_UNITS:].mean() > 0.9

panic = {'passive_alpha': 0.1, 'passive_v0': 0.05, 'passive_eta': 10.0}
crowd = ActivePassiveFlockingSystem(n_agents=100, n_active=90, alpha=1.0, v0=0.02, eta=0.1, random_state=0, **panic)
velocities = crowd.prepare().simulate(horizon=_horizon(10, 0.5)).get_values("agents.x'")[-LAST_TEN_TIME_UNITS:]
speeds = np.linalg.norm(velocities, axis=-1)
assert speeds[:, 90:].mean() > speeds[:, :90].mean()
alone = ActivePassiveFlockingSystem(
    n_agents=2,
    n_active=1,
    v0=0.0,
    eta=0.0,
    size=100.0,
    initial_speed=0.0,
    **panic,
    random_state=0,
)
start = {'agents.x': np.array([[10.0, 10.0], [60.0, 60.0]]), "agents.x'": np.zeros((2, 2))}
final = _velocities(alone.prepare(start).simulate(horizon=_horizon(0.01, 0.01)))
assert final[0].tolist() == [0.0, 0.0]
assert np.linalg.norm(final[1]) > 0.0

run = (
    ActivePassiveFlockingSystem(n_agents=20, n_active=0, passive_v0=0.02, random_state=0)
    .prepare()
    .simulate(horizon=1.0)
)
assert np.all(run.get_values('active_distance') == 0.0)
assert np.all(run.get_values('polarization') == 0.0)
assert np.all(run.get_values('passive_distance') > 0.0)

active_on, passive_on = np.mean([_distances(1.0, seed) for seed in range(4)], axis=0)
assert active_on < passive_on - 0.015
active_off, passive_off = np.mean([_distances(0.0, seed) for seed in range(4)], axis=0)
assert abs(active_off - passive_off) <= 0.01

velocities = _velocities(
    ActivePassiveFlockingSystem(n_agents=114, random_state=0).prepare().simulate(horizon=_horizon(20, 0.5)),
)
speeds = np.linalg.norm(velocities, axis=-1)
assert speeds[:45].mean() > 3 * speeds[45:].mean()

slowing = ActivePassiveFlockingSystem(
    n_agents=4,
    n_active=1,
    alpha=0.0,
    eta=0.0,
    size=100.0,
    initial_speed=0.1,
    solver=SDESolver(),
    random_state=0,
)
speeds = np.linalg.norm(slowing.prepare().simulate(horizon=_horizon(0.2, 0.05)).get_values("agents.x'")[:, 1:], axis=-1)
np.testing.assert_allclose(speeds[-1], speeds[0] * np.exp(-10.0 * 0.2), rtol=0.02)

reaching = ActivePassiveFlockingSystem(n_agents=3, n_active=3, alpha=0.0, eta=0.0, size=100.0, random_state=0)
np.testing.assert_allclose(
    np.linalg.norm(_velocities(reaching.prepare().simulate(horizon=_horizon(2, 0.1))), axis=-1),
    0.02,
    rtol=1e-3,
)

following = ActivePassiveFlockingSystem(
    n_agents=2,
    n_active=1,
    v0=0.0,
    mu=0.0,
    eta=0.0,
    epsilon=0.0,
    size=1.0,
    random_state=0,
)
start = {'agents.x': np.array([[0.5, 0.5], [0.55, 0.5]]), "agents.x'": np.array([[0.0, 0.0], [0.0, 1.0]])}
np.testing.assert_allclose(
    _velocities(following.prepare(start).simulate(horizon=_horizon(0.01, 0.01)))[0],
    [0.0, 0.01],
    atol=1e-6,
)
start = {'agents.x': np.array([[0.1, 0.1], [0.6, 0.6]]), "agents.x'": np.array([[1.0, 0.0], [0.0, 1.0]])}
np.testing.assert_allclose(
    _velocities(following.prepare(start).simulate(horizon=_horizon(0.01, 0.01)))[0],
    [1.0, 0.0],
    atol=1e-6,
)

repelling = ActivePassiveFlockingSystem(n_agents=2, n_active=1, alpha=0.0, eta=0.0, mu=0.0, random_state=0)
gap = 0.025
start = {'agents.x': np.array([[0.5, 0.5], [0.5 + gap, 0.5]]), "agents.x'": np.zeros((2, 2))}
final = _velocities(repelling.prepare(start).simulate(horizon=_horizon(0.0001, 0.0001)))
force = 25.0 * (1 - gap / 0.05) ** 1.5
assert math.isclose(final[1, 0], 1e-4 * force, rel_tol=1e-3)
assert math.isclose(final[0, 0], -1e-4 * force, rel_tol=1e-3)

params = ActivePassiveFlockingSystem(n_agents=10, n_active=4, passive_mu=5.0).prepare().system_.get_params()
assert params['propulsion__v0'].tolist() == [0.02] * 4 + [0.0] * 6
assert params['propulsion__mu'].tolist() == [10.0] * 4 + [5.0] * 6
assert params['flocking__alpha'].tolist() == [1.0] * 4 + [0.0] * 6

noisy = ActivePassiveFlockingSystem(
    n_agents=200,
    n_active=200,
    alpha=0.0,
    v0=0.0,
    mu=0.0,
    epsilon=0.0,
    eta=1.0,
    initial_speed=0.0,
    random_state=0,
)
variance = _velocities(noisy.prepare().simulate(horizon=np.arange(2.0))).var()
assert math.isclose(variance, 100 * 0.01**2 / 3, rel_tol=0.2)

run = ActivePassiveFlockingSystem(n_agents=40, n_active=20, random_state=0).prepare().simulate(horizon=2.0)
assert np.all(run.get_values('active_distance') < 1.0 / np.sqrt(2))
assert np.all(run.get_values('passive_distance') > 0.0)

for wrong in (-1, 11):
    with expect_error(ValidationError, rf'The n_active of .* is {wrong} .* 0 <= n_active <= n_agents'):
        ActivePassiveFlockingSystem(n_agents=10, n_active=wrong).prepare()

half_noisy = ActivePassiveFlockingSystem(
    n_agents=4,
    n_active=2,
    alpha=0.0,
    v0=0.0,
    epsilon=0.0,
    eta=1.0,
    initial_speed=0.0,
    size=100.0,
    random_state=0,
)
velocities = _velocities(half_noisy.prepare().simulate(horizon=np.arange(2.0)))
assert np.allclose(velocities[2:], 0.0)
assert np.abs(velocities[:2]).max() > 0.0

built = (
    ActivePassiveFlockingSystem(
        n_agents=2,
        n_active=1,
        alpha=0.0,
        eta=0.0,
        mu=0.0,
        epsilon=10.0,
        random_state=0,
    )
    .prepare()
    .system_
)
assert (built.get_params()['repulsion__epsilon'], built.get_params()['repulsion__exponent']) == (10.0, 1.5)
start = {'agents.x': np.array([[0.5, 0.5], [0.525, 0.5]]), "agents.x'": np.zeros((2, 2))}
final = built.set_params(repulsion__epsilon=0.0).prepare(start).simulate(horizon=_horizon(0.0001, 0.0001))
np.testing.assert_allclose(_velocities(final), 0.0)
