"""
# Social force

Helbing and Molnar's social force system of pedestrians: every walker accelerates towards its desired velocity and is
pushed away from the walkers around it. Two crowds walking in opposite directions along a corridor start mixed and
bump into each other, but they soon organise themselves into lanes of walkers moving the same way, which lets both
crowds walk at almost their desired speed.
"""

# %%
# Forty walkers head right and forty head left at the desired speed of 1.34 m/s along a 10 m corridor that is
# periodic along its length, starting at random positions. The default blueprint shows the walkers after a minute,
# sorted into lanes.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, exp, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import PointElement
from shared.general.gradients import GradientInteraction
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

SOCIAL_FORCE_SOLVER = RungeKuttaSolver(dt=0.05)


class MotivationInteraction(Interaction):
    """Driving force of the social force system, which relaxes a walker's velocity to its desired velocity.

    The force per unit mass is `(speed * direction - x') / tau`, where the velocity `x'` is the derivative of the
    position `x`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walker or group of walkers.

        speed:
            The desired speed.

        direction:
            The unit vector of the desired direction.

        tau:
            The relaxation time.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 1.34,
        direction: npt.ArrayLike = 0.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.speed = speed
        self.direction = direction
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation of the velocity of the target towards its desired velocity.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(t, 2),
                rate=(s.get_value('speed') * s.get_value('direction') - x.diff(t)) / s.get_value('tau'),
            ),
        ]


class SocialRepulsionInteraction(Interaction):
    """Repulsion between two walkers of the social force system.

    Its force is `strength * exp((2 * radius - r) / falloff)` along the line between the walkers. It derives from the
    pair energy `strength * falloff * exp((2 * radius - r) / falloff)`, and it runs once for every pair of walkers of
    the groups `first` and `second` closer than the cutoff, pushing both apart.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the group of the first walkers.

        second:
            The path of the group of the second walkers, which may be the first group.

        cutoff:
            The distance beyond which walkers do not interact.

        strength:
            The strength of the repulsion.

        falloff:
            The distance over which the repulsion falls off.

        radius:
            The radius of a walker.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        cutoff: float = 1.0,
        strength: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        falloff: Annotated[float, RealSet.open(0, oo)] = 0.3,
        radius: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.cutoff = cutoff
        self.strength = strength
        self.falloff = falloff
        self.radius = radius

    def _get_within(self) -> Neighborhood:
        """Return the neighbourhood of the cutoff, whose pairs of walkers repel."""
        return Neighborhood('radius', {'radius': self.cutoff})

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the energy of a pair of walkers, which pushes both apart along the line between them.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        s = context
        separation = s.get_value(f'{self.first}.x') - s.get_value(f'{self.second}.x')
        r = sqrt(separation.dot_product(separation))
        self.laws_ = [
            StaticLaw(
                objective=s.get_value('strength')
                * s.get_value('falloff')
                * exp((2 * s.get_value('radius') - r) / s.get_value('falloff')),
            ),
        ]


class WallsInteraction(GradientInteraction):
    """Repulsion of walkers by two walls of a corridor at `y = 0` and `y = width`.

    It is a `GradientInteraction` of the position `x` down the potential
    `strength falloff (exp((radius - y) / falloff) + exp((radius - width + y) / falloff))`, so the force per unit mass
    from a wall at distance `d` is `strength * exp((radius - d) / falloff)`, pointing away from the wall. It moves the
    acceleration `x''` of a walker, with `inertia`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walker or group of walkers.

        width:
            The distance between the walls.

        strength:
            The strength of the repulsion.

        falloff:
            The distance over which the repulsion falls off.

        radius:
            The radius of a walker.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        width: Annotated[float, RealSet.open(0, oo)] = 10.0,
        strength: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        falloff: Annotated[float, RealSet.open(0, oo)] = 0.2,
        radius: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label, target=target, potential=self._get_potential, inertia=True)
        self.width = width
        self.strength = strength
        self.falloff = falloff
        self.radius = radius

    def _get_potential(self, s: SimpleNamespace) -> Expression:
        """Return the potential of both walls at the position of a walker."""
        y = s.get_value(f'{self.target}.x')[1]
        strength, falloff, radius = s.get_value('strength'), s.get_value('falloff'), s.get_value('radius')
        return strength * falloff * (exp((radius - y) / falloff) + exp((radius - s.get_value('width') + y) / falloff))


class SocialForceSystem(BaseSystem):
    """Two crowds walking in opposite directions along a periodic corridor.

    The crowds form lanes. The system has the groups `rightward` and `leftward`.

    Args:
        n_walkers:
            The number of walkers in each direction.

        length:
            The length and the width of the corridor, periodic along its length.

        speed:
            The desired speed.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Helbing and Molnár 1995
        - Helbing 2001
    """

    _topics = ('pedestrians', 'particles', 'lanes', 'self-organization')

    def __init__(
        self,
        *,
        n_walkers: int = 20,
        length: float = 10.0,
        speed: float = 1.34,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOCIAL_FORCE_SOLVER,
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
        self.n_walkers = n_walkers
        self.length = length
        self.speed = speed

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        rng = check_random_state(self.random_state)
        cutoff = 2.0
        corridor = ContinuousSpace(extent=(self.length, self.length), boundary='periodic')
        walkers = [
            PointElement(
                label,
                x=rng.uniform([0.0, 0.5], [self.length, self.length - 0.5], (self.n_walkers, 2)),
                n_members=self.n_walkers,
                space=corridor,
            )
            for label in ('rightward', 'leftward')
        ]
        interactions: list[BaseInteraction] = []
        for label, sign in (('rightward', 1.0), ('leftward', -1.0)):
            interactions += [
                MotivationInteraction(f'{label}_drive', target=label, speed=self.speed, direction=[sign, 0.0]),
                WallsInteraction(f'{label}_walls', target=label, width=self.length),
            ]
        pairs = (('rightward', 'rightward'), ('leftward', 'leftward'), ('rightward', 'leftward'))
        interactions += [
            SocialRepulsionInteraction(f'{first}_{second}', first=first, second=second, cutoff=cutoff)
            for first, second in pairs
        ]
        return System(
            self.label,
            components=[*walkers, *interactions],
            space=corridor,
        )


SYSTEM = 'social_force'
LENGTH, SPEED, UNTIL = 10.0, 1.34, 60.0

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
system = SocialForceSystem(n_walkers=40, length=LENGTH, speed=SPEED, random_state=0)
trajectory = (
    system.set_params(solver=RungeKuttaSolver(dt=0.05))
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(301) * 0.2)
)

# %%
# Lane order and walking speed
# ----------------------------
# Cutting the corridor into ten bands across its width, the lane order `sum_b n_b ((r_b - l_b) / n_b)^2 / N`, with
# `r_b` and `l_b` the walkers of band `b` moving right and left, is about `1 / n_b`, small, for mixed crowds and 1
# when every band holds a single direction. It should rise within tens of seconds as lanes form, and the mean
# velocity along the walking direction should approach the desired speed as the collisions stop. In the densest
# corridor the lanes should keep breaking up and the crowds should stay well below their desired speed.


def lane_order(rightward, leftward, bands=10):
    """Return the lane order of the walkers from their lateral positions."""
    edges = np.linspace(0, LENGTH, bands + 1)
    right = np.histogram(rightward[:, 1], edges)[0]
    left = np.histogram(leftward[:, 1], edges)[0]
    total = right + left
    occupied = total > 0
    return float(np.sum((right - left)[occupied] ** 2 / total[occupied]) / total.sum())


fig, (order, speed) = plt.subplots(1, 2, figsize=(10, 4))
for index, walkers in enumerate((20, 40, 60)):
    system = SocialForceSystem(n_walkers=walkers, length=LENGTH, speed=SPEED, random_state=0)
    trajectory = (
        system.set_params(solver=RungeKuttaSolver(dt=0.05))
        .set_params(random_state=0)
        .prepare()
        .simulate(horizon=np.arange(301) * 0.2)
    )
    rightward, leftward = trajectory.get_values('rightward.x'), trajectory.get_values('leftward.x')
    order.plot(
        trajectory.times,
        [lane_order(right, left) for right, left in zip(rightward, leftward, strict=True)],
        color=f'C{index}',
        label=f'{walkers} each way',
    )
    velocity = (
        trajectory.get_values('rightward.x_d1')[:, :, 0].mean(axis=1)
        - trajectory.get_values('leftward.x_d1')[:, :, 0].mean(axis=1)
    ) / 2
    speed.plot(trajectory.times, velocity, color=f'C{index}', label=f'{walkers} each way')
order.set_xlabel('time (s)')
order.set_ylabel('lane order')
order.set_title('Lanes form')
order.legend()
speed.axhline(SPEED, color='grey', linestyle=':', label='desired speed')
speed.set_xlabel('time (s)')
speed.set_ylabel('mean velocity along the walking direction (m/s)')
speed.set_title('Lanes let the crowds walk freely')
speed.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and both crowds walk at nearly their desired speed in opposite
# directions and stay between the walls.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the run of a system with the seed 0, unless it holds a seed, until a time and every `dt` if given."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


check_system(SocialForceSystem(n_walkers=40, length=LENGTH, speed=SPEED, solver=RungeKuttaSolver(dt=0.05)))
walking = SocialForceSystem(solver=RungeKuttaSolver(dt=0.05), random_state=0).prepare().simulate(_horizon(20, 0.2))
assert walking.get_values('rightward.x_d1')[-1][:, 0].mean() > 1.0
assert walking.get_values('leftward.x_d1')[-1][:, 0].mean() < -1.0
heights = np.concatenate(
    [walking.get_values('rightward.x')[:, :, 1], walking.get_values('leftward.x')[:, :, 1]],
)
assert heights.min() > 0
assert heights.max() < 10
