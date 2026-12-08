"""Pedestrian systems: walkers driven by desired velocities and social forces."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, exp, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import ObjectiveLaw, RateLaw
from ....core.components.spaces import ContinuousSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ...general.elements import PointElement
from ...general.gradients import GradientInteraction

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

    Examples:
        >>> from skcomplex.systems.social.crowds import MotivationInteraction
        >>> MotivationInteraction('drive', target='walkers', direction=[1.0, 0.0]).speed
        1.34
    """

    _law_classes = (RateLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x = s.target.x
        self.laws_ = [RateLaw(x.diff(t, 2), (s.speed * s.direction - x.diff(t)) / s.tau)]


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

    Examples:
        >>> from skcomplex.systems.social.crowds import SocialRepulsionInteraction
        >>> SocialRepulsionInteraction('repulsion', first='walkers', second='walkers').strength
        2.0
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
                The namespace of the pair, `s.first` and `s.second`, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        separation = s.first.x - s.second.x
        r = sqrt(separation.dot_product(separation))
        self.laws_ = [ObjectiveLaw(s.strength * s.falloff * exp((2 * s.radius - r) / s.falloff))]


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

    Examples:
        >>> from skcomplex.systems.social.crowds import WallsInteraction
        >>> WallsInteraction('walls', target='walkers', width=5.0).width
        5.0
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
        y = s.target.x[1]
        return s.strength * s.falloff * (exp((s.radius - y) / s.falloff) + exp((s.radius - s.width + y) / s.falloff))


class SocialForceSystem(BaseSystem):
    """Two crowds walking in opposite directions along a periodic corridor.

    The crowds form lanes. The system has the groups `rightward` and `leftward`.

    `simulate()` runs to time 20 in frames 0.2 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.crowds import SocialForceSystem
        >>> [group.n_members for group in SocialForceSystem(n_walkers=5, random_state=0).prepare().system_.elements]
        [5, 5]
    """

    _horizon = np.arange(101) * 0.2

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
        """Return the components built from the model parameters."""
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
            elements=walkers,
            interactions=interactions,
            space=corridor,
        )
