"""Dynamical systems of chaotic ensembles.

The module covers ensembles of chaotic maps, their invariant densities, and chaotic walks.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, floor

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import mod, where
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state

DOUBLING_DENOMINATOR = 1125899906840747.0


class CubicWalkElement(Element):
    """Walkers driven by a chaotic map, each with the value `u` of its map and its position `x`.

    Args:
        label:
            The label of the walkers.

        u:
            The initial value of the map, between 0 and 1, one per walker or shared.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import CubicWalkElement
        >>> CubicWalkElement('walker', u=0.4).u
        0.4
    """

    _visual = ('points', {'position': 'x', 'states': ()})

    def __init__(
        self,
        label: str,
        *,
        u: object = 0.3,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.u = u
        self.x = x


class CubicWalkInteraction(Interaction):
    """Bertin's cubic chaotic map `u' = lam u (u - 1/2)(u - 1) + u` and the step `x' = x + 2 u - 1` it drives.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose values `u` and positions `x` the map moves.

        lam:
            The nonlinearity of the map.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import CubicWalkInteraction
        >>> CubicWalkInteraction('walk', lam=8.0).lam
        8.0
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'walkers', lam: float = 15.0) -> None:
        super().__init__(label)
        self.target = target
        self.lam = lam

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of the map and the next position as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        u, x = context.target.u, context.target.x
        self.laws_: list[BaseLaw] = [
            UpdateLaw(u, context.lam * u * (u - 1 / 2) * (u - 1) + u),
            UpdateLaw(x, x + 2 * u - 1),
        ]


class DoublingMapInteraction(Interaction):
    """The doubling map `x' = 2 x (mod 1)` on the grid of the fractions of denominator `q`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose values `x` the map moves.

        q:
            The denominator of the grid.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import DoublingMapInteraction
        >>> DoublingMapInteraction('doubling', target='points', q=1024.0).q
        1024.0
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'points', q: float = DOUBLING_DENOMINATOR) -> None:
        super().__init__(label)
        self.target = target
        self.q = q

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value, rounded to the grid, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, q = context.target.x, context.q
        self.laws_: list[BaseLaw] = [UpdateLaw(x, mod(2 * floor(q * x + 1 / 2), q) / q)]


class SkewTentMapInteraction(Interaction):
    """The skew tent map `x' = x / a` below the peak `a` and `(1 - x) / (1 - a)` above it.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose values `x` the map moves.

        a:
            The position of the peak, between 0 and 1.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import SkewTentMapInteraction
        >>> SkewTentMapInteraction('tent', target='points', a=0.5).a
        0.5
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'points', a: float = 0.3) -> None:
        super().__init__(label)
        self.target = target
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, a = context.target.x, context.a
        self.laws_: list[BaseLaw] = [UpdateLaw(x, where(x < a, x / a, (1 - x) / (1 - a)))]


def _get_square_displacement(member: SimpleNamespace) -> Expression:
    """Return the squared position of a walker."""
    return member.x**2


class CubicChaoticMapSystem(BaseSystem):
    """Bertin's cubic chaotic map and the chaotic walk it drives.

    The walk spreads like a random walk.

    Every walker follows the map `u' = λ u (u - 1/2)(u - 1) + u` on the unit interval and moves by the step `x' = x + 2u
    - 1`. The fixed point `u = 1/2` is stable for `λ < 8`, a period-two cycle follows, and the map is chaotic at `λ =
    15`. The walkers start at `x = 0` with values of `u` spread regularly over the unit interval, so the mean position
    stays near 0 while the mean square position grows linearly in time, and the invariant density of `u` is not uniform.
    The system has the states `walkers.u` and `walkers.x` and the observables `displacement`, the mean position, and
    `square_displacement`, the mean square position.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_walkers:
            The number of walkers of the ensemble.

        lam:
            The parameter `λ` of the map, between 0 and 16.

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
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import CubicChaoticMapSystem
        >>> CubicChaoticMapSystem(n_walkers=4, lam=10.0).prepare().system_.elements[0].n_members
        4
    """

    _horizon = np.arange(201.0)

    _topics = ('chaos', 'discrete map', 'random walk', 'diffusion')
    _observables = (
        Observable('displacement', group='walkers', variable='x'),
        Observable('square_displacement', _get_square_displacement, group='walkers'),
    )

    def __init__(
        self,
        *,
        n_walkers: int = 100,
        lam: float = 15.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.n_walkers = n_walkers
        self.lam = lam

    def _build_system(self) -> System:
        """Return the system of the walkers on a line and the map that drives them."""
        start = (np.arange(self.n_walkers) + 1 / 4) / self.n_walkers
        walkers = CubicWalkElement('walkers', u=start, n_members=self.n_walkers, space=ContinuousSpace(n_dim=1))
        return System(
            self.label,
            elements=[walkers],
            interactions=[CubicWalkInteraction('walk', target='walkers', lam=self.lam)],
        )


class SkewTentMapSystem(BaseSystem):
    """An ensemble of the skew tent map.

    Its density relaxes to the uniform invariant density for any `a`.

    The map is `x' = x / a` for `x < a` and `x' = (1 - x) / (1 - a)` otherwise. Every value has one preimage on each
    branch, with slopes `1 / a` and `1 / (1 - a)`, so the uniform density is invariant. The points start in a narrow
    interval and spread over the unit interval until their histogram is flat. For `a = 1/2` both slopes are 2, and in
    floating point every orbit reaches 0 within about 55 steps, so `a` should differ from 1/2. The system has the states
    `points.x`.

    `simulate()` runs to time 50 in frames 1 apart by default.

    Args:
        n_points:
            The number of points of the ensemble.

        a:
            The position of the top of the tent, between 0 and 1.

        x:
            The left end of the interval of initial points.

        spread:
            The width of the interval of initial points.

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
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import SkewTentMapSystem
        >>> SkewTentMapSystem(n_points=10, a=0.7, random_state=0).prepare().system_.interactions[0].a
        0.7
    """

    _horizon = np.arange(51.0)

    _topics = ('chaos', 'discrete map', 'piecewise linear', 'invariant density')

    @staticmethod
    def _draw_cloud(
        size: int,
        start: float,
        spread: float,
        random_state: int | np.random.Generator | None,
    ) -> np.ndarray:
        """Return points drawn uniformly from the interval `[start, start + spread]`."""
        return check_random_state(random_state).uniform(start, start + spread, size)

    def __init__(
        self,
        *,
        n_points: int = 100,
        a: float = 0.3,
        x: float = 0.4,
        spread: float = 0.01,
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
        self.n_points = n_points
        self.a = a
        self.x = x
        self.spread = spread

    def _build_system(self) -> System:
        """Return the system of the points and their map."""
        start = SkewTentMapSystem._draw_cloud(self.n_points, self.x, self.spread, self.random_state)
        return System(
            self.label,
            elements=[Element('points', values={'x': start}, n_members=self.n_points)],
            interactions=[SkewTentMapInteraction('tent', target='points', a=self.a)],
        )


class DoublingMapSystem(BaseSystem):
    """An ensemble of the doubling map `x' = 2x (mod 1)`.

    The map is iterated exactly on fractions with an odd denominator.

    In floating point `2x (mod 1)` shifts out one binary digit per step, and every orbit reaches 0 within 53 steps. The
    system keeps every point on the fractions `k / q` of an odd denominator `q` and applies the map to them exactly, `k'
    = 2k (mod q)`, through the update `x' = (2 round(q x) mod q) / q`. The orbits are the exact orbits of these
    fractions. The default `q` is a prime below `2^50` of which 2 is a primitive root, so every orbit except that of 0
    has the period `q - 1`, about `10^15`. The points start in a narrow interval and spread until their histogram
    matches the uniform invariant density. The system has the states `points.x`.

    `simulate()` runs to time 50 in frames 1 apart by default.

    Args:
        n_points:
            The number of points of the ensemble.

        x:
            The left end of the interval of initial points, which are rounded to the nearest fraction `k / q`.

        spread:
            The width of the interval of initial points.

        q:
            The odd denominator of the fractions the points stay on, an integer below `2^51`.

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
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import DoublingMapSystem
        >>> float(DoublingMapSystem(
        ...     n_points=10, q=101.0, random_state=0
        ... ).prepare().system_.elements[0].values['x'][0] * 101)
        41.0
    """

    _horizon = np.arange(51.0)

    _topics = ('chaos', 'discrete map', 'bernoulli shift', 'invariant density')

    def __init__(
        self,
        *,
        n_points: int = 100,
        x: float = 0.4,
        spread: float = 0.01,
        q: float = DOUBLING_DENOMINATOR,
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
        self.n_points = n_points
        self.x = x
        self.spread = spread
        self.q = q

    def _build_system(self) -> System:
        """Return the system of the points and their map."""
        start = (
            np.floor(
                self.q * SkewTentMapSystem._draw_cloud(self.n_points, self.x, self.spread, self.random_state) + 1 / 2,
            )
            / self.q
        )
        return System(
            self.label,
            elements=[Element('points', values={'x': start}, n_members=self.n_points)],
            interactions=[DoublingMapInteraction('doubling', target='points', q=self.q)],
        )
