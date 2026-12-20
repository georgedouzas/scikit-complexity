"""Dynamical systems of chaotic ensembles.

The module covers ensembles of chaotic maps, their invariant densities, and chaotic walks.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class SkewTentMapInteraction(Interaction):
    """The skew tent map `x' = x / a` below the peak `a` and `(1 - x) / (1 - a)` above it.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose values `x` the map moves.

        a:
            The position of the peak, between 0 and 1.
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


class SkewTentMapSystem(BaseSystem):
    """An ensemble of the skew tent map.

    Its density relaxes to the uniform invariant density for any `a`.

    The map is `x' = x / a` for `x < a` and `x' = (1 - x) / (1 - a)` otherwise. Every value has one preimage on each
    branch, with slopes `1 / a` and `1 / (1 - a)`, so the uniform density is invariant. The points start in a narrow
    interval and spread over the unit interval until their histogram is flat. For `a = 1/2` both slopes are 2, and in
    floating point every orbit reaches 0 within about 55 steps, so `a` should differ from 1/2. The system has the states
    `points.x`.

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
    """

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


__all__: list[str] = [
    'SkewTentMapInteraction',
    'SkewTentMapSystem',
]
