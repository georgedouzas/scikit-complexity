"""Stochastic process systems of random iterations of interval maps."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state


class RandomBranchMapElement(Element):
    """Values `x` of a random interval map, one per orbit.

    Args:
        label:
            The label of the orbits.

        x:
            The initial value, between 0 and 1, one per orbit or shared.

        n_members:
            The number of orbits, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomBranchMapElement
        >>> RandomBranchMapElement('map', x=0.3).x
        0.3
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed(0, 1)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class RandomBranchMapInteraction(Interaction):
    """The random map that applies `(1 + x) / 2` with probability `p1` and `mu x²` otherwise.

    Args:
        label:
            The label of the interaction.

        target:
            The orbits whose values the map moves.

        p1:
            The probability of the branch `(1 + x) / 2`.

        mu:
            The coefficient of the branch `mu x²`, between 0 and 1.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomBranchMapInteraction
        >>> RandomBranchMapInteraction('map', target='orbits', p1=0.3).p1
        0.3
    """

    _law_classes = (UpdateLaw,)

    _draws = True

    def __init__(self, label: str, *, target: Role = 'orbits', p1: float = 0.5, mu: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.p1 = p1
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the value by the branch drawn in the step as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        first = draw('branch', 'bernoulli', p=context.p1)
        self.laws_: list[BaseLaw] = [UpdateLaw(x, first * (1 + x) / 2 + (1 - first) * context.mu * x**2)]


class RandomBranchMapSystem(BaseSystem):
    """Orbits of a random map of `[0, 1]`.

    The map has the two branches `(1 + x) / 2` and `mu x²`.

    At every step each orbit applies `(1 + x) / 2` with probability `p1` and `mu x²` otherwise (Dilão 2023, Exercise
    5.10). The first branch pulls towards 1 and the second towards 0, so the orbits settle on a stationary
    distribution whose shape changes with `p1` and `mu`. For `mu = 0` the second branch resets the orbit to 0, and
    the stationary mean is `p1 / (2 - p1)`. For `mu = 1` both branches fix `x = 1`, which attracts the orbits once
    `p1 > 1/2`, since there the first branch halves the distance to 1 and the second doubles it.

    The system has the group `orbits` of state `x`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_orbits:
            The number of independent orbits.

        p1:
            The probability of the branch `(1 + x) / 2`.

        mu:
            The coefficient of the branch `mu x²`, between 0 and 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomBranchMapSystem
        >>> RandomBranchMapSystem(n_orbits=10, p1=0.3, random_state=0).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(201.0)

    _topics = ('random map', 'iterated function system', 'interval map', 'stationary distribution')

    def __init__(
        self,
        *,
        n_orbits: int = 200,
        p1: float = 0.5,
        mu: float = 1.0,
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
        self.n_orbits = n_orbits
        self.p1 = p1
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of the orbits and their random map."""
        start = check_random_state(self.random_state).uniform(0.0, 1.0, self.n_orbits)
        return System(
            self.label,
            elements=[RandomBranchMapElement('orbits', x=start, n_members=self.n_orbits)],
            interactions=[RandomBranchMapInteraction('map', target='orbits', p1=self.p1, mu=self.mu)],
        )
