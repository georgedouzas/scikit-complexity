"""Urn systems.

The module holds the Ehrenfest system of balls moved one at a time between two boxes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import draw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class EhrenfestMoveInteraction(Interaction):
    """Move of one ball drawn at random between the two boxes of the Ehrenfest urn.

    The count `n` of the first box falls by one with probability `n / n_balls` and rises by one otherwise.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the urn, whose value `n` counts the balls of the first box.

        n_balls:
            The number of balls.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import EhrenfestMoveInteraction
        >>> EhrenfestMoveInteraction('move', target='urn', n_balls=10).n_balls
        10
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, n_balls: Annotated[float, RealSet.open(0, oo)] = 40) -> None:
        super().__init__(label)
        self.target = target
        self.n_balls = n_balls

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the move of one ball, out of the first box with probability `n / n_balls` and into it otherwise.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        n = context.target.n
        self.laws_ = [UpdateLaw(n, n + 1 - 2 * draw('pick', 'bernoulli', p=n / context.n_balls))]


class EhrenfestUrnSystem(BaseSystem):
    """The Ehrenfest urn system.

    Balls move one at a time between two boxes, and the system relaxes to equal counts.

    At every step one of the `N` numbered balls is drawn at random and moved to the other box, so the count `n` of the
    first box falls by one with probability `n / N` and rises by one otherwise. Started with all balls in the first box,
    the count relaxes to `N / 2` with the exponential mean `N / 2 + (n_0 - N / 2) (1 - 2 / N)^t`, and then fluctuates
    around it: the chain is reversible, yet the relaxation looks irreversible. Its stationary distribution is the
    binomial distribution of `N` balls with probability one half. The system has the count `urn.n` of balls in the first
    box.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_balls:
            The number of balls `N`.

        in_first:
            The initial number of balls in the first box, or `None` for all of them.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Ehrenfest and Ehrenfest 1907
        - Barsky 2020
        - Kac 1947

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import EhrenfestUrnSystem
        >>> trajectory = EhrenfestUrnSystem(n_balls=10, random_state=0).prepare().simulate(horizon=1)
        >>> int(trajectory.get_values('urn.n')[0])
        10
    """

    _horizon = np.arange(201.0)

    _topics = ('markov chain', 'irreversibility', 'entropy', 'discrete map')

    def __init__(
        self,
        *,
        n_balls: int = 40,
        in_first: int | None = None,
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
        self.n_balls = n_balls
        self.in_first = in_first

    def _build_system(self) -> System:
        """Return the urn and the move of its balls."""
        n = self.n_balls if self.in_first is None else self.in_first
        return System(
            self.label,
            elements=[Element('urn', values={'n': n})],
            interactions=[EhrenfestMoveInteraction('move', target='urn', n_balls=self.n_balls)],
        )
