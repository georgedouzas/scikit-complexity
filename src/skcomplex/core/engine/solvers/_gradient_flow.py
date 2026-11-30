"""Define the solver that follows the steepest descent of an objective."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math

import numpy as np

from ..._tags import SolverTags, Tags
from ...errors import ValidationError
from ...types import Array
from ..problems import Problem
from ._objective import BaseObjectiveSolver


class GradientFlowSolver(BaseObjectiveSolver):
    """A solver that follows the steepest descent of an objective over time.

    It steps the flow `x' = -grad U(x)` of the objective `U` over its target states with explicit steps of size `dt`,
    which is gradient descent with the learning rate `dt`, such as a ball in the well `(x - 2)^2` that rolls from 0
    towards 2. The trajectory shows the path to a minimum, such as a ball rolling into a well, a network of springs
    relaxing, or the weights of a model as its loss falls.

    Read more in the user guide, under Solvers.

    See Also:
        MinimizeSolver: Finds the minimum of the objective in one frame.

    Examples:
        >>> from skcomplex.core.engine.solvers import GradientFlowSolver
        >>> solver = GradientFlowSolver(dt=0.1)
        >>> solver.dt
        0.1
    """

    def __init__(
        self,
        *,
        dt: float = 0.01,
    ) -> None:
        """Store the settings of the solver.

        Args:
            dt:
                The size of a step of the flow, the learning rate of gradient descent.
        """
        super().__init__()
        self.dt = dt

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'static solution',
                time=frozenset({'static'}),
                space=frozenset(
                    {'cell complex', 'continuous', 'hypergraph', 'lattice', 'network', 'none', 'phase space'},
                ),
                law_forms=frozenset({'objective'}),
                orders=frozenset({'integer'}),
            ),
        )

    def _check(self) -> None:
        """Raise an error for a step that is not positive.

        Raises:
            ValidationError:
                The step is not positive.
        """
        super()._check()
        if not self.dt > 0:
            error_msg = f'The step dt of GradientFlowSolver must be positive, but it is {self.dt!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the solver for a problem, reading the objective and its gradient.

        Args:
            context:
                The compiled problem.
        """
        super()._prepare(context)
        self.evaluate_ = self._get_objective_function(self.problem_)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Return the state after descending the objective from `t` to `until`.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector at `until`.
        """
        state = np.asarray(x, dtype=float).copy()
        targets = self.problem_.objective_targets
        steps = max(1, math.ceil((until - t) / self.dt - 1e-9))
        size = (until - t) / steps
        for _ in range(steps):
            _, gradient = self.evaluate_(state, p)
            state[targets] -= size * gradient
        return state
