"""Solve the equations of a static system once."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np
from scipy.optimize import root
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from ..._tags import SolverTags, Tags
from ...errors import SolverError
from ...types import Array
from ..problems import Problem, RunState
from ..problems._jacobian_kernel import JacobianKernel
from ._solver import Solver

NEWTON_STEPS = 50


class RootSolver(Solver):
    """A solver of the equations of a static system, solved once.

    It solves the constraint laws once for the one frame of the run, such as the outputs 3.33 and 2.33 at which two
    firms of a market both make their best reply. It takes the exact solution when Sage finds a unique one, and
    otherwise solves the equations from the starting values with their exact Jacobian, by Newton steps on the sparse
    Jacobian and then by `scipy.optimize.root`. A system without equations keeps its starting values. It finds the
    equilibria of markets, the balance of forces in a truss, and the steady state of a reaction.

    Read more in the user guide, under Solvers.

    Args:
        method:
            The method of `scipy.optimize.root`, or `'auto'` for Newton steps on the sparse Jacobian, whose cost grows
            with the number of nonzero entries, then `'hybr'`, then `'lm'`, each from the same starting values when the
            one before does not converge, as an exponential diode from zero volts needs.

        tolerance:
            The largest residual of a solution.

    Attributes:
        initial_state_:
            The solved state vector, the one frame of the run.

    See Also:
        MinimizeSolver: Finds the minimum of an objective.

    Examples:
        >>> from skcomplex.systems import Element
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.components.laws import StaticLaw
        >>> from skcomplex.systems import System
        >>> best_responses = Interaction('best_responses', laws=lambda s: [
        ...     StaticLaw(constraint=10 - 2 * s.get_value('cournot.q_i') - s.get_value('cournot.q_j') == 1,
        ...     over=s.get_value('cournot.q_i')), StaticLaw(constraint=10 - 2 * s.get_value('cournot.q_j')
        ...     - s.get_value('cournot.q_i') == 2, over=s.get_value('cournot.q_j'))])
        >>> cournot = Element('cournot', states={'q_i': 0.0, 'q_j': 0.0})
        >>> trajectory = System(components=[cournot, best_responses]).prepare().simulate()
        >>> [round(float(trajectory.get_values(name)[0]), 4) for name in ('cournot.q_i', 'cournot.q_j')]
        [3.3333, 2.3333]
    """

    def __init__(
        self,
        *,
        method: str = 'auto',
        tolerance: float = 1e-9,
    ) -> None:
        super().__init__()
        self.method = method
        self.tolerance = tolerance

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'static solution',
                time=frozenset({'static'}),
                law_forms=frozenset({'constraint', 'linear program'}),
                orders=frozenset({'integer'}),
            ),
        )

    def _get_residuals(self, unknowns: Array, x: Array, p: Array) -> Array:
        """Return the residuals of the equations at values of their unknowns."""
        state = x.copy()
        state[self.problem_.unknowns] = unknowns
        return np.asarray(self._get_drift()(0.0, state, p), dtype=float)[self.problem_.unknowns]

    def _get_kernel(self) -> JacobianKernel:
        """Return the kernel of the exact Jacobian of the residuals."""
        kernel = self.problem_.jacobian
        if kernel is None:
            error_msg = f'{type(self).__name__} solves with the exact Jacobian, but the problem has none.'
            raise SolverError(error_msg)
        return kernel

    def _get_sparse_jacobian(self, unknowns: Array, x: Array, p: Array) -> csc_matrix:
        """Return the exact Jacobian of the residuals in their unknowns as a sparse matrix."""
        indices = self.problem_.unknowns
        state = x.copy()
        state[indices] = unknowns
        matrix = self._get_kernel().apply(RunState(0.0, state, p)).values_
        return csc_matrix(csc_matrix(matrix)[indices][:, indices], dtype=float)

    def _get_jacobian(self, unknowns: Array, x: Array, p: Array) -> Array:
        """Return the exact Jacobian of the residuals in their unknowns."""
        return np.asarray(self._get_sparse_jacobian(unknowns, x, p).toarray(), dtype=float)

    def _get_newton_solved(self, x: Array, p: Array) -> Array | None:
        """Return the unknowns that Newton steps reach, or `None` if they do not converge."""
        unknowns = x[self.problem_.unknowns].astype(float)
        for _ in range(NEWTON_STEPS):
            residuals = self._get_residuals(unknowns, x, p)
            if not np.all(np.isfinite(residuals)):
                return None
            if float(np.max(np.abs(residuals))) <= self.tolerance:
                return unknowns
            try:
                step = splu(self._get_sparse_jacobian(unknowns, x, p)).solve(residuals)
            except RuntimeError:
                return None
            unknowns = unknowns - step
        return None

    def _get_solved(self, x: Array, p: Array) -> Array:
        """Return the state vector that solves the equations."""
        problem = self.problem_
        indices = problem.unknowns
        if not indices.size:
            return np.asarray(problem.update(0.0, x, p), dtype=float) if problem.update is not None else x
        self._get_kernel().prepare(problem)
        solution = x.copy()
        newton = self._get_newton_solved(x, p) if self.method == 'auto' else None
        if newton is not None:
            solution[indices] = newton
            return solution
        methods = ('hybr', 'lm') if self.method == 'auto' else (self.method,)
        for method in methods:
            result = root(
                self._get_residuals,
                x[indices],
                args=(x, p),
                jac=self._get_jacobian,
                method=method,
                tol=self.tolerance,
            )
            residual = float(np.max(np.abs(self._get_residuals(result.x, x, p))))
            if result.success and residual <= self.tolerance:
                break
        else:
            equations = ', '.join(f'{name}: {value} == 0' for name, value in problem.equations.items() if value != 0)
            error_msg = (
                f'The numerical solve of the equations {equations} did not converge: the largest residual is '
                f'{residual:.6g}, above the tolerance {self.tolerance:g}. Give an initial state closer to a real '
                'solution, or check that one exists.'
            )
            raise SolverError(error_msg)
        solution[indices] = result.x
        return solution

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the solver for a problem and solve its equations."""
        super()._prepare(context)
        self.initial_state_ = self._get_solved(self.problem_.initial_state, self.problem_.initial_constants)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Return the state unchanged.

        The state was solved for the one frame of the run.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The constant vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector.
        """
        return x
