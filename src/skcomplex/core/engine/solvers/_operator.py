"""Advance operator problems with QuTiP."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..._tags import SolverTags, Tags
from ...errors import SolverError
from ...extras import load_extra
from ...types import Array
from ..problems import OperatorKernel, OperatorProblem, RunState
from ._base import BaseSolver

MAX_DIMENSION = 2**20


class OperatorSolver(BaseSolver[OperatorProblem]):
    """A base of the solvers that step operator problems with QuTiP.

    It runs evolutions on a Hilbert space with a stepwise QuTiP solver, from the extra `physics-quantum`. The solver is
    created at the first frame and again whenever the parameters change, from the current state, so a parameter update
    or a schedule applies from the next frame on. Coefficients that depend on time stay functions of time, and the
    others are folded into constant matrices. Its subclasses solve closed systems, open systems, and quantum jumps.

    Read more in the user guide, under Solvers.

    Args:
        atol:
            The absolute tolerance of the integrator.

        rtol:
            The relative tolerance of the integrator.

        nsteps:
            The largest number of internal steps between two frames.

        max_dimension:
            The largest dimension of the Hilbert space the solver accepts, which compiling checks.

    See Also:
        UnitarySolver: Solves the linear evolution of a pure state.
        LindbladSolver: Solves the Lindblad master equation of an open system.
        JumpTrajectoriesSolver: Samples the master equation by random jumps of a pure state.

    Examples:
        >>> from skcomplex.core.engine.solvers import LindbladSolver, OperatorSolver
        >>> solver = LindbladSolver(max_dimension=64)
        >>> isinstance(solver, OperatorSolver), solver.max_dimension
        (True, 64)
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'operator dynamics',
                time=frozenset({'continuous'}),
                law_forms=frozenset({'operator'}),
                orders=frozenset({'integer'}),
            ),
            extras=frozenset({'physics-quantum'}),
        )

    def __init__(
        self,
        atol: float = 1e-12,
        rtol: float = 1e-10,
        nsteps: int = 100_000,
        max_dimension: int = MAX_DIMENSION,
    ) -> None:
        self.atol = atol
        self.rtol = rtol
        self.nsteps = nsteps
        self.max_dimension = max_dimension

    def _load_qutip(self) -> ModuleType:
        """Return QuTiP, which the extra `physics-quantum` installs."""
        return load_extra('qutip', 'physics-quantum', type(self).__name__)

    def _get_operator(self, terms: Sequence[OperatorKernel], p: Array) -> object:
        """Return the QuTiP operator of terms at fixed parameters.

        The operator is constant or a function of time.
        """
        qutip = self._load_qutip()
        problem = self.operator_
        dims = [list(problem.dimensions)] * 2
        size = math.prod(problem.dimensions)
        constant = qutip.Qobj(sp.csr_array((size, size), dtype=complex), dims=dims)
        varying: list[list[object]] = []
        for term in terms:
            matrix = qutip.Qobj(term.matrix, dims=dims)
            if term.time_dependent:
                varying.append([matrix, self._get_coefficient(term, p)])
            else:
                constant = constant + term.apply(RunState(0.0, np.zeros(0), p)).values_ * matrix
        return qutip.QobjEvo([constant, *varying]) if varying else constant

    def _get_ket(self, vector: npt.NDArray[np.complex128]) -> object:
        """Return a state vector as a QuTiP ket with the dimensions of the problem."""
        dimensions = list(self.operator_.dimensions)
        return self._load_qutip().Qobj(vector.reshape(-1, 1), dims=[dimensions, [1] * len(dimensions)])

    def _start_state(self, x: Array) -> object:
        """Return the QuTiP state a solver starts from."""
        problem = self.operator_
        state = problem._get_state_of(x)
        if problem.pure:
            return self._get_ket(state)
        return self._load_qutip().Qobj(state, dims=[list(problem.dimensions)] * 2)

    def _get_stored(self, values: npt.NDArray[np.complex128]) -> Array:
        """Return the matrix of a QuTiP state as a state vector of the problem."""
        problem = self.operator_
        entry = problem.states.get_entry(problem.states.names[0])
        if problem.pure:
            return entry.encode(values.ravel())
        if values.shape[1] == 1:
            values = np.outer(values, values.conj())
        return entry.encode(values)

    @property
    def _options(self) -> dict[str, object]:
        """Options of the QuTiP solvers."""
        return {'atol': self.atol, 'rtol': self.rtol, 'nsteps': self.nsteps}

    def _create(self, p: Array) -> object:
        """Return the QuTiP solver at fixed parameters.

        Args:
            p:
                The parameter vector.

        Returns:
            solver:
                The QuTiP solver of the subclass.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    def _start(self, x: Array, t: float) -> None:
        """Start the QuTiP solver from a state at a time."""
        self.solver_.start(self._start_state(x), t)

    def _get_unsupported(self, problem: OperatorProblem) -> list[str]:
        """Return a description of every component of an operator problem the solver skips.

        These are the components the solver does not run.
        """
        del problem
        return []

    def _prepare(self, context: OperatorProblem | None) -> None:
        """Check that the solver runs the operator problem.

        Its QuTiP solver is created at the first frame.

        Args:
            context:
                The compiled problem.

        Raises:
            SolverError:
                The problem is not of the operator form, or has dissipators or a density matrix the solver does not run.
        """
        super()._prepare(context)
        problem = self.problem_
        unsupported = (
            self._get_unsupported(problem) if isinstance(problem, OperatorProblem) else ['a classical problem']
        )
        if unsupported:
            error_msg = f'{type(self).__name__} cannot run this system. Unsupported: {", ".join(unsupported)}.'
            raise SolverError(error_msg)
        self.operator_: OperatorProblem = problem
        self.solver_: Any = None
        self.parameters_: Array | None = None

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Advance the state from time `t` to time `until` with the QuTiP solver.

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
                The state vector at time `until`.
        """
        if self.solver_ is None or self.parameters_ is None or not np.array_equal(p, self.parameters_):
            self.solver_ = self._create(p)
            self.parameters_ = p.copy()
            self._start(x, t)
        return self._get_stored(self.solver_.step(until).full())

    @staticmethod
    def _get_coefficient(term: OperatorKernel, p: Array) -> Callable[[float], complex]:
        """Return the coefficient of a term as a function of time, at fixed parameters."""
        parameters = p.copy()

        def value(t: float) -> complex:
            return term.apply(RunState(t, np.zeros(0), parameters)).values_

        return value
