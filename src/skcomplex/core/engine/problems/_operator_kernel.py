"""Sparse matrix on the whole Hilbert space with a symbolic coefficient."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Iterable

import numpy as np
import scipy.sparse as sp
from sage.all__sagemath_symbolics import Expression

from ...types import Array
from .._utils import symbol
from ._base import BaseKernel
from ._run_state import RunState


class OperatorKernel(BaseKernel):
    """A kernel of a sparse matrix on the whole Hilbert space, with a coefficient.

    It holds the matrix of an operator on all subsystems, such as the coupling of two qubits, and the compiled function
    of its coefficient, which may change with the parameters and the time. A solver of operator problems multiplies the
    state by the sum of these kernels. It moves qubits, spin chains, and atoms in a cavity.

    Read more in the user guide, under Extend the library.

    Args:
        matrix:
            The sparse matrix.

        coefficient:
            The symbolic coefficient, 1 for a constant matrix.

        function:
            The function `c(t, p)` of the coefficient, or `None` for a constant matrix.

    Attributes:
        values_:
            The coefficient at the time and the parameters of the state of the last run.

    See Also:
        BaseKernel: The base of every kernel.

    Examples:
        >>> from skcomplex.core.engine.problems import OperatorKernel
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.engine.compile import OperatorCompiler
        >>> from skcomplex.core.systems import System
        >>> class Qubit:
        ...     dimension, basis, display = 2, {'up': 0, 'down': 1}, 'z'
        ...     operators = {'z': (np.diag([1.0, -1.0]), True)}
        ...     def _get_compiler(self):
        ...         return OperatorCompiler()
        >>> system = System(elements=[Element('a', values={'psi': 'up', 'hilbert': Qubit()})])
        >>> problem = OperatorCompiler().prepare(system).apply().problem_
        >>> isinstance(problem.generator[0], OperatorKernel)
        True
    """

    values_: complex

    def __init__(
        self,
        matrix: sp.csr_array,
        coefficient: Expression,
        function: Callable[[float, Array], complex] | None = None,
    ) -> None:
        self.matrix = matrix
        self.coefficient = coefficient
        self.function = function

    @property
    def time_dependent(self) -> bool:
        """Whether the coefficient depends on time."""
        return bool(self.coefficient.has(symbol('t')))

    def _apply(self, inputs: RunState | None) -> None:
        """Set the coefficient at the time and the parameters of the state.

        A constant matrix has coefficient 1.

        Args:
            inputs:
                The state.
        """
        state = self._get_state_of(inputs)
        self.values_ = 1 + 0j if self.function is None else self.function(state.t, state.p)

    @staticmethod
    def _get_coefficient_of(value: object) -> complex:
        """Return the value a lowered coefficient function computed."""
        if not isinstance(value, int | float | complex | np.number):
            error_msg = f'A coefficient function computes a number, not a {type(value).__name__}.'
            raise TypeError(error_msg)
        return complex(value)

    @staticmethod
    def _sum_matrices(matrices: Iterable[sp.csr_array], size: int) -> sp.csr_array:
        """Return the sum of sparse matrices, the zero matrix without any."""
        total = sp.csr_array((size, size), dtype=complex)
        for matrix in matrices:
            total = total + matrix
        return sp.csr_array(total)
