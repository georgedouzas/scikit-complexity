"""Value of a global operator applied to an expression."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import scipy.sparse
from sage.all__sagemath_symbolics import Expression

from .._utils import symbol
from ._base import BaseKernel
from ._expression_printer import ExpressionPrinter
from ._run_state import RunState


class FieldOperatorKernel(BaseKernel):
    """A kernel of an operator that acts on a whole field at once.

    Some laws of a field read an operator of a whole field, such as the gradient of a potential solved in Fourier space
    or the Laplacian of a finite element mesh, rather than the values of a few neighbours. The kernel evaluates the
    expression the operator acts on at every site and applies the Fourier multiplier or the sparse matrix to it. It
    computes the forces of a charged plasma, the pressure of a fluid, and the potential of a gravitating cloud.

    Read more in the user guide, under Extend the library.

    Args:
        operand:
            The expression of member symbols the operator acts on.

        symbols:
            The symbols of the operand in the order its function takes them.

        operator:
            The operator on the operand's values at every site.

        multiplier:
            The Fourier multiplier of a spectral operator, or `None`.

        dimensions:
            The lattice shape of a spectral operator, or `None`.

        matrix:
            The sparse matrix of an operator that acts on the sites as one, such as the finite element Laplacian, or
            `None` for spectral operators.

        displacement:
            The displacement along every axis of a read at shifted positions, expressions of the operand's symbols that
            `operator` takes after the operand's values, or `None`.

    Attributes:
        values_:
            The operator applied to the operand values at every site of the last run.

    See Also:
        LinearTerm: A fixed linear operator in the rate of a field.

    Examples:
        >>> from skcomplex.core.engine.problems import BaseKernel
        >>> from skcomplex.core.engine.problems._field_operator_kernel import FieldOperatorKernel
        >>> issubclass(FieldOperatorKernel, BaseKernel)
        True
    """

    values_: npt.NDArray[np.float64]

    def __init__(
        self,
        operand: Expression,
        symbols: list[Expression],
        operator: Callable[..., npt.NDArray[np.float64]],
        multiplier: npt.NDArray[np.complex128] | None = None,
        dimensions: tuple[int, ...] | None = None,
        *,
        matrix: scipy.sparse.sparray | None = None,
        displacement: list[Expression] | None = None,
    ) -> None:
        self.operand = operand
        self.symbols = symbols
        self.operator = operator
        self.multiplier = multiplier
        self.dimensions = dimensions
        self.matrix = matrix
        self.displacement = displacement

    @functools.cached_property
    def _function(self) -> Callable[..., object]:
        """NumPy function of the operand and the displacement, compiled once."""
        printer = ExpressionPrinter(time=symbol('t'), compiled=True).prepare(self.symbols)
        return ExpressionPrinter._get_function_of(printer.apply([self.operand, *(self.displacement or [])]).code_)

    def get_operand_values(self, t: float, values: Sequence[object], size: int) -> npt.NDArray[np.float64]:
        """Return the operand at every site, stacked over the displacement.

        The operand is evaluated from the values of its symbols.

        Args:
            t:
                The time.

            values:
                The values of the operand's symbols.

            size:
                The number of sites.

        Returns:
            operand:
                The operand's value at every site, or one row of the operand and one per axis of the displacement.
        """
        computed = [
            np.broadcast_to(np.asarray(item, dtype=float), (size,))
            for item in ExpressionPrinter._get_values_of(self._function(t, *values))
        ]
        return computed[0] if self.displacement is None else np.stack(computed)

    def _apply(self, inputs: RunState | None) -> None:
        """Set the operator applied to the operand values at every site.

        The operand values are the `x` of `inputs`.
        """
        state = self._get_state_of(inputs)
        self.values_ = self.operator(state.x) if self.displacement is None else self.operator(state.x[0], state.x[1:])
