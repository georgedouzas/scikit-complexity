"""Define the types that only the engine reads."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Protocol, runtime_checkable

import numpy.typing as npt
import scipy.sparse
from mesa.discrete_space import Network, OrthogonalMooreGrid, OrthogonalVonNeumannGrid
from mesa.experimental.continuous_space import ContinuousSpace as MesaContinuousSpace
from sage.all__sagemath_symbolics import Expression
from sage.structure.element import RingElement

from ..types import AnyArray, Array, ComplexArray, Indices, IntArray, IntTuple, Observable

__all__: list[str] = [
    'Arrays',
    'Dissipators',
    'FixCommand',
    'Generators',
    'PairArguments',
]

type Sparse = scipy.sparse.csr_array
type Pairs = tuple[Indices, Indices]
type OptionalPairs = Pairs | None
type EdgesFound = tuple[Indices, Indices, Indices | None]
type Arrays = list[AnyArray]
type Parts = tuple[Expression, Expression]
type Chain = tuple[tuple[str, int], ...]
type Terms = list[tuple[Expression, Chain, Expression]]
type PrintedKey = int
type NumericFunction = Callable[[float, Mapping[str, object]], object]
type GridFunction = Callable[..., Array]
type ObservableFunction = Callable[[float, Array, Array, Mapping[str, object]], object]
type ReadFunction = Callable[[Array, Array, OptionalPairs, float], object]
type ScalarsFunction = Callable[[float, Array, Array], list[float]]
type StepFunction = Callable[[float, Array, Array, Array], Array]
type Interpolant = Callable[[float], Array]
type BoundaryFunction = Callable[[float, Array, Array], Array]
type InterpolatingStepFunction = Callable[[float, Array, float, float], tuple[Array, Interpolant]]
type AgentsFunction = Callable[[str], Sequence[object] | None]
type PairArguments = Callable[[Callable[[str], Array]], str]
type FixCommand = Callable[..., str]
type Cost = Callable[[SimpleNamespace], object] | float
type Drawn = dict[str, Array]
type CellShape = tuple[IntArray, Array, Array]
type CellGrid = tuple[CellShape, IntArray, IntArray, IntArray]
type PeriodicBox = tuple[Array, bool]
type Cone = tuple[Array, float, bool]
type CellSearch = tuple[CellGrid, Cone, PeriodicBox]
type FoundNeighbors = tuple[IntArray, Array, bool]
type Positions = Callable[..., npt.ArrayLike] | Sequence[str]
type Outline = Callable[..., Sequence[npt.ArrayLike]] | Sequence[npt.ArrayLike]
type Marks = Callable[..., npt.ArrayLike] | Sequence[Sequence[float]]
type Colors = tuple[int, int, int] | list[tuple[int, int, int, int]]
type Generators = list[tuple[str, Expression]]
type Dissipators = list[tuple[str, Expression, object]]
type Declared = dict[str, tuple[str, Observable]]
type Number = RingElement | int | float | complex
type MesaSpace = OrthogonalMooreGrid | OrthogonalVonNeumannGrid | Network | MesaContinuousSpace
type SpectralBlock = tuple[IntTuple, list[Indices], ComplexArray]


@runtime_checkable
class HilbertSpaceProtocol(Protocol):
    """A protocol of the vector space of the states of a subsystem, such as a qubit.

    A field package defines the elements of subsystems, such as a qubit with its two states and its Pauli operators,
    which hold their space as the plain keywords `dimension`, `operators`, `basis`, and `display`, and the operator
    compiler reads them and the compiler of its systems. An element that holds such a space, or a plain element whose
    values hold an object of the protocol, and that declares a complex value is a subsystem, and a group of them is the
    tensor product of their spaces. The operator compiler checks the space, and a dimension of `None` takes none. It
    describes a qubit of a quantum computer, a spin of a magnet, and an atom in a cavity.

    Read more in the user guide, under Extend the library.

    See Also:
        OperatorKernel: A matrix that the compiler builds from the operators of the space.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.engine.compile import OperatorCompiler
        >>> from skcomplex.core.engine.types import HilbertSpaceProtocol
        >>> class Qubit:
        ...     dimension, basis, display = 2, {'up': 0, 'down': 1}, 'z'
        ...     operators = {'z': (np.diag([1.0, -1.0]), True)}
        ...     def _get_compiler(self):
        ...         return OperatorCompiler()
        >>> space = Qubit()
        >>> isinstance(space, HilbertSpaceProtocol), space.dimension
        (True, 2)
    """

    @property
    def dimension(self) -> int | None:
        """The dimension of the space, or `None` for no space."""

    @property
    def operators(self) -> Mapping[str, tuple[npt.ArrayLike, bool]] | None:
        """The matrix and the Hermitian flag of every local operator by name, or `None`."""

    @property
    def basis(self) -> Mapping[str, int] | None:
        """The index of every basis state by label, or `None` for none."""

    @property
    def display(self) -> str | None:
        """The operator whose expectation visuals show for a group, or `None`."""

    def _get_compiler(self) -> object:
        """Return the compiler of the systems of the space."""
