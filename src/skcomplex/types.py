"""Define the types that every layer of the library reads, such as roles.

A role is the path of an element that an interaction binds, such as `'ball'` for `target: Role` or `('h2', 'o2')` for
`reactants: tuple[Role, ...]`. A visual is the pair of a kind and its options that draws an element, such as `('points',
{'position': 'x'})`. An axis is the tuple `(name, size, low, high, periodic)` of an extra axis of a phase space, such as
`('v', 128, -6.0, 6.0, False)`. A Wiener process is the tuple `(label, dimension, covariance)` that a noise role binds,
such as `('market', 2, [[1.0, 0.5], [0.5, 1.0]])`, where `covariance` is `None` for the identity, and interactions that
bind the same label share the processes.

The values users write in signatures and settings live here too. The markers `Member`, `Period`, `Quantity` and `Tensor`
annotate a value of an element, such as `Annotated[float, Period(2 * pi)]` for an angle, and `PerMember` annotates a
constant of an interaction with one value per member of a group. The state domains `MatrixGroup`, `PowerSeries` and
`Subshift` give the values a state takes besides a Sage set. A `Call` stands for a Python function in a law, and an
`Observable` names a number a run records. A `Step` is what a solver moves, and a `StructureState` holds the structures
a solver keeps outside the state vector.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import math
import numbers
from _pickle import PicklingError
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from multiprocessing.reduction import ForkingPickler
from typing import TypedDict

import numpy as np
import numpy.typing as npt
import scipy.stats
from sage.all__sagemath_symbolics import GF, QQ, RR, PowerSeriesRing
from sage.rings import power_series_ring_element
from sage.rings.power_series_ring import PowerSeriesRing_generic
from sage.rings.ring import Field
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from .enums import ElementKind, SymmetryKind
from .errors import ValidationError

MATRIX_GROUPS = ('SU', 'U')
PARTS = 2
TENSOR_DIMENSIONS = (2, 3)
VALUE_READER = 'get_value'

__all__: list[str] = [
    'AnyArray',
    'Array',
    'Axis',
    'Call',
    'ComplexArray',
    'Declaration',
    'Indices',
    'IntArray',
    'IntTuple',
    'MatrixGroup',
    'Member',
    'Observable',
    'Pair',
    'PerMember',
    'Period',
    'PowerSeries',
    'Preference',
    'ProcessKey',
    'Quantity',
    'Role',
    'Step',
    'StructureState',
    'Subshift',
    'Tensor',
    'VectorFunction',
    'Visual',
    'WienerProcess',
    'check_random_state',
]

type Array = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]
type Indices = npt.NDArray[np.intp]
type ComplexArray = npt.NDArray[np.complex128]
type AnyArray = npt.NDArray[np.generic]
type IntTuple = tuple[int, ...]
type Pair = tuple[int, int]
type VectorFunction = Callable[[float, Array, Array], Array]
type ProcessKey = tuple[str, str, str | int]
type Preference = Callable[[object, object], float]
type Role = str
type Axis = tuple[str, int, float, float, bool]
type WienerProcess = tuple[str, int, object]
type Visual = tuple[str | type, Mapping[str, object]]


@dataclass(frozen=True)
class Call:
    """A law value that a Python function computes.

    It hands the value of a law to a function, such as `DynamicLaw(target=s.cell.n, rate=Call(growth, (s.cell.n,)))`
    inside an interaction, which calls `growth(t, n)` for the rate of every cell. The function runs once per member or
    pair and returns a number for a scalar target, or one number per entry for a vector target. The Numba backend calls
    a function that Numba compiles inside its own compiled loops, and the NumPy backend calls any function. A law that
    sets `relative`, `random`, or `vectorized` runs in Python on every backend. It reads a measured input from a table,
    asks a weather model for the rain on a crop, and runs a trained network for the force on a robot.

    Read more in the user guide, under Laws.

    Args:
        function:
            The function `f(t, *arguments)`, or `f(t, values)` when `arguments` is `None` or `relative` is true.

        arguments:
            The symbolic expressions whose values are passed to the function, or `None` to pass the mapping from the
            dotted name of every value and constant to its value.

        relative:
            Whether to pass the mapping with the names of the component of the law, such as `x` for a value of the
            element itself and `target.x` for a value of the element bound to the role `target`. Those names do not
            depend on the label of the component or the system that holds it. It takes no `arguments`.

        random:
            Whether to pass the random generator of the run as the keyword argument `random_state`, so that one seed
            repeats the run.

        vectorized:
            Whether to call the function once per evaluation with one array per argument, instead of once per member
            or pair. It returns one value, or one value per member or pair.

    See Also:
        DynamicLaw: Takes a call as its rate, its update, or the condition of an event.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.types import Call
        >>> n = var('n')
        >>> DynamicLaw(target=n, rate=Call(lambda t, n: 2 * n, (n,))).get_params()['rate'].arguments
        (n,)
    """

    function: object
    arguments: tuple[object, ...] | None = ()
    relative: bool = False
    random: bool = False
    vectorized: bool = False

    def _check(self) -> None:
        """Raise an error for a relative call with arguments, two ways to read values."""
        if self.relative and self.arguments:
            error_msg = (
                f'A Call of {self.function!r} is relative and has the arguments {self.arguments!r}. A relative '
                'call reads its values by name, so remove the arguments or `relative=True`.'
            )
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class MatrixGroup:
    """A group of unitary matrices of one size, the values of a state.

    A unitary matrix keeps the length of every complex vector it multiplies, and the group is `U(n)` of all of them or
    `SU(n)` of those with determinant 1, such as `MatrixGroup('SU', 2)` for the rotations of a spin. A state of the
    group holds each matrix by the real and imaginary components of its entries in row order, `2 n^2` numbers. The
    product of the matrices along a path of edges, inverting those walked against their direction, is the holonomy of
    the path. It holds the links of a lattice gauge theory, the rotations of a rigid body, and the gates of a quantum
    circuit.

    Read more in the user guide, under Elements.

    Args:
        name:
            `'SU'` for the special unitary group, or `'U'` for the unitary group.

        degree:
            The number of rows and columns of the matrices.

    Raises:
        ValidationError:
            The name is unknown, or the degree is not a positive integer.

    See Also:
        PowerSeries: Values that are truncated power series.
        TensorEntries: The independent components of a matrix value.

    Examples:
        >>> from skcomplex.types import MatrixGroup
        >>> group = MatrixGroup('SU', 2)
        >>> group.size, group.identity.tolist()
        (8, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    """

    name: str = 'SU'
    degree: int = 2

    def _check(self) -> None:
        """Raise an error for an unknown group or a degree that is not a positive integer.

        Raises:
            ValidationError:
                The name is unknown, or the degree is not a positive integer.
        """
        if self.name not in MATRIX_GROUPS:
            error_msg = f'The name of MatrixGroup is {self.name!r}. Use one of {", ".join(MATRIX_GROUPS)}.'
            raise ValidationError(error_msg)
        if not isinstance(self.degree, int) or self.degree < 1:
            error_msg = f'The degree of MatrixGroup is {self.degree!r}. Give a positive integer.'
            raise ValidationError(error_msg)

    @functools.cached_property
    def size(self) -> int:
        """Number of real components of a matrix of the group."""
        return PARTS * self.degree**2

    @functools.cached_property
    def identity(self) -> Array:
        """Components of the identity matrix."""
        return self.get_components_of(np.eye(self.degree, dtype=complex))

    def get_matrices_of(self, components: npt.ArrayLike) -> ComplexArray:
        """Return the matrices of real components on the last axis.

        Args:
            components:
                The components, `2 n^2` on the last axis.

        Returns:
            matrices:
                The complex matrices on the last two axes.

        Raises:
            ValidationError:
                The last axis does not hold `2 n^2` components.

        Examples:
            >>> from skcomplex.types import MatrixGroup
            >>> MatrixGroup('U', 1).get_matrices_of([0.0, 1.0]).tolist()
            [[1j]]
        """
        array = np.asarray(components, dtype=float)
        if array.shape[-1:] != (self.size,):
            error_msg = (
                f'A matrix of {self.name}({self.degree}) has {self.size} real components, but the values have the '
                f'shape {array.shape}.'
            )
            raise ValidationError(error_msg)
        parts = array.reshape(*array.shape[:-1], self.degree, self.degree, PARTS)
        return parts[..., 0] + 1j * parts[..., 1]

    def get_components_of(self, matrices: npt.ArrayLike) -> Array:
        """Return the real components of matrices on the last two axes.

        Args:
            matrices:
                The complex matrices on the last two axes.

        Returns:
            components:
                The components, `2 n^2` on the last axis.

        Examples:
            >>> from skcomplex.types import MatrixGroup
            >>> MatrixGroup('U', 1).get_components_of([[1j]]).tolist()
            [0.0, 1.0]
        """
        array = np.asarray(matrices, dtype=complex)
        return np.stack([array.real, array.imag], axis=-1).reshape(*array.shape[:-2], self.size)

    def get_projection_of(self, matrices: npt.ArrayLike) -> ComplexArray:
        """Return the nearest matrices of the group.

        They undo the rounding of repeated products. The unitary factor of the polar decomposition is the nearest
        unitary matrix, and for `SU(n)` it is divided by the principal `n`-th root of its determinant.

        Args:
            matrices:
                The complex matrices on the last two axes.

        Returns:
            projected:
                The matrices of the group.

        Examples:
            >>> import numpy as np
            >>> from skcomplex.types import MatrixGroup
            >>> projected = MatrixGroup('SU', 2).get_projection_of(1.01 * np.eye(2))
            >>> bool(np.allclose(projected, np.eye(2)))
            True
        """
        left, _, right = np.linalg.svd(np.asarray(matrices, dtype=complex))
        unitary = left @ right
        if self.name == 'U':
            return unitary
        phase = np.exp(1j * np.angle(np.linalg.det(unitary)) / self.degree)
        return unitary / phase[..., None, None]

    def get_near_identity_of(
        self,
        random_state: int | np.random.Generator | None,
        width: float,
        count: int,
    ) -> ComplexArray:
        """Return random matrices of the group near the identity.

        They are `exp(i width H)` for random Hermitian `H`. The entries of `H` are standard normal up to Hermitian
        symmetry, and traceless for `SU(n)`. A matrix and its inverse are equally likely, so a move by these matrices is
        symmetric.

        Args:
            random_state:
                The seed or the generator of the draws, or `None` for fresh entropy.

            width:
                The spread of the matrices around the identity.

            count:
                The number of matrices.

        Returns:
            matrices:
                The matrices, one per row of the first axis.

        Examples:
            >>> import numpy as np
            >>> from skcomplex.types import MatrixGroup
            >>> moves = MatrixGroup('SU', 3).get_near_identity_of(0, 0.1, 4)
            >>> bool(np.allclose(np.linalg.det(moves), 1.0))
            True
        """
        rng = check_random_state(random_state)
        shape = (count, self.degree, self.degree)
        draws = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        hermitian = (draws + np.conj(np.swapaxes(draws, -1, -2))) / 2
        if self.name == 'SU':
            trace = np.trace(hermitian, axis1=-2, axis2=-1).real / self.degree
            hermitian = hermitian - trace[:, None, None] * np.eye(self.degree)
        values, vectors = np.linalg.eigh(hermitian)
        rotations = (vectors * np.exp(1j * width * values)[:, None, :]) @ np.conj(np.swapaxes(vectors, -1, -2))
        return np.asarray(rotations, dtype=complex)

    def get_uniform_of(self, random_state: int | np.random.Generator | None, count: int) -> ComplexArray:
        """Return matrices drawn from the Haar measure of the group.

        SciPy draws unitary matrices from the Haar measure of `U(n)`, and dividing by the principal `n`-th root of the
        determinant keeps the Haar measure of `SU(n)`.

        Args:
            random_state:
                The seed or the generator of the draws, or `None` for fresh entropy.

            count:
                The number of matrices.

        Returns:
            matrices:
                The matrices, one per row of the first axis.

        Examples:
            >>> import numpy as np
            >>> from skcomplex.types import MatrixGroup
            >>> draws = MatrixGroup('SU', 2).get_uniform_of(0, 5)
            >>> draws.shape, bool(np.allclose(np.linalg.det(draws), 1.0))
            ((5, 2, 2), True)
        """
        rng = check_random_state(random_state)
        if self.degree == 1:
            unitary = np.exp(2j * np.pi * rng.random(count)).reshape(count, 1, 1)
        else:
            drawn = scipy.stats.unitary_group.rvs(self.degree, size=count, random_state=rng)
            unitary = np.asarray(drawn, dtype=complex).reshape(count, self.degree, self.degree)
        if self.name == 'U':
            return unitary
        return self.get_projection_of(unitary)

    def get_holonomy_of(self, matrices: npt.ArrayLike, edges: npt.ArrayLike, signs: npt.ArrayLike) -> ComplexArray:
        """Return the path-ordered products of the matrices of the edges along paths.

        Every path is a row of edges on the last axis with the sign of its traversal, 1 along the orientation of the
        edge, -1 against it, and 0 for padding that contributes the identity.

        Args:
            matrices:
                The matrix of every edge, one per row of the first axis.

            edges:
                The edges of the paths, in path order on the last axis.

            signs:
                The sign of the traversal of every edge, of the shape of `edges`.

        Returns:
            holonomies:
                The product along every path, with the shape of the paths and the matrix on the last two axes.

        Raises:
            ValidationError:
                The edges and the signs do not have the same shape, or a sign is not 1, -1, or 0.

        Examples:
            >>> import numpy as np
            >>> from skcomplex.types import MatrixGroup
            >>> group = MatrixGroup('U', 1)
            >>> phases = np.exp(1j * np.array([0.5, 0.25])).reshape(2, 1, 1)
            >>> round(float(np.angle(group.get_holonomy_of(phases, [0, 1], [1, -1]))[0, 0]), 12)
            0.25
        """
        array = np.asarray(matrices, dtype=complex)
        path = np.asarray(edges, dtype=np.intp)
        turn = np.asarray(signs)
        if path.shape != turn.shape or not np.isin(turn, (-1, 0, 1)).all():
            error_msg = (
                f'A path takes one sign of 1, -1, or 0 per edge, but got edges of the shape {path.shape} and signs '
                f'{np.unique(turn).tolist()} of the shape {turn.shape}.'
            )
            raise ValidationError(error_msg)
        identity = np.eye(self.degree, dtype=complex)
        product = np.broadcast_to(identity, (*path.shape[:-1], self.degree, self.degree)).copy()
        for step in range(path.shape[-1]):
            factor = array[np.where(turn[..., step] == 0, 0, path[..., step])]
            factor = np.where((turn[..., step] < 0)[..., None, None], np.conj(np.swapaxes(factor, -1, -2)), factor)
            product = product @ np.where((turn[..., step] == 0)[..., None, None], identity, factor)
        return product


class Declaration(TypedDict, total=False):
    """A declaration of a state, a constant, or a role, as a dict of its fields.

    A component gives it from `get_declarations`, and a component that declares variables from data writes it beside
    each value, such as `(100.0, {'kind': 'state', 'order': 2})` for a state of order 2. A state sets
    `domain`, `vector`, `order`, `lags`, `initial`, `period`, `quantity`, `history`, `reference`, `role`, `tensor`,
    `algebraic`, `group`, and `n_dim`. A constant sets `domain`, `vector`, `per`, `control`, `bounds`, `shape`,
    `n_dim`, and `tensor`. A role sets `variadic`, `noise`, `optional`, `elements`, `states`, and `domains`. It declares
    the number of infected people, the rate of a reaction, and the prey of a predator.

    Read more in the user guide, under Extend the library.

    Args:
        kind:
            `'state'`, `'constant'`, or `'role'`.

        domain_tag:
            The domain tag of a state or a constant, such as `'real'`, which a component gives and never reads.

        domain:
            The Sage set of the values, such as `RR`, or a `Subshift`, or `None` for a structure rewritten as a whole.

        vector:
            Whether the value has one component per dimension of its space.

        order:
            The order of the highest time derivative of a state that laws give.

        lags:
            The number of past values a state keeps for difference equations.

        initial:
            The initial values of the derivatives or of the past values of a state.

        period:
            The period the values of a state wrap around, or `None`.

        quantity:
            The conserved quantity a state holds, or `None`.

        history:
            The values of a state before the start, which delayed laws read, or `None`.

        reference:
            The path of the group a member of which a state names by its id, or `None`.

        role:
            What a state means in space, such as `'position'`, or `None`.

        tensor:
            The symmetry of a rank 2 tensor value, such as `'symmetric'`, or `None`.

        algebraic:
            Whether the equations of the system fix a state at every time.

        group:
            The matrix group whose elements a state takes, or `None`.

        n_dim:
            The number of components of a vector value, or `None` for the dimensions of its space.

        per:
            The variadic role a constant holds one value per entry of, or `None`.

        control:
            Whether a constant is a control, a state that a solver sets and no law changes.

        bounds:
            The lower and upper bound of a control, or `None`.

        shape:
            The roles whose group sizes give the shape of a constant, or `None`.

        variadic:
            Whether a role binds a sequence of entries.

        noise:
            Whether a role binds Wiener processes.

        optional:
            Whether a role may bind nothing.

        elements:
            The kinds of element a role accepts, empty for any.

        states:
            The names of the states a role reads.

        domains:
            The domain tags a role accepts, empty for any.

    See Also:
        BaseComponent: Gives the declarations of a component.

    Examples:
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.types import Declaration
        >>> declaration: Declaration = Interaction('pull', constants={'k': 1.0}).get_declarations()['k']
        >>> declaration['kind'], declaration['domain_tag']
        ('constant', 'real')
    """

    kind: str
    domain_tag: str | None
    domain: object
    vector: bool
    order: float
    lags: int
    initial: Sequence[object]
    period: float | None
    quantity: str | None
    history: object
    reference: str | None
    role: str | None
    tensor: str | None
    algebraic: bool
    group: MatrixGroup | None
    n_dim: int | None
    per: str | None
    control: bool
    bounds: tuple[float, float] | None
    shape: tuple[str, ...] | None
    variadic: bool
    noise: bool
    optional: bool
    elements: tuple[ElementKind, ...]
    states: tuple[str, ...]
    domains: tuple[str, ...]


@dataclass(frozen=True)
class Member:
    """A value that names a member of another group, such as a parent.

    It is written in `Annotated` beside the allowed values, such as `employer: Annotated[int, Member('firms')] =
    -1`. The value is the index of a member of that group, and -1 names none. When a member of the group is removed,
    every value that names it becomes -1, so a worker whose firm closes has no employer. A rule reads the member a value
    names with `agent.get_referenced('employer')`. It links a worker to a firm, a customer to a bank, and a child to a
    parent.

    Read more in the user guide, under Elements.

    Args:
        group:
            The label of the group whose members the value names, such as `'firms'`.

    See Also:
        Quantity: Marks a value whose total only flows change.
        Period: Marks a value that wraps around, such as an angle.

    Examples:
        >>> from skcomplex.types import Member
        >>> Member('firms').group
        'firms'
    """

    group: str

    def _check(self) -> None:
        """Raise an error for a group that is not a nonempty string.

        Raises:
            ValidationError:
                The group is not a nonempty string.
        """
        if not isinstance(self.group, str) or not self.group:
            error_msg = f"A member names a group by its label, such as Member('firms'), but it is {self.group!r}."
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class Observable:
    """A named value of a system that a run computes at every frame.

    A run computes it from the values of the system and records it in its trajectory under `<system path>/<label>`, or
    `<element>.<label>` for one element, such as the mean wealth of the traders in `Observable('mean_wealth',
    group='traders', variable='wealth')`. It is a function of the elements of the system, of one element, or of one
    member, or a reduction such as a sum or a mean over the members of a group. Laws of other systems read it through a
    role bound to its path. It measures the total population of an epidemic, the energy of a pendulum, and the
    magnetization of a lattice of spins.

    Read more in the user guide, under Observe.

    Args:
        label:
            The label of the observable, unique among the observables of its system.

        expression:
            A function of the namespace of the system, of the element, or of one member, or a symbolic expression.

        element:
            The label of an element or an interaction of the root system whose namespace the expression reads, or
            `None`.

        group:
            The path of the group to reduce over, relative to the system, or `None` for no reduction.

        kind:
            The reduction over the group, as `kind` of `reduction` names it, `'sum'`, `'mean'`, `'max'`, `'min'`,
            `'var'`, `'count'`, `'logsumexp'`, or a function of the array of member values.

        variable:
            The name of the member value to reduce, instead of an expression.

        function:
            A function `f(t, values)` of time and the mapping from the dotted name of every state and constant to its
            value, instead of an expression, for a system without agents. A module-level function, since observables are
            pickled.

    See Also:
        System: Takes observables as an argument of `simulate`.

    Examples:
        >>> from skcomplex.types import Observable
        >>> Observable('mean_wealth', group='traders', variable='wealth').kind
        'mean'
    """

    label: str
    expression: object = None
    element: str | None = None
    group: str | None = None
    kind: str | Callable[[AnyArray], object] = 'mean'
    variable: str | None = None
    function: Callable[[float, Mapping[str, object]], object] | None = None

    def _check(self) -> None:
        """Raise an error for an expression or a function reduction that cannot be pickled.

        An example is a lambda.

        Raises:
            ValidationError:
                The expression or the reduction cannot be pickled.
        """
        for name, value in (('expression', self.expression), ('reduction', self.kind), ('function', self.function)):
            try:
                ForkingPickler.dumps(value)
            except (PicklingError, AttributeError, TypeError) as error:
                error_msg = (
                    f'The {name} of the observable {self.label!r} cannot be pickled: {error}. Use a module-level '
                    'function or a symbolic expression instead of a lambda or a local function.'
                )
                raise ValidationError(error_msg) from error


@dataclass(frozen=True)
class PerMember:
    """A constant of an interaction with one value per member of a group.

    The group is the one a role binds. It is written in `Annotated` beside the allowed values, such as
    `m: Annotated[npt.ArrayLike, PerMember('consumers'), RealSet.closed_open(0, oo)] = 1.0` for the maintenance of every
    consumer species. A law that runs over the members of that group reads `s.m` as the value of its own member, as it
    reads `s.consumers.N`, a reduction over that group reads the value of every member it reduces, and a number stands
    for the same value for every member. An observable of the group reads it as `s.<interaction>.m`. The system compiles
    the constant once, with one entry per member, so `set_params` and a calibration move it as one constant. A role
    that binds a single element makes it a plain constant of one value, so `replicate` can give every replica its own
    value. The allowed values may be complex, `CC`, such as the constant `c` of `z**2 + c` at every point of a plane.
    In the `constants` of an interaction it also holds the values, such as `constants={'m': PerMember('consumers', [0.1,
    0.2])}`, and the group is then the label of the group that its laws read, or a role. It holds the growth rate of
    every species, the mortality of every consumer, and the threshold of every neuron.

    Read more in the user guide, under Interactions.

    Args:
        role:
            The name of the role or the label of the group, such as `'consumers'`.

        value:
            The values, one per member or one for every member, in the `constants` of an interaction, or `None` in
            `Annotated`.

    See Also:
        Member: Marks a value that names a member of another group.

    Examples:
        >>> from skcomplex.types import PerMember
        >>> PerMember('consumers').role
        'consumers'
    """

    role: str
    value: object = None

    def _check(self) -> None:
        """Raise an error for a role that is not a nonempty string.

        Raises:
            ValidationError:
                The role is not a nonempty string.
        """
        if not isinstance(self.role, str) or not self.role:
            error_msg = f"A constant per member names a role, such as PerMember('target'), but it is {self.role!r}."
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class Period:
    """A value that wraps around a period, such as `2 * pi` for an angle.

    It is written in `Annotated` beside the allowed values, such as `theta: Annotated[float, Period(2 * pi)] = 0.0`.
    The value is brought back within one period after every step, so `0` and `2 * pi` are the same angle. The analyses
    read a periodic value as a phase, or as a heading when its element moves in a space. It holds the angle of a
    pendulum, the phase of a firefly, and the heading of a bird.

    Read more in the user guide, under Elements.

    Args:
        length:
            The length of the period, a positive number.

    See Also:
        Quantity: Marks a value whose total only flows change.
        Tensor: Marks a value that holds a square matrix.

    Examples:
        >>> import math
        >>> from skcomplex.types import Period
        >>> round(Period(2 * math.pi).length, 4)
        6.2832
    """

    length: float

    def _check(self) -> None:
        """Raise an error for a length that is not a positive finite number.

        A number of Python, NumPy, or Sage is accepted, such as `2 * pi` with the `pi` of Sage.

        Raises:
            ValidationError:
                The length is not a positive finite number.
        """
        try:
            length = float(self.length)
        except (TypeError, ValueError):
            length = math.nan
        positive = math.isfinite(length) and length > 0
        if not positive or isinstance(self.length, bool | str):
            error_msg = f'A period has a positive length, such as Period(2 * pi), but it is {self.length!r}.'
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class PowerSeries:
    """A ring of power series cut after some terms, the values of a state.

    A value is a series `a_0 + a_1 t + a_2 t^2 + ...` kept by its first `order` coefficients, such as
    `PowerSeries(4)` for the terms up to `t^3`. Sums add the coefficients, and products multiply the series and drop
    the terms past the order, so the kept coefficients are exact. Local rules read the coefficients of every neighbour
    on a last axis, and `ring` converts them to Sage power series. It holds the generating functions of cellular
    automata, the counts of paths in a network, and the Taylor terms of an orbit.

    Read more in the user guide, under Elements.

    Args:
        order:
            The number of coefficients kept.

        field:
            `'QQ'` for the rationals, `'RR'` for the reals, or `'GF(p)'` for the whole numbers modulo a prime `p`.

        variable:
            The name of the variable of the series.

    Raises:
        ValidationError:
            The order is not a positive integer, or the field is unknown.

    See Also:
        MatrixGroup: Values that are unitary matrices.

    Examples:
        >>> from skcomplex.types import PowerSeries
        >>> series = PowerSeries(4)
        >>> series.multiply([1, 1, 0, 0], [1, -1, 0, 0]).tolist()
        [1.0, 0.0, -1.0, 0.0]
    """

    order: int = 8
    field: str = 'QQ'
    variable: str = 't'

    def _check(self) -> None:
        """Raise an error for an order that is not a positive integer or an unknown field.

        Raises:
            ValidationError:
                The order is not a positive integer, or the field is neither `'QQ'`, `'RR'`, nor `'GF(p)'`.
        """
        if isinstance(self.order, bool) or not isinstance(self.order, int) or self.order < 1:
            error_msg = f'The order of PowerSeries is {self.order!r}. Give a positive integer.'
            raise ValidationError(error_msg)
        text = self.field.replace(' ', '')
        if text not in {'QQ', 'RR'} and not (text.startswith('GF(') and text.endswith(')') and text[3:-1].isdigit()):
            error_msg = f"The field of PowerSeries is {self.field!r}. Use 'QQ', 'RR', or 'GF(p)' for a prime p."
            raise ValidationError(error_msg)

    @property
    def sage_field(self) -> Field:
        """Sage field of the coefficients."""
        text = self.field.replace(' ', '')
        if text == 'QQ':
            return QQ
        if text == 'RR':
            return RR
        return GF(int(text[3:-1]))

    @property
    def alphabet(self) -> object:
        """Sage set of the stored values of a coefficient.

        It is the field or the residues `0` to `p - 1` of a prime field.
        """
        if self.characteristic:
            return FiniteEnumeratedSet(list(range(self.characteristic)))
        return self.sage_field

    @property
    def characteristic(self) -> int:
        """Characteristic of the field, 0 for the rationals and the reals."""
        return int(self.sage_field.characteristic())

    @property
    def ring(self) -> PowerSeriesRing_generic:
        """Sage ring of power series over the field with the precision of the order."""
        return PowerSeriesRing(self.sage_field, self.variable, default_prec=self.order)

    def reduce(self, coefficients: npt.ArrayLike) -> Array:
        """Return coefficients reduced modulo the characteristic.

        They are unchanged over a field of characteristic 0.

        Args:
            coefficients:
                The coefficients on the last axis.

        Returns:
            coefficients:
                The reduced coefficients, as floats.
        """
        values = np.asarray(coefficients, dtype=float)
        return np.mod(np.rint(values), self.characteristic) if self.characteristic else values

    def multiply(self, first: npt.ArrayLike, second: npt.ArrayLike) -> Array:
        """Return the product of two series truncated at the order.

        The series are coefficient arrays on the last axis.

        Args:
            first:
                The coefficients of the first factor, whose leading axes broadcast with those of the second.

            second:
                The coefficients of the second factor.

        Returns:
            product:
                The coefficients of the product, `sum_{j <= i} a_j b_{i - j}` at every power `i` below the order.
        """
        first_values = np.asarray(first, dtype=float)
        second_values = np.asarray(second, dtype=float)
        shape = np.broadcast_shapes(first_values.shape[:-1], second_values.shape[:-1])
        product = np.zeros((*shape, self.order))
        for power in range(self.order):
            product[..., power:] += first_values[..., power, None] * second_values[..., : self.order - power]
        return self.reduce(product)

    def get_series_of(self, coefficients: npt.ArrayLike) -> power_series_ring_element.PowerSeries:
        """Return the series of the ring with some coefficients.

        Args:
            coefficients:
                The coefficients `a_0, ..., a_{order - 1}`.

        Returns:
            series:
                The series of `ring`, with the precision of the order.
        """
        field = self.sage_field
        values = [field(int(item)) if self.characteristic else field(item) for item in np.ravel(coefficients)]
        return self.ring(values, prec=self.order)

    def get_coefficients_of(self, series: object) -> Array:
        """Return the coefficients of a series of the ring up to the order.

        The series can also be anything the ring converts.

        Args:
            series:
                A series, a polynomial in the indeterminate, or a number.

        Returns:
            coefficients:
                The coefficients `a_0, ..., a_{order - 1}`, as floats.
        """
        element = self.ring(series)
        values = element.padded_list(self.order)
        return np.asarray([float(int(item)) if self.characteristic else float(item) for item in values])


@dataclass(frozen=True)
class Quantity:
    """A value that holds a conserved quantity, such as money.

    It is written in `Annotated` beside the allowed values, such as `stock: Annotated[float, Quantity('money')] =
    100.0`. The total of a quantity changes only by its flows to and from the outside, so the conservation observer
    checks it at every frame, and a law other than a flow cannot change a value that holds it. It holds the money of a
    bank, the people of an epidemic, and the energy of a reserve.

    Read more in the user guide, under Elements.

    Args:
        name:
            The name of the quantity, such as `'money'`.

    See Also:
        Member: Marks a value that names a member of another group.
        ConservationObserver: Checks that the totals of quantities hold.

    Examples:
        >>> from skcomplex.types import Quantity
        >>> Quantity('money').name
        'money'
    """

    name: str

    def _check(self) -> None:
        """Raise an error for a name that is not a nonempty string.

        Raises:
            ValidationError:
                The name is not a nonempty string.
        """
        if not isinstance(self.name, str) or not self.name:
            error_msg = f"A quantity has a nonempty name, such as Quantity('energy'), but it is {self.name!r}."
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class Step:
    """A step of a run, a state at a time and the time to move it to.

    It holds the time `t`, the state `x`, and the constants `p` at the start of a step, and the time `until` a solver
    moves the state to, such as from 0 to 1. A solver reads it in `apply`. It carries a step of a population, a magnet,
    and a market alike.

    Read more in the user guide, under Solvers.

    Args:
        t:
            The current time.

        x:
            The current state vector.

        p:
            The constant vector.

        until:
            The time to advance to.

    See Also:
        BaseSolver: Moves the state of a step.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.types import Step
        >>> Step(0.0, np.ones(1), np.zeros(0), 1.0).until
        1.0
    """

    t: float
    x: Array
    p: Array
    until: float


@dataclass(frozen=True)
class StructureState:
    """A state of the structures kept outside the state vector at a frame.

    It holds the structures by the path of their element, such as the word of a rewriting system, and the reporters that
    measure them, such as its length. It keeps the words of a grammar, the shapes of a growing plant, and the strings of
    a language.

    Read more in the user guide, under Solvers.

    Args:
        structures:
            A mapping from element path to its structure, such as a word or a patch.

        reporters:
            A mapping from dotted reporter name, such as `<path>.length`, to its value.

    See Also:
        BaseSolver: Collects it after a step.

    Examples:
        >>> from skcomplex.types import StructureState
        >>> StructureState().structures
        {}
    """

    structures: Mapping[str, object] = field(default_factory=dict)
    reporters: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Subshift:
    """A subshift, the values of cells in which no forbidden pattern appears.

    The cells take the values `0` to `states - 1`, and a pattern is a tuple of values over the cells of a neighbourhood,
    such as `(1, 1)` for two live cells side by side. A configuration is allowed when no forbidden pattern appears at
    any site, and patterns that reach past the edge of a space are not checked. A run checks that every cell holds a
    value of `alphabet`, and `automaton` decides whether a whole configuration is allowed. It describes the golden mean
    shift of symbolic dynamics, hard core gases, and codes that forbid long runs of one symbol.

    Read more in the user guide, under Elements.

    Args:
        neighborhood:
            The neighbourhood of offsets on a lattice, or of elements on a group space, that patterns cover.

        forbidden:
            The forbidden patterns.

        states:
            The number of values of a cell, `0` to `states - 1`.

    See Also:
        Neighborhood: The offsets a pattern covers, of the kind `'lattice'`.

    Examples:
        >>> from skcomplex.types import Subshift
        >>> from skcomplex.components.spaces import Neighborhood
        >>> golden = Subshift(Neighborhood('lattice', {'offsets': ((0,), (1,))}), ((1, 1),))
        >>> golden.forbidden, golden.states
        (((1, 1),), 2)
    """

    neighborhood: object
    forbidden: Sequence[tuple[int, ...]]
    states: int = 2

    def _check(self) -> None:
        """Raise an error for forbidden patterns of different lengths or with bad values.

        A bad value lies outside the states.

        Raises:
            ValidationError:
                The forbidden patterns differ in length, or hold a value outside `0` to `states - 1`.
        """
        if len({len(pattern) for pattern in self.forbidden}) > 1:
            error_msg = (
                f'The forbidden patterns {self.forbidden!r} of Subshift differ in length. Give one length, the '
                'neighbours.'
            )
            raise ValidationError(error_msg)
        if any(not 0 <= value < self.states for pattern in self.forbidden for value in pattern):
            error_msg = (
                f'The forbidden patterns {self.forbidden!r} of Subshift hold values outside 0 to {self.states - 1}.'
            )
            raise ValidationError(error_msg)

    @property
    def alphabet(self) -> FiniteEnumeratedSet:
        """Sage set of the values of a cell."""
        return FiniteEnumeratedSet(list(range(self.states)))


@dataclass(frozen=True)
class Tensor:
    """A value that holds a square matrix of a symmetry, such as a stress.

    It is written in `Annotated` beside the allowed values, such as `Q: Annotated[object, Tensor('traceless')] = 0.0`.
    The value holds the independent entries of the matrix, row after row, such as `Q_xx` and `Q_xy` of a traceless
    matrix in two dimensions, and the matrix has one row per dimension of the space of the element. Laws read the value
    as a Sage matrix, so `system.get_value('crystal.Q').trace()` works, and a traceless matrix stays traceless. It holds
    the alignment of a liquid crystal, the stress of a gel, and the strain of a rock.

    Read more in the user guide, under Elements.

    Args:
        symmetry:
            `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`, which means symmetric and traceless.

    See Also:
        Period: Marks a value that wraps around, such as an angle.

    Examples:
        >>> from skcomplex.types import Tensor
        >>> Tensor('traceless').symmetry
        'traceless'
    """

    symmetry: str

    def _check(self) -> None:
        """Raise an error for an unknown symmetry.

        Raises:
            ValidationError:
                The symmetry is not one of the kinds of tensor.
        """
        if self.symmetry not in SymmetryKind:
            error_msg = (
                f"A tensor has one of the symmetries {', '.join(SymmetryKind)}, such as Tensor('traceless'), "
                f'but it is {self.symmetry!r}.'
            )
            raise ValidationError(error_msg)


def check_random_state(random_state: int | np.random.Generator | None) -> np.random.Generator:
    """Return the NumPy generator of a random state.

    A generator is returned as it is, so its draws go on where they stopped, a seed starts a new generator, so the
    same seed gives the same draws, and `None` starts one from fresh entropy. Every `random_state` of the library reads
    its value with it, the noise of a market, the infections of an epidemic, and the spins of a magnet alike, as
    `check_random_state` of scikit-learn does.

    Read more in the user guide, under Run experiments.

    Args:
        random_state:
            The seed, the generator, or `None` for fresh entropy.

    Returns:
        generator:
            The generator.

    Raises:
        ValidationError:
            The random state is neither a whole number, a generator, nor `None`.

    See Also:
        BaseSystem: Takes a random state for what it draws and for its runs.

    Examples:
        >>> from skcomplex.types import check_random_state
        >>> float(check_random_state(0).random()) == float(check_random_state(0).random())
        True
    """
    if isinstance(random_state, np.random.Generator):
        return random_state
    if random_state is None or (isinstance(random_state, numbers.Integral) and not isinstance(random_state, bool)):
        return np.random.default_rng(random_state)
    error_msg = (
        f'A random state is a seed, a NumPy generator, or None, such as random_state=0, but it is {random_state!r}.'
    )
    raise ValidationError(error_msg)
