"""Define an element of a compiled problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from sage.all__sagemath_symbolics import RR

from ...components.elements import Element
from ...enums import VariableKind
from ...types import MatrixGroup, Visual
from ._group_element import GroupElement


@dataclass(frozen=True)
class _Variable:
    """A state, parameter, or role of a component, as the compiler reads it.

    It is the declaration as the compiler reads it. A state of order `k` adds the companion states `<name>_d1` to
    `<name>_d<k-1>` that hold its derivatives, and a state with `m` lags adds `<name>_lag1` to `<name>_lag<m>` that hold
    its past values.

    Args:
        kind:
            Whether the argument is a state, a parameter, or a role.

        domain:
            The Sage set of the values, or `None` for a structure rewritten as a whole.

        vector:
            Whether the variable has one component per dimension of the enclosing space.

        order:
            The order of the highest time derivative that laws give for a state.

        lags:
            The number of past values a state keeps.

        initial:
            The initial values of the derivatives of orders 1 to `order - 1`, or of the lags 1 to `lags`.

        period:
            The period that values of the state wrap around, or `None`.

        derivative_of:
            The state whose derivative a companion state holds, or `None`.

        lag_of:
            The state whose past value a companion state holds, or `None`.

        index:
            The order of the derivative or the lag that a companion state holds.

        variadic:
            Whether a role binds a sequence of entries instead of one path.

        noise:
            Whether a role binds a set of Wiener processes.

        optional:
            Whether a role may be bound to `None`, so it binds nothing.

        per:
            The variadic role whose entries a parameter holds one value for, or `None`.

        quantity:
            The conserved quantity a state holds, or `None`.

        history:
            The values of a state before the start, or `None`.

        adaptive:
            Whether a parameter is adaptive, which laws may change.

        bounds:
            The lower and upper bound of an adaptive parameter, or `None`.

        reference:
            The path of the agent group a member of which a state names by its id, or `None`.

        shape:
            The names of the roles whose group sizes give the shape of a parameter, or `None`.

        tensor:
            The symmetry of a rank-2 tensor state, or `None`.

        algebraic:
            Whether the equations of the system determine the state, which no law integrates.

        group:
            The matrix group whose elements a state takes, or `None`.

        n_dim:
            The number of components of a vector, or of rows of a tensor, or `None` for the dimension of the space.
    """

    kind: VariableKind
    domain: object = RR
    vector: bool = False
    order: float = 1
    lags: int = 0
    initial: tuple[object, ...] = ()
    period: float | None = None
    derivative_of: str | None = None
    lag_of: str | None = None
    index: int = 0
    variadic: bool = False
    noise: bool = False
    optional: bool = False
    per: str | None = None
    quantity: str | None = None
    history: object = None
    adaptive: bool = False
    bounds: tuple[float, float] | None = None
    reference: str | None = None
    role: str | None = None
    shape: tuple[str, ...] | None = None
    tensor: str | None = None
    algebraic: bool = False
    group: MatrixGroup | None = None
    n_dim: int | None = None

    @property
    def is_place(self) -> bool:
        """Whether a vector state is the place of its element in a continuous space.

        It is decided by its role.
        """
        return self.vector and self.role in {'position', 'site'}

    @property
    def is_fractional(self) -> bool:
        """Whether the order of the state is not an integer.

        The rate laws of such a state give a Caputo derivative.
        """
        return not float(self.order).is_integer()

    @property
    def derivatives(self) -> int:
        """Number of companion states that hold the derivatives of orders 1 to `order - 1`."""
        return 0 if self.is_fractional else int(self.order) - 1


@dataclass(frozen=True)
class CompiledElement:
    """An element of a compiled problem, with the names of its values.

    It holds the path of the element, the element, and the names its states and parameters take in the flat vectors,
    such as `{'x': 'population.x'}`, with its members, adaptive values, lattice shape, and roles. Observers and visuals
    read it to find the values of an element, for a population, a magnet, and a flock.

    Read more in the user guide, under Extend the library.

    Args:
        path:
            The slash-separated path of the element or group in the system tree.

        element:
            The element or group.

        states:
            A mapping from state name to dotted name.

        parameters:
            A mapping from parameter name to dotted name.

        members:
            The size of a group, or `None` for a single element.

        adaptive:
            The declarations of the adaptive parameters, states that a schedule may set, by state name.

        lattice_shape:
            The number of sites along every dimension of the lattice the element or group lives on, or `None` off a
            lattice.

        roles:
            The roles of the states that declare one, by state name.

    See Also:
        Problem: Holds one per element.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> element = system.prepare().simulate(horizon=0).problem.elements[0]
        >>> element.path, element.states
        ('population', {'x': 'population.x'})
    """

    path: str
    element: Element | GroupElement
    states: Mapping[str, str]
    parameters: Mapping[str, str]
    visual: Visual
    members: int | None = None
    adaptive: Mapping[str, _Variable] = field(default_factory=dict)
    lattice_shape: tuple[int, ...] | None = None
    roles: Mapping[str, str] = field(default_factory=dict)
