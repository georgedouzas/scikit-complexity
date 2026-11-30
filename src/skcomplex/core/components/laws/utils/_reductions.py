"""Define the reductions and reads across the members of a group."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import hashlib
import numbers
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import scipy.sparse
from sage.all__sagemath_symbolics import SR, Expression, arctan2, cos, sin, var, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.symbolic.function import SymbolicFunction

from ....enums import ComponentReductionKind, PathReductionKind
from ....errors import ValidationError
from ....types import AnyArray
from ...spaces import BaseNeighborhood, Neighborhood
from ...spaces._lattice import BOUNDARIES
from ._conditions import both
from ._draws import draws_in
from ._operators import _OperatorFunction

KINDS = {
    'sum': 'sum',
    'mean': 'mean',
    'max': 'max',
    'min': 'min',
    'var': 'var',
    'count': 'count',
    'logsumexp': 'logsumexp',
}
WEIGHTED_KINDS = ('sum', 'mean', 'circular-mean')
PUBLIC_KINDS = {record: kind for kind, record in KINDS.items()}
NEIGHBOR_REDUCTIONS = ('sum', 'mean', 'count', 'max', 'min', 'normalized-mean', 'argmax')
MIN_HYPEREDGE_SIZE = 2
MAX_NEIGHBOR_HYPEREDGE_SIZE = 5
WEIGHTS: dict[str, object] = {}
FUNCTIONS: dict[str, Callable[[AnyArray], object]] = {}
NEIGHBORHOODS: dict[str, object] = {}
NEIGHBOR = _OperatorFunction('neighbor', nargs=2)


class _ReductionFunction(_OperatorFunction):
    """Reduction of a kind over the members of a group, printed with its keywords."""

    @staticmethod
    def _is_placeholder(item: Expression, value: int) -> bool:
        """Check whether an operand is the number that stands for an absent operand.

        The absent operand is a condition, weights, a group, or a neighbourhood.
        """
        item = SR(item)
        return bool(item.is_numeric() and item == value)

    def _print_(
        self,
        argument: Expression,
        condition: Expression,
        weights: Expression,
        over: Expression,
    ) -> str:
        """Return a reduction call with its keywords.

        It leaves out the absent condition, weights, and group.
        """
        kind = NAMES[self.name()]
        if kind == 'function':
            parts = [str(argument), f'kind={getattr(FUNCTIONS[str(weights)], "__name__", "function")}']
        else:
            parts = [str(argument)] + ([] if kind == 'sum' else [f'kind={PUBLIC_KINDS[kind]!r}'])
        if not _ReductionFunction._is_placeholder(over, 0):
            parts.append(f'over={over}')
        if not _ReductionFunction._is_placeholder(condition, 1):
            parts.append(f'where={condition}')
        if kind != 'function' and not _ReductionFunction._is_placeholder(weights, 0):
            parts.append(f'weights={weights}')
        return f'reduction({", ".join(parts)})'


REDUCTIONS = {kind: _ReductionFunction(f'reduction_{kind}', nargs=4) for kind in (*KINDS.values(), 'function')}
NAMES = {function.name(): kind for kind, function in REDUCTIONS.items()}


class _NeighborsFunction(_OperatorFunction):
    """Reduction over the neighbourhood of every member, printed with its keywords."""

    def _print_(self, argument: Expression, weight: Expression, over: Expression, kind: Expression) -> str:
        """Return a neighbourhood reduction call with its keywords.

        It leaves out the own neighbourhood and unit weight.
        """
        parts = [str(argument)]
        if not _ReductionFunction._is_placeholder(over, 0):
            parts.append(f'neighborhood={NEIGHBORHOODS.get(str(over), over)!r}')
        parts.append(f'kind={NEIGHBOR_REDUCTIONS[int(SR(kind))]!r}')
        if not _ReductionFunction._is_placeholder(weight, 1):
            parts.append(f'weights={weight}')
        return f'neighbors({", ".join(parts)})'


NEIGHBORS = _NeighborsFunction('neighbors', nargs=4)


class _HyperedgesFunction(_OperatorFunction):
    """Reduction over the hyperedges of every member, printed with its keywords."""

    def _print_(self, *operands: Expression) -> str:
        """Return a hyperedge reduction call with its keywords.

        The operands are the argument, the weight, the size, the kind, and the neighbourhood. It leaves out every size,
        unit weight, and the hyperedges of the network.
        """
        argument, weight, size, kind, over = operands
        parts = [str(argument), f'kind={NEIGHBOR_REDUCTIONS[int(SR(kind))]!r}']
        if not _ReductionFunction._is_placeholder(size, 0):
            parts.append(f'size={int(SR(size))}')
        if not _ReductionFunction._is_placeholder(weight, 1):
            parts.append(f'weights={weight}')
        if not _ReductionFunction._is_placeholder(over, 0):
            parts.append(f'neighborhood={NEIGHBORHOODS.get(str(over), over)!r}')
        return f'hyperedges({", ".join(parts)})'


HYPEREDGES = _HyperedgesFunction('hyperedges', nargs=5)


class _ComponentsFunction(_OperatorFunction):
    """Reduction over the connected components of the active members.

    It prints with its keywords.
    """

    def _print_(self, active: Expression, over: Expression, kind: Expression) -> str:
        """Return a components reduction call with its keywords.

        It leaves out the own neighbourhood.
        """
        parts = [str(active)]
        if not _ReductionFunction._is_placeholder(over, 0):
            parts.append(f'neighborhood={NEIGHBORHOODS.get(str(over), over)!r}')
        parts.append(f'kind={tuple(ComponentReductionKind)[int(SR(kind))].value!r}')
        return f'components({", ".join(parts)})'


COMPONENTS = _ComponentsFunction('components', nargs=3)


class _ShortestPathsFunction(_OperatorFunction):
    """Reduction over the shortest paths between the active members.

    It prints with its keywords.
    """

    def _print_(self, active: Expression, over: Expression, kind: Expression) -> str:
        """Return a shortest paths reduction call with its keywords.

        It leaves out the own neighbourhood.
        """
        parts = [str(active)]
        if not _ReductionFunction._is_placeholder(over, 0):
            parts.append(f'neighborhood={NEIGHBORHOODS.get(str(over), over)!r}')
        parts.append(f'kind={tuple(PathReductionKind)[int(SR(kind))].value!r}')
        return f'shortest_paths({", ".join(parts)})'


SHORTEST_PATHS = _ShortestPathsFunction('shortest_paths', nargs=3)


class _ShiftMemberFunction(_OperatorFunction):
    """Value of an expression at the member a lattice offset away."""

    def _eval_(
        self,
        expression: Expression,
        offset: Expression,
        boundary: Expression,
        fill: Expression,
    ) -> Expression | None:
        """Return the expression itself for a trivial shift, or `None`.

        A shift is trivial for an offset of 0 or an expression without symbols or draws.
        """
        del boundary, fill
        if _ReductionFunction._is_placeholder(offset, 0) or not (SR(expression).variables() or draws_in(expression)):
            return expression
        return None


SHIFT_MEMBER = _ShiftMemberFunction('shift_member', nargs=4)


def _over_symbol(over: object) -> Expression:
    """Return a symbol that names the group of a reduction, or 0 for none.

    It comes from a namespace or a symbol. An interaction reads every state as a function of the time, such as `x(t)`,
    which names the group like the symbol `x`.
    """
    if over is None:
        return SR(0)
    if isinstance(over, SimpleNamespace):
        for name, value in vars(over).items():
            if name == 't':
                continue
            if isinstance(value, FreeModuleElement):
                return SR(next(iter(value)))
            if _is_named(value):
                return value
    if _is_named(over):
        return SR(over)
    error_msg = (
        'A reduction takes the group to reduce over as a namespace such as `namespace.members`, or as one of its '
        f'symbols, not {over!r}.'
    )
    raise ValidationError(error_msg)


def _is_named(value: object) -> bool:
    """Return whether a value is a symbol, or a function of a symbol, such as `x(t)`."""
    if not isinstance(value, Expression):
        return False
    operands = value.operands()
    function = isinstance(value.operator(), SymbolicFunction) and len(operands) == 1 and operands[0].is_symbol()
    return value.is_symbol() or function


def _weights_symbol(weights: object) -> Expression:
    """Return the symbol that stands for a constant weight matrix, or 0 for none.

    It is the symbol of an array parameter for one.
    """
    if weights is None:
        return SR(0)
    if isinstance(weights, Expression) and weights.is_symbol():
        return weights
    if scipy.sparse.issparse(weights):
        matrix = scipy.sparse.csr_array(weights, dtype=float)
        parts = [np.asarray(matrix.shape), matrix.indptr, matrix.indices, matrix.data]
    else:
        matrix = np.asarray(weights, dtype=float)
        parts = [np.asarray(matrix.shape), np.ascontiguousarray(matrix)]
    if matrix.ndim not in {1, 2}:
        error_msg = (
            'The weights of a reduction must be a matrix with one row per member that reads it, or one row they all '
            f'share, but they have the shape {matrix.shape}.'
        )
        raise ValidationError(error_msg)
    name = f'_weights_{hashlib.sha256(b"".join(np.asarray(part).tobytes() for part in parts)).hexdigest()[:16]}'
    WEIGHTS[name] = matrix
    return var(name)


def _keyed(over: object, where: object, by: str | None) -> object:
    """Return the condition of a reduction with the members sharing a state value.

    They share the reading member's value of the state.
    """
    if by is None:
        return where
    reduced = getattr(getattr(over, 'other', None), by, None) if isinstance(over, SimpleNamespace) else None
    if not isinstance(by, str) or reduced is None:
        error_msg = (
            'A reduction keyed by a state takes the name of a state of its group as `by` and the namespace of the '
            f'group as `over`, such as `over=namespace.members, by=\'cell\'`, not by={by!r} over={over!r}.'
        )
        raise ValidationError(error_msg)
    shared = SR(reduced) == SR(getattr(over, by))
    return shared if where is None else both(where, shared)


def _reduce(
    kind: str,
    expression: object,
    over: object,
    where: object,
    weights: object,
    *,
    by: str | None = None,
) -> Expression:
    """Return the unevaluated call of a reduction of a kind of the records.

    It has placeholders for the absent condition, weights, and group.
    """
    where = _keyed(over, where, by)
    condition = SR(1) if where is None else SR(where)
    return REDUCTIONS[kind](SR(expression), condition, _weights_symbol(weights), _over_symbol(over))


def _counted(expression: object, where: object) -> object:
    """Return the condition of a count, the members whose expression is not 0.

    They are counted among those that `where` selects.

    A condition given as the expression selects the members that meet it, and the number 1 selects every member.
    """
    value = SR(expression)
    if value.is_numeric() and value == 1:
        return where
    selected = value if value.is_relational() else value != 0
    return selected if where is None else both(where, selected)


def reduction(
    expression: object,
    kind: str | Callable[[AnyArray], object] = 'sum',
    *,
    over: object = None,
    where: object = None,
    weights: object = None,
    by: str | None = None,
) -> Expression:
    """Return a summary of an expression over the members of a group.

    The kind names the summary, such as `reduction(x)` for `Σ_j x_j` over the group, `reduction(cos(theta),
    kind='mean')` for how well the phases of a group line up, or `reduction(x > 0.5, kind='count')` for the number of
    members above a threshold. Inside the call the values are those of the member being reduced, and outside it those
    of the member that reads the summary, and `where` keeps only the members that meet a condition. A function of the
    array of the values gives any other summary, such as `reduction(x, kind=np.median)`, and runs in Python, so a law
    that reads it runs in Python on the Numba backend too. It gives the total input to a neuron, the mean opinion of
    voters, the highest bid of an auction, the heading of a flock, and the number of infected people a person meets.

    Read more in the user guide, under Laws.

    Args:
        expression:
            The expression of one member, such as `namespace.x` or `cos(namespace.members.theta)`, or with
            `kind='count'` a condition, a value counted where it is not 0, or 1 for every member.

        kind:
            The summary. `'sum'` gives `Σ_j a_j`, or `Σ_j W_ij a_j` with weights, `'mean'` that sum over the number of
            selected members, `'max'` and `'min'` the largest and smallest value, `'var'` the variance, `'count'` the
            number of members, `'logsumexp'` gives `log Σ_j exp a_j`, and `'circular-mean'` gives
            `arctan2(Σ_j sin a_j, Σ_j cos a_j)`, the mean direction of an angle in radians, so 350 and 10 degrees
            average to 0. A function of the one-dimensional array of the selected values gives its own summary. A
            group with no selected member gives 0.

        over:
            The namespace of the group to reduce over, such as `namespace.members`, or `None` for the group the
            expression reads.

        where:
            A condition on the reduced member that selects the members, or `None` for all members.

        weights:
            The weights of the reduced members for `'sum'`, `'mean'`, and `'circular-mean'`, a constant matrix, a
            NumPy array or a SciPy sparse matrix, with one row per reading member and one column per reduced member, a
            vector with one weight per reduced member that every reading member shares, or `None`.

        by:
            The name of a state of the group, so every member reduces over the members that share its value of the
            state, or `None` for all members. It needs the namespace of the group as `over`.

    Returns:
        reduction:
            The unevaluated reduction, which every backend lowers.

    Raises:
        ValidationError:
            The kind is unknown, the group is not a namespace or a symbol, the weights are not a matrix or are given to
            a kind that takes none, or `by` comes without the namespace of the group.

    See Also:
        neighbors: Reduces over the neighbours of every member.
        hyperedges: Reduces over the hyperedges around every member.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import reduction
        >>> x = var('x')
        >>> reduction(x, kind='mean', where=x > 0.5)
        reduction(x, kind='mean', where=x > 0.5)
    """
    if weights is not None and (callable(kind) or kind not in WEIGHTED_KINDS):
        error_msg = (
            f'A reduction of the kind {kind!r} takes no weights. Only the kinds {", ".join(WEIGHTED_KINDS)} take them.'
        )
        raise ValidationError(error_msg)
    if callable(kind):
        name = f'_reduction_{id(kind)}'
        FUNCTIONS[name] = kind
        where = _keyed(over, where, by)
        condition = SR(1) if where is None else SR(where)
        return REDUCTIONS['function'](SR(expression), condition, var(name), _over_symbol(over))
    if kind == 'circular-mean':
        sines = reduction(sin(SR(expression)), over=over, where=where, weights=weights, by=by)
        return arctan2(sines, reduction(cos(SR(expression)), over=over, where=where, weights=weights, by=by))
    if kind not in KINDS:
        error_msg = (
            f'Unknown reduction {kind!r}. Use one of {", ".join((*KINDS, "circular-mean"))}, or a function of the '
            'array of the values of the members.'
        )
        raise ValidationError(error_msg)
    if kind == 'count':
        return _reduce('count', 1, over, _counted(expression, where), None, by=by)
    return _reduce(KINDS[kind], expression, over, where, weights, by=by)


def _neighborhood_symbol(neighborhood: object) -> Expression:
    """Return the symbol that stands for a neighbourhood, or 0 for the space's own.

    It is registered by its value.
    """
    if neighborhood is None:
        return SR(0)
    if not isinstance(neighborhood, BaseNeighborhood):
        error_msg = (
            f'A reduction over neighbours takes None or a neighbourhood as `neighborhood`, not {neighborhood!r}.'
        )
        raise ValidationError(error_msg)
    name = f'_over_{hashlib.sha256(repr(neighborhood).encode()).hexdigest()[:16]}'
    NEIGHBORHOODS[name] = neighborhood
    return var(name)


def neighbors(
    expression: object,
    kind: str = 'sum',
    neighborhood: BaseNeighborhood | None = None,
    weights: object = None,
) -> Expression | FreeModuleElement:
    """Return a summary of an expression over the neighbours of every member.

    The expression is written for one neighbour, with `namespace.other` holding the values of the neighbour and
    `namespace` those of the member that reads the result, such as `neighbors(sin(s.other.theta - s.theta))` for the
    pull of every neighbour on the phase of an oscillator. The neighbours are those of the network by default, of a
    layer with `Neighborhood('adjacency', {'layer': label})`, of a lattice neighbourhood, or in a continuous space those
    within a distance, `Neighborhood('radius', {'radius': r})`, inside a cone,
    `Neighborhood('radius', {'radius': r, 'angle': angle})`, or the nearest, `Neighborhood('nearest', {'k': k})`. A
    member without neighbours gets 0. It couples oscillators on a network, aligns the headings of birds in a flock, and
    lets players copy their most successful neighbour.

    Read more in the user guide, under Laws.

    Args:
        expression:
            The value of one neighbour, an expression of the values of `namespace.other` and `namespace`, or a vector of
            them.

        kind:
            How to combine the values `f_j` of the neighbours with their weights `w_j`. `'sum'` gives `Σ_j w_j f_j`,
            `'mean'` that sum over the number of neighbours, `'count'` gives `Σ_j w_j [f_j != 0]`, `'max'` and `'min'`
            the largest and smallest `w_j f_j`, `'normalized-mean'` gives `Σ_j w_j f_j / Σ_j w_j`, `'argmax'` the value
            of the neighbour of largest weight, the first in neighbour order, and `'circular-mean'` gives
            `arctan2(Σ_j w_j sin f_j, Σ_j w_j cos f_j)`. `'each'` gives the values at every offset of a lattice
            neighbourhood or a memory, in order, without combining them.

        neighborhood:
            The neighbourhood, or `None` for the neighbours of the network or lattice the group lives on.

        weights:
            The weight of one neighbour, an expression of the same symbols, or `None` for 1. The `'argmax'` reduction
            picks the neighbour whose weight is largest.

    Returns:
        reduction:
            The unevaluated reduction, one per entry of a vector expression, or with `kind='each'` the values of a
            lattice state at the offsets of a lattice neighbourhood.

    Raises:
        ValidationError:
            The reduction or the neighbourhood is unknown.

    See Also:
        hyperedges: Reduces over the hyperedges around every member.
        total: Sums an expression over all the members of a group.

    Examples:
        >>> from sage.all__sagemath_symbolics import sin, var
        >>> from skcomplex.core.components.laws.utils import neighbors
        >>> from skcomplex.core.components.spaces import Neighborhood
        >>> neighbors(sin(var('theta_other')), neighborhood=Neighborhood('radius', {'radius': 1.0}), kind='mean')
        neighbors(sin(theta_other), neighborhood=Neighborhood(kind='radius', kind_params={'radius': 1.0}), kind='mean')
    """
    if kind == 'each':
        items = neighborhood._get_slots() if isinstance(neighborhood, BaseNeighborhood) else None
        if items is None:
            error_msg = (
                f"The reduction 'each' reads a neighbourhood whose offsets are known before its lattice, such as a "
                f'lattice Neighborhood, or a memory neighbourhood, not {neighborhood!r}.'
            )
            raise ValidationError(error_msg)
        return vector(SR, [NEIGHBOR(expression, index) for index in range(len(items))])
    if kind == 'circular-mean':
        sines = neighbors(sin(SR(expression)), 'sum', neighborhood, weights)
        return arctan2(sines, neighbors(cos(SR(expression)), 'sum', neighborhood, weights))
    if kind not in NEIGHBOR_REDUCTIONS:
        error_msg = (
            'Unknown neighbourhood reduction '
            f'{kind!r}. Use one of {", ".join((*NEIGHBOR_REDUCTIONS, "circular-mean", "each"))}.'
        )
        raise ValidationError(error_msg)
    over_symbol = _neighborhood_symbol(neighborhood)
    code = SR(NEIGHBOR_REDUCTIONS.index(kind))
    weighted = SR(1) if weights is None else SR(weights)
    if isinstance(expression, FreeModuleElement):
        return vector(SR, [NEIGHBORS(SR(item), weighted, over_symbol, code) for item in expression])
    return NEIGHBORS(SR(expression), weighted, over_symbol, code)


def hyperedges(
    expression: object,
    kind: str = 'sum',
    size: int | None = None,
    weights: object = None,
    neighborhood: BaseNeighborhood | None = None,
) -> Expression | FreeModuleElement:
    """Return a summary of an expression over the hyperedges around every member.

    A hyperedge joins several members at once, and the expression is written for one hyperedge around the member that
    reads the result. `namespace.others` holds the values of the other members in order, `namespace.members` those of
    all its members, which `reduction` sums with `over=namespace.members`, and `namespace` those of the reading member,
    such as `hyperedges(sin(s.others[0].theta + s.others[1].theta - 2 * s.theta), size=3)` for a coupling of oscillators
    in triangles. The hyperedges are those of the network by default, and in a continuous space with
    `neighborhood=Neighborhood('radius', {'radius': r})` or `Neighborhood('nearest', {'k': k})` they are the member with
    every set of `size - 1` of its current neighbours, for a size of at most 5. A member without hyperedges gets 0. It
    couples oscillators in groups, spreads a rumour that needs two sources, and models a group of three animals that
    forage together.

    Read more in the user guide, under Laws.

    Args:
        expression:
            The value of one hyperedge, an expression of the values of `namespace.others`, `namespace.members`, and
            `namespace`, or a vector of them.

        kind:
            How to combine the values of the hyperedges, as in `neighbors`, `'sum'`, `'mean'`, `'count'`, `'max'`,
            `'min'`, `'normalized-mean'`, `'argmax'`, or `'circular-mean'`.

        size:
            The number of members of the hyperedges, or `None` for every size of the network, where the expression reads
            `namespace.members` rather than `namespace.others` and only the sum, the mean, and the count apply.

        weights:
            The weight of one hyperedge, an expression of the same symbols, or `None` for 1.

        neighborhood:
            The neighbourhood whose current neighbours form the hyperedges, found again at every step, or `None` for the
            hyperedges of the network.

    Returns:
        reduction:
            The unevaluated reduction, one per entry of a vector expression.

    Raises:
        ValidationError:
            The reduction or the neighbourhood is unknown, or the size is not a whole number of at least two, or with a
            neighbourhood is missing or above 5.

    See Also:
        neighbors: Reduces over the neighbours of every member.

    Examples:
        >>> from sage.all__sagemath_symbolics import sin, var
        >>> from skcomplex.core.components.laws.utils import hyperedges
        >>> theta, first, second = var('theta first second')
        >>> hyperedges(sin(first + second - 2 * theta), size=3)
        hyperedges(sin(first + second - 2*theta), kind='sum', size=3)
    """
    if size is not None and (
        isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < MIN_HYPEREDGE_SIZE
    ):
        error_msg = f'A hyperedge reduction takes a size of 2 or more, or None for every size, not {size!r}.'
        raise ValidationError(error_msg)
    metric = isinstance(neighborhood, Neighborhood) and neighborhood.kind in ('radius', 'nearest')
    if neighborhood is not None and not metric:
        error_msg = (
            f'A hyperedge reduction runs over the neighbours of a continuous space, not {neighborhood!r}. Give a '
            "Neighborhood of the kind 'radius' or 'nearest'."
        )
        raise ValidationError(error_msg)
    if neighborhood is not None and size is None:
        error_msg = (
            f'A hyperedge reduction over {neighborhood!r} forms hyperedges of one size. Give it a size of 2 or more.'
        )
        raise ValidationError(error_msg)
    if kind == 'circular-mean':
        sines = hyperedges(sin(SR(expression)), 'sum', size, weights, neighborhood)
        return arctan2(sines, hyperedges(cos(SR(expression)), 'sum', size, weights, neighborhood))
    if kind not in NEIGHBOR_REDUCTIONS:
        error_msg = (
            f'Unknown hyperedge reduction {kind!r}. Use one of {", ".join((*NEIGHBOR_REDUCTIONS, "circular-mean"))}.'
        )
        raise ValidationError(error_msg)
    code = SR(NEIGHBOR_REDUCTIONS.index(kind))
    weighted = SR(1) if weights is None else SR(weights)
    sized = SR(0 if size is None else int(size))
    over_symbol = _neighborhood_symbol(neighborhood)
    if isinstance(expression, FreeModuleElement):
        return vector(SR, [HYPEREDGES(SR(item), weighted, sized, code, over_symbol) for item in expression])
    return HYPEREDGES(SR(expression), weighted, sized, code, over_symbol)


def shift_member(expression: Expression, offset: int, *, boundary: str = 'periodic', fill: float = 0.0) -> Expression:
    """Return an expression read at the member some places further along a group.

    Member `i` reads the expression at member `i + offset`, such as `shift_member(x, 1) - x` for the difference to the
    next member. Past the ends, `'periodic'` wraps around to close a ring, `'reflecting'` mirrors the order so the last
    member reads itself for an offset of 1, and `'fixed'` reads `fill`. An offset of 0 gives the expression itself. It
    links the masses of a chain of springs, the cars of a queue on a road, and the stages of a pipeline.

    Read more in the user guide, under Laws.

    Args:
        expression:
            An expression of the member symbols of one group.

        offset:
            The number of members along the group order, negative to read members behind.

        boundary:
            `'periodic'`, `'reflecting'`, or `'fixed'`.

        fill:
            The value read past the ends of a fixed boundary.

    Returns:
        shifted:
            The symbolic read at the offset member.

    Raises:
        ValidationError:
            The offset is not a whole number or the boundary is unknown.

    See Also:
        neighbors: Reduces over the neighbours of every member.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import shift_member
        >>> x = var('x')
        >>> shift_member(x, 1) - x
        -x + shift_member(x, 1, 0, 0.0)
    """
    if boundary not in BOUNDARIES or isinstance(offset, bool) or not isinstance(offset, numbers.Integral):
        error_msg = (
            f'shift_member takes a whole number of members and a boundary among {", ".join(BOUNDARIES)}, but '
            f'got the offset {offset!r} and the boundary {boundary!r}.'
        )
        raise ValidationError(error_msg)
    return SHIFT_MEMBER(expression, int(offset), BOUNDARIES.index(boundary), float(fill))


def _calls_in(expression: object, names: set[str]) -> list[Expression]:
    """Return the outermost calls of the named functions in an expression or a vector.

    Each is listed once.
    """
    if not isinstance(expression, Expression | FreeModuleElement | int | float):
        return []
    found: dict[str, Expression] = {}
    stack = [SR(item) for item in (list(expression) if isinstance(expression, FreeModuleElement) else [expression])]
    while stack:
        item = stack.pop()
        operator = item.operator()
        if operator is None:
            continue
        if getattr(operator, 'name', lambda: '')() in names:
            found.setdefault(str(item), item)
            continue
        stack.extend(item.operands())
    return list(found.values())


def reductions_in(expression: object) -> list[SimpleNamespace]:
    """Return the reductions over groups in an expression, outermost first.

    The compiler reads them to compute every sum, mean, or other summary over a group, each listed once with its kind,
    condition, weights, and group, such as the one sum in `reduction(x * reduction(x, kind='mean'))`. A reduction inside
    the argument of another is left for the outer one. It finds the inputs of neurons, the demand of markets, and the
    order of oscillators.

    Read more in the user guide, under Extend the library.

    Args:
        expression:
            A symbolic expression, a number, or a vector of expressions.

    Returns:
        reductions:
            The reductions as plain records, with their call, kind, argument, condition, weights, group, and function,
            each listed once.

    See Also:
        reduction: Builds one of the reductions it finds.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import reduction
        >>> from skcomplex.core.components.laws.utils._reductions import reductions_in
        >>> x = var('x')
        >>> [item.kind for item in reductions_in(reduction(x * reduction(x, kind='mean')))]
        ['sum']
    """
    reductions = []
    for call in _calls_in(expression, set(NAMES)):
        argument, condition, weights, over = call.operands()
        reductions.append(
            SimpleNamespace(
                call=call,
                kind=NAMES[call.operator().name()],
                argument=argument,
                condition=None if _ReductionFunction._is_placeholder(condition, 1) else condition,
                weights=(
                    None
                    if _ReductionFunction._is_placeholder(weights, 0) or str(weights) in FUNCTIONS
                    else WEIGHTS.get(str(weights), weights)
                ),
                over=None if _ReductionFunction._is_placeholder(over, 0) else over,
                function=FUNCTIONS.get(str(weights)),
            ),
        )
    return reductions


def _component_reduction(call: Expression) -> SimpleNamespace:
    """Return the neighbourhood reduction of the links of a components call.

    It is of the kind `'component-'` and its name.
    """
    active, over, kind = call.operands()
    return SimpleNamespace(
        call=call,
        kind=f'component-{tuple(ComponentReductionKind)[int(SR(kind))]}',
        argument=active,
        weight=None,
        over=None if _ReductionFunction._is_placeholder(over, 0) else NEIGHBORHOODS[str(over)],
    )


def _path_reduction(call: Expression) -> SimpleNamespace:
    """Return the neighbourhood reduction of the links of a shortest paths call.

    It is of the kind `'path-'` and its name.
    """
    active, over, kind = call.operands()
    return SimpleNamespace(
        call=call,
        kind=f'path-{tuple(PathReductionKind)[int(SR(kind))]}',
        argument=active,
        weight=None,
        over=None if _ReductionFunction._is_placeholder(over, 0) else NEIGHBORHOODS[str(over)],
    )


def neighborhoods_in(expression: object) -> list[SimpleNamespace]:
    """Return the reductions over neighbours in an expression, outermost first.

    The compiler reads them to compute every reduction of `neighbors`, `components`, and `shortest_paths`, each listed
    once with its kind, such as `'mean'`, `'component-size'` for `components(..., kind='size')`, or
    `'path-closeness'`, and with the value of one link as the argument of the last two. It finds the couplings of
    oscillators, the clusters of a network, and the load of a power grid.

    Read more in the user guide, under Extend the library.

    Args:
        expression:
            A symbolic expression, a number, or a vector of expressions.

    Returns:
        reductions:
            The neighbourhood reductions as plain records, with their call, kind, argument, weight, and neighbourhood,
            each listed once.

    See Also:
        neighbors: Builds one of the reductions it finds.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import neighbors
        >>> from skcomplex.core.components.laws.utils._reductions import neighborhoods_in
        >>> [item.kind for item in neighborhoods_in(neighbors(var('x'), kind='mean'))]
        ['mean']
    """
    reductions = []
    for call in _calls_in(expression, {'neighbors', 'components', 'shortest_paths'}):
        if call.operator().name() == 'components':
            reductions.append(_component_reduction(call))
            continue
        if call.operator().name() == 'shortest_paths':
            reductions.append(_path_reduction(call))
            continue
        argument, weight, over, kind = call.operands()
        reductions.append(
            SimpleNamespace(
                call=call,
                kind=NEIGHBOR_REDUCTIONS[int(SR(kind))],
                argument=argument,
                weight=None if _ReductionFunction._is_placeholder(weight, 1) else weight,
                over=None if _ReductionFunction._is_placeholder(over, 0) else NEIGHBORHOODS[str(over)],
            ),
        )
    return reductions


def hyperedges_in(expression: object) -> list[SimpleNamespace]:
    """Return the reductions over hyperedges in an expression, outermost first.

    The compiler reads them to compute every call of `hyperedges`, each listed once with its kind, size, weight, and
    neighbourhood, such as `('mean', 3)` for a mean over triangles. A reduction inside another is left for the outer
    one. It finds the group couplings of oscillators, of rumours, and of foraging animals.

    Read more in the user guide, under Extend the library.

    Args:
        expression:
            A symbolic expression, a number, or a vector of expressions.

    Returns:
        reductions:
            The hyperedge reductions as plain records, with their call, kind, argument, weight, size, and
            neighbourhood, each listed once.

    See Also:
        hyperedges: Builds the reductions it finds.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import hyperedges
        >>> from skcomplex.core.components.laws.utils._reductions import hyperedges_in
        >>> [(item.kind, item.size) for item in hyperedges_in(hyperedges(var('x'), kind='mean', size=3))]
        [('mean', 3)]
    """
    reductions = []
    for call in _calls_in(expression, {'hyperedges'}):
        argument, weight, size, kind, over = call.operands()
        reductions.append(
            SimpleNamespace(
                call=call,
                kind=NEIGHBOR_REDUCTIONS[int(SR(kind))],
                argument=argument,
                weight=None if _ReductionFunction._is_placeholder(weight, 1) else weight,
                size=None if _ReductionFunction._is_placeholder(size, 0) else int(SR(size)),
                over=None if _ReductionFunction._is_placeholder(over, 0) else NEIGHBORHOODS[str(over)],
            ),
        )
    return reductions
