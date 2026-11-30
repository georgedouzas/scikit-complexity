"""Define the reductions a law reads over members, neighbours, or hyperedges."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import dataclass

from sage.all__sagemath_symbolics import Expression

from ...types import AnyArray


@dataclass(frozen=True)
class _Reduction:
    """A reduction call found in an expression.

    It holds its kind, argument, condition, weights, and group.

    Args:
        call:
            The unevaluated call.

        kind:
            `'sum'`, `'mean'`, `'max'`, `'min'`, `'var'`, or `'count'`.

        argument:
            The expression of one reduced member, 1 for a count.

        condition:
            The condition that selects the members, or `None` for all members.

        weights:
            The constant weight matrix, the symbol of a shaped parameter, or `None`.

        over:
            A symbol of the group to reduce over, or `None` for the group the argument reads.

        function:
            The function of the array of member values of a reduction of the kind `'function'`, or `None`.
    """

    call: Expression
    kind: str
    argument: Expression
    condition: Expression | None
    weights: object
    over: Expression | None
    function: Callable[[AnyArray], object] | None = None


@dataclass(frozen=True)
class _NeighborReduction:
    """A reduction over neighbours found in an expression.

    It holds its kind, argument, weight, and neighbourhood.

    Args:
        call:
            The unevaluated call.

        kind:
            One of `'sum'`, `'mean'`, `'count'`, `'max'`, `'min'`, `'normalized-mean'`, `'argmax'`, and the components
            reductions `'component-label'`, `'component-size'`, `'component-largest'`, and `'component-giant'`.

        argument:
            The value of one neighbour.

        weight:
            The weight of one neighbour, or `None` for 1.

        over:
            The neighbourhood, or `None` for the neighbours of the space.
    """

    call: Expression
    kind: str
    argument: Expression
    weight: Expression | None
    over: object


@dataclass(frozen=True)
class _HyperedgeReduction:
    """A reduction over the hyperedges around every member.

    It holds its kind, argument, size, and the neighbourhood whose neighbours form the hyperedges.

    Args:
        call:
            The unevaluated call.

        kind:
            One of `'sum'`, `'mean'`, `'count'`, `'max'`, `'min'`, `'normalized-mean'`, and `'argmax'`.

        argument:
            The value of one hyperedge.

        weight:
            The weight of one hyperedge, or `None` for 1.

        size:
            The number of members of the hyperedges reduced over, or `None` for every size.

        over:
            The neighbourhood of a continuous space whose current neighbours form the hyperedges with every member, or
            `None` for the hyperedges of the network.
    """

    call: Expression
    kind: str
    argument: Expression
    weight: Expression | None
    size: int | None
    over: object = None
