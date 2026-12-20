"""Define the cell of an automaton over the product of two cyclic groups."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated

from sage.all__sagemath_symbolics import ZZ

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.types import Array


class PairCellElement(Element):
    """Cell of an automaton over the product `H x H` of the integers modulo `n`.

    For a prime `n` the product is `K^2`. With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        first:
            The initial first coordinate, an integer from 0 to `n - 1`, or one per cell.

        second:
            The initial second coordinate, an integer from 0 to `n - 1`, or one per cell.

        space:
            The space with one cell on every site, such as a group, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Annotated[float | Array, ZZ] = 0,
        second: Annotated[float | Array, ZZ] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.first = first
        self.second = second
