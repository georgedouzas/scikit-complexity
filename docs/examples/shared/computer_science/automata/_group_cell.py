"""Define the cell of an automaton whose alphabet is a group."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated

from sage.all__sagemath_symbolics import ZZ

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.types import Array


class GroupCellElement(Element):
    """Cell of an automaton whose alphabet is a group.

    It holds a group element by its number. The number is the site of the element in a group space, or its position in
    the list of a finite group, and a negative number names no element, the fill value read outside a ball. With
    `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        value:
            The number of the initial group element, 0 for the identity, or one number per cell.

        space:
            The space with one cell on every site, such as a lattice or a group, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        value: Annotated[float | Array, ZZ] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.value = value
