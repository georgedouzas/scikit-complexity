"""Components that several organization scripts of the social field share.

They hold the individuals of the mobility systems, which explore and return, or move between nested containers.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated, Protocol

from sage.all__sagemath_symbolics import NN

from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol


class ExplorerView(AgentViewProtocol, Protocol):
    """View of an individual of the mobility systems, with its states as attributes."""

    x: float
    y: float
    distinct: float
    level: float


class ExplorerElement(Element):
    """Individual of the mobility systems.

    It holds its position, its number of distinct locations, and its last level.

    Args:
        label:
            The label of the individual or the group.

        x:
            The first coordinate of the current location.

        y:
            The second coordinate of the current location.

        distinct:
            The number of distinct locations visited.

        level:
            The level-distance of the last displacement in a hierarchy of containers, 0 without one.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        y: object = 0.0,
        distinct: Annotated[object, NN] = 1.0,
        level: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.y = y
        self.distinct = distinct
        self.level = level
