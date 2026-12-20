"""Stochastic process systems of sample-space reduction.

The module covers sample-space-reducing processes, their cascades, and fragmentation.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated, Protocol

from sage.all__sagemath_symbolics import NN

from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol


class BallView(AgentViewProtocol, Protocol):
    """View of a ball of a sample-space-reducing process, with its values as attributes."""

    level: float


class BallElement(Element):
    """Balls of a sample-space-reducing process, each at its state `level`.

    Args:
        label:
            The label of the balls.

        level:
            The initial state, one per ball or shared.

        n_members:
            The number of balls, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'level'})

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[object, NN] = 10.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.level = level


__all__: list[str] = [
    'BallElement',
    'BallView',
]
