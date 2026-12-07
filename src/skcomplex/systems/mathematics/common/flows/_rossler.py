"""Rössler flow `x' = -omega y - z`, `y' = omega x + a y`, `z' = b + z (x - c)`."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from .....core.components.interactions import Interaction
from .....core.components.laws import BaseLaw, RateLaw
from .....core.types import Role


class RosslerInteraction(Interaction):
    """The laws of the Rössler flow `x' = -omega y - z`, `y' = omega x + a y`, `z' = b + z (x - c)`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose coordinates `x`, `y`, and `z` the flow moves.

        omega:
            The natural frequency of the rotation in `x, y`.

        a:
            The feedback of the second coordinate on itself.

        b:
            The constant drive of the third coordinate.

        c:
            The threshold of the third coordinate's growth.

    Examples:
        >>> from skcomplex.systems.mathematics.common.flows import RosslerInteraction
        >>> RosslerInteraction('flow', target='rossler', c=4.0).c
        4.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'rossler',
        omega: float = 1.0,
        a: float = 0.2,
        b: float = 0.2,
        c: float = 5.7,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega
        self.a = a
        self.b = b
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three coordinates as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y, z = context.target.x, context.target.y, context.target.z
        self.laws_: list[BaseLaw] = [
            RateLaw(x, -context.omega * y - z),
            RateLaw(y, context.omega * x + context.a * y),
            RateLaw(z, context.b + z * (x - context.c)),
        ]
