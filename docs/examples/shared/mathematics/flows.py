"""Flows shared by the mathematics packages.

The module holds the Rössler flow.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Interaction
from skcomplex.types import Role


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
    """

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
        x, y, z = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=x, rate=-context.get_value('omega') * y - z),
            DynamicLaw(target=y, rate=context.get_value('omega') * x + context.get_value('a') * y),
            DynamicLaw(target=z, rate=context.get_value('b') + z * (x - context.get_value('c'))),
        ]


__all__: list[str] = [
    'RosslerInteraction',
]
