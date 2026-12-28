"""Define linear drag.

It slows a moving mass in proportion to its velocity.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Interaction
from skcomplex.types import Role


class LinearDragInteraction(Interaction):
    """Linear drag, a force `-gamma v` against the velocity `v` of a mass `m`.

    Every coordinate `x` of the target follows `x'' = -gamma x' / m`. It is air resistance on a slow ball, the
    friction of a pendulum bob, or the dashpot of a car suspension.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the mass.

        gamma:
            The drag coefficient.

        coordinates:
            The names of the coordinates of the target that the drag slows, such as `('x', 'y')` in a plane.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        coordinates: Sequence[str] = ('x',),
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.coordinates = coordinates
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of every coordinate of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        t, target, mass = (
            context.get_value('time'),
            context.get_value(self.target),
            context.get_value(f'{self.inertia}.mass'),
        )
        positions = [getattr(target, name) for name in self.coordinates]
        self.laws_ = [
            DynamicLaw(target=x.diff(t, 2), rate=-context.get_value('gamma') * x.diff(t) / mass) for x in positions
        ]
