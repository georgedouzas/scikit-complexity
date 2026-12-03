"""Define the swing of a pendulum.

It is the Euler-Lagrange equation of a bob on a rigid rod under gravity.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, cos, oo
from sage.sets.real_set import RealSet

from .....core.types import PerMember, Role
from ._lagrangian import LagrangianInteraction


class PendulumSwingInteraction(LagrangianInteraction):
    """Motion of a pendulum, the Euler-Lagrange equation of `L = m l² θ'² / 2 + m g l cos θ`.

    The equation is Newton's law `m l² θ'' = -m g l sin θ` for the angle `θ` of the target. The interaction holds the
    mass `m` of the bob and the length `l` of the rod of every pendulum, which the other forces on the pendulum read as
    `s.<label>.mass` and `s.<label>.length`, under the gravity `g`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the pendulum.

        mass:
            The mass of the bob of every pendulum, or one number for all.

        length:
            The length of the rod of every pendulum, or one number for all.

        g:
            The gravitational acceleration.

    Examples:
        >>> from skcomplex.systems.physics.common.mechanics import PendulumSwingInteraction
        >>> PendulumSwingInteraction('swing', target='bob', length=2.0).length
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mass: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
        length: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mass = mass
        self.length = length
        self.g = g

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the angle of the pendulum."""
        return [context.target.theta]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian `m l² θ'² / 2 + m g l cos θ` of the pendulum.

        Args:
            context:
                The namespace of the pendulum, the time `t`, and the parameters.

            positions:
                The symbol of the angle.

            velocities:
                The symbol of the angular velocity.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        mass, length = context.mass, context.length
        return mass * length**2 * velocities[0] ** 2 / 2 + mass * context.g * length * cos(positions[0])
