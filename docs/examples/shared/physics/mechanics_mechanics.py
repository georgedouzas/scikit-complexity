"""Uniform gravity, shared by the mechanics scripts of a falling ball and a projectile."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.types import Role

GRAVITY = 9.81


class UniformGravityInteraction(Interaction):
    """Uniform gravity, the constant acceleration `-g` of the height of a target.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the body.

        g:
            The gravitational acceleration.

        coordinate:
            The name of the height of the body, such as `'y'` in a plane or `'h'` above a floor.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, g: float = GRAVITY, coordinate: str = 'y') -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.coordinate = coordinate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the height of the body.

        Args:
            context:
                The namespace of the body, the time `t`, and the gravity.
        """
        super()._prepare(context)
        height = getattr(context.target, self.coordinate)
        self.laws_ = [DynamicLaw(target=height.diff(context.t, 2), rate=-context.g)]
