"""Define the free flight of a particle in the plane.

The particle moves along straight lines between the events that change its velocity.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.types import Role


class FreeFlightInteraction(Interaction):
    """Free flight of a particle in the plane, `x' = vx` and `y' = vy`.

    The velocity `(vx, vy)` changes only at the walls, so the particle moves along straight lines between them.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the position of the particle.

        Args:
            context:
                The namespace of the particle and the time `t`.
        """
        super()._prepare(context)
        p, t = context.target, context.t
        self.laws_ = [DynamicLaw(target=p.x.diff(t), rate=p.vx), DynamicLaw(target=p.y.diff(t), rate=p.vy)]
