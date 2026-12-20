"""Active particle in the plane.

The particle has a position `x` and an orientation `theta`.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from typing import Annotated

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.types import Period

POINTS = ('points', {'position': 'x', 'radius': 0.2})


class ActiveParticleElement(Element):
    """Active particle in the plane with the position `x` and the orientation `theta`.

    A `SelfPropulsionInteraction` moves the position along the orientation, and an `ActiveDiffusionInteraction` makes
    both diffuse and the orientation turn.

    Args:
        label:
            The label of the particle or the group.

        x:
            The initial position, one row per particle or shared.

        theta:
            The initial orientation, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.
    """

    _visual = POINTS

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.theta = theta
