"""Define the elements that the systems of several fields share.

They hold one nonnegative amount, or the position of a point in a continuous space.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element


class NonnegativeElement(Element):
    """An element that holds one nonnegative number `x`.

    The number is an amount, a share, a concentration, or the density at one class of a distribution. The reactions,
    flows, and encounters of its system change it, and a value below zero is rejected. With `n_members` it holds one
    number per member, and with `space` one number per site, such as a distribution over the classes of a lattice.

    Unlike `Element`, which takes any values, it fixes one value `x` at zero or above. Choose it when a system tracks an
    amount that cannot be negative, such as a count, a mass, or a sum of money.

    It appears in many fields. The number of people infected in an epidemic, the moles of a chemical species in a
    reactor, the money in a bank account, and the tokens in a place of a Petri net are each one nonnegative number.

    Args:
        label:
            The label of the element, unique among the components of its system.

        x:
            The initial value, a nonnegative number, or one per member or site.

        n_members:
            The number of members, or `None` for one.

        space:
            The space with one member per site, or `None` for none.

    Attributes:
        default_visual_:
            How the element is drawn by default, the `_visual` of its class.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x


class PointElement(Element):
    """An element of a point at the position `x` that the forces on it move.

    The forces give the acceleration `x''` of the position, and the velocity is the value `x'`, which starts at zero
    unless `values` gives it.

    Unlike `Element`, which takes any values, it names the position `x` and draws it as a point. Choose it when members
    are bodies that move by forces in a continuous space.

    It appears in many fields. Atoms of a gas, stars of a cluster, birds of a flock, and pedestrians of a crowd are
    points that move by the forces on them.

    Args:
        label:
            The label of the point.

        x:
            The initial position. A number applies to every component.

        states:
            Further values by name, such as the starting velocity `"x'"`.

        constants:
            Values by name that no law changes, such as the mass `m`.

        n_members:
            The number of points, or `None` for one.

        space:
            The space whose sites hold one point each, or `None`.
    """

    _visual = ('points', {'position': 'x'})

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = 0.0,
        *,
        states: Mapping[str, object] | None = None,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, constants=constants, space=space)
        self.n_members = n_members
        self.x = x


__all__: list[str] = [
    'NonnegativeElement',
    'PointElement',
]
