"""Define population densities, the density of a structured population at one class."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.general.elements import NonnegativeElement
from skcomplex.components.spaces import BaseSpace


class PopulationDensityElement(NonnegativeElement):
    """Value `x` of the density of a structured population at one class.

    A structured population is this element on a lattice of classes, such as sizes or activities, with one value per
    class, and growth, encounters, and transport change it. The element has no laws of its own.

    Args:
        label:
            The label of the element, unique among the components of its system.

        x:
            The initial density, a nonnegative number.

        n_members:
            The number of members, or `None` for one.

        space:
            The space with one member per site, such as a lattice of classes, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, space=space)
        self.n_members = n_members
