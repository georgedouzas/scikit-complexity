"""Evolution systems: finite populations of individuals.

The individuals reproduce, mutate, and climb fitness landscapes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ, oo
from sage.sets.real_set import RealSet

from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element


class IndividualElement(Element):
    """Individual of a finite population, with an integer trait or genome.

    Args:
        label:
            The label of the agent or group.

        trait:
            The trait, a type index or the bits of a genome.

        fitness:
            The fitness of the trait.

        constants:
            Further values by name, or `None` for none.

        n_members:
            The number of individuals, or `None` for one.

        space:
            The space of the individuals, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'trait'})

    def __init__(
        self,
        label: str,
        *,
        trait: Annotated[float | npt.ArrayLike, ZZ] = 0.0,
        fitness: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 1.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.trait = trait
        self.fitness = fitness
