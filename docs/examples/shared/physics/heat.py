"""The heat field that several heat scripts share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace


class HeatElement(Element):
    """Sites of a plate with the temperature `u`.

    The conduction of the system holds the heat diffusion coefficient.

    Args:
        label:
            The label of the plate.

        u:
            The initial temperature, one value per site or one for all.

        space:
            The lattice or the mesh of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u
