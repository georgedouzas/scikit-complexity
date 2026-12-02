"""Ising spins, up at 1 or down at -1."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from .....core.components.elements import Element
from .....core.components.spaces import BaseSpace


class IsingSpinElement(Element):
    """Ising spins, up at 1 or down at -1.

    An `IsingSamplingInteraction` flips the spins by Monte Carlo sweeps, with the coupling, the field, and the
    temperature of the interaction.

    Args:
        label:
            The label of the spin or the lattice of spins.

        spin:
            The initial spin, 1 or -1, or one spin per site.

        space:
            The lattice or network of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.common.spins import IsingSpinElement
        >>> IsingSpinElement('spin').spin
        1.0
    """

    def __init__(self, label: str, *, spin: object = 1.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.spin = spin
