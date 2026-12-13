"""Define the inertia of bodies.

It holds the mass of every body that the forces on it read.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from .....core.components.interactions import Interaction
from .....core.types import PerMember, Role


class InertiaInteraction(Interaction):
    """Inertia of bodies, the mass `mass` of every member of the target.

    It sets no law of its own. Every force on the target divides by the mass, `x'' = F / mass`, and reads it as
    `s.<label>.mass`, with the label of this interaction, so the mass lives in one place and `set_params` on it reaches
    every force. It is the mass of a ball on a spring, of the atoms of a gas, or of the beads of a string.

    Args:
        label:
            The label of the interaction, which the forces on the target name.

        target:
            The path of the body or the group of bodies.

        mass:
            The mass of every member, or one number for all.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.elements import PointElement
        >>> from skcomplex.systems.physics.common.particles import InertiaInteraction, RestoringForceInteraction
        >>> ball = PointElement('ball', x=1.0)
        >>> inertia = InertiaInteraction('inertia', target='ball', mass=4.0)
        >>> spring = RestoringForceInteraction('spring', target='ball', k=1.0)
        >>> system = System(elements=[ball], interactions=[inertia, spring]).prepare()
        >>> round(float(system.simulate(horizon=np.arange(2) * 3.0).get_values('ball.x')[-1]), 3)
        0.071
    """

    _law_classes = ()

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mass: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mass = mass

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set no law, since the forces on the target read the mass.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = []
