"""Define the rotation of phases at their natural frequencies."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt

from .....core.components.interactions import Interaction
from .....core.components.laws import RateLaw
from .....core.types import PerMember, Role


class PhaseRotationInteraction(Interaction):
    """Rotation of the phase `theta` of an oscillator at its natural frequency `omega`, `theta' = omega`.

    The target holds the phase, and the interaction holds the natural frequency of every member, so other interactions
    that read it, such as a frequency-weighted coupling, read `s.<label>.omega`. Couplings to other oscillators add to
    the rate of the phase, as for a clock, a firefly, or a generator of a power grid.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator or the group of oscillators.

        omega:
            The natural frequency of every member, or one number for all.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.common.oscillators import PhaseRotationInteraction
        >>> clocks = Element('clocks', values={'theta': 0.0}, n_members=2)
        >>> rotation = PhaseRotationInteraction('turn', target='clocks', omega=[1.0, 2.0])
        >>> system = System(elements=[clocks], interactions=[rotation])
        >>> system.prepare().simulate(horizon=np.arange(3) * 0.5).get_values('clocks.theta')[-1].tolist()
        [1.0, 2.0]
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phase of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [RateLaw(context.target.theta.diff(context.t), context.omega)]
