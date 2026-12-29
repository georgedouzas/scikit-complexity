"""Define particles in the double well `x^4 / 4 - x^2 / 2`.

The particles are forced periodically and by noise.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import cos, oo, sqrt
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Element, Interaction
from skcomplex.types import Role


class DoubleWellElement(Element):
    """Particles at the positions `x` in a double well.

    Args:
        label:
            The label of the particles.

        x:
            The initial position, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.
    """

    def __init__(self, label: str, *, x: object = -1.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


class DoubleWellInteraction(Interaction):
    """Overdamped motion in the double well `x^4 / 4 - x^2 / 2`, forced periodically and by noise.

    The position follows `dx = (x - x^3 + amplitude cos(2 pi frequency t)) dt + sqrt(2 D) dW`. It is a particle that
    hops between two wells, a bistable switch, or the climate between two states.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles.

        amplitude:
            The amplitude of the periodic forcing.

        frequency:
            The frequency of the forcing.

        D:
            The noise intensity.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        amplitude: float = 0.1,
        frequency: float = 0.01,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.12,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.amplitude = amplitude
        self.frequency = frequency
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift and the noise of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        drive = s.get_value('amplitude') * cos(2 * math.pi * s.get_value('frequency') * t)
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=x - x**3 + drive),
            DynamicLaw(target=x, noise=sqrt(2 * s.get_value('D'))),
        ]
