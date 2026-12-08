"""Define the Stuart-Landau flow.

It is the normal form of a supercritical Hopf bifurcation of a complex amplitude.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from .....core.components.interactions import Interaction
from .....core.components.laws import RateLaw
from .....core.types import PerMember, Role


class StuartLandauInteraction(Interaction):
    """Stuart-Landau flow of `z = x + i y`, `z' = tau ((mu + i omega) z - kappa (1 + i beta) |z|^2 z)`.

    The flow is the normal form of a supercritical Hopf bifurcation. For `mu > 0` the oscillator settles on the limit
    cycle of radius `sqrt(mu / kappa)`, which it turns at the frequency `tau (omega - beta mu)`, and for `mu < 0` it
    decays to the fixed point 0. The target holds the values `x` and `y` of `z`, and the interaction holds the natural
    frequency `omega` and the time scale `tau`, one of each per member of a group, as for a laser near threshold, a
    chemical oscillator, or a neuron that starts to fire.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator or the group of oscillators.

        mu:
            The distance from the Hopf bifurcation.

        beta:
            The shear, how the frequency changes with the amplitude.

        kappa:
            The strength of the saturation.

        omega:
            The natural frequency of every member, or one number for all.

        tau:
            The time scale of every member, or one number for all.

    Examples:
        >>> import numpy as np
        >>> import math
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.common.oscillators import StuartLandauInteraction
        >>> values = {'x': 0.1, 'y': 0.0}
        >>> flow = StuartLandauInteraction('flow', target='oscillator', mu=4.0)
        >>> system = System(elements=[Element('oscillator', values=values)], interactions=[flow])
        >>> trajectory = system.prepare().simulate(horizon=np.arange(21) * 0.5)
        >>> round(math.hypot(trajectory.get_values('oscillator.x')[-1], trajectory.get_values('oscillator.y')[-1]), 4)
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 1.0,
        beta: float = 0.0,
        kappa: Annotated[float, RealSet.open(0, oo)] = 1.0,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        tau: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.beta = beta
        self.kappa = kappa
        self.omega = omega
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the real and imaginary parts of `z`.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t, mu, beta = context.target, context.t, context.mu, context.beta
        omega, tau = context.omega, context.tau
        saturation = context.kappa * (s.x**2 + s.y**2)
        self.laws_ = [
            RateLaw(s.x.diff(t), tau * (mu * s.x - omega * s.y - saturation * (s.x - beta * s.y))),
            RateLaw(s.y.diff(t), tau * (mu * s.y + omega * s.x - saturation * (s.y + beta * s.x))),
        ]
