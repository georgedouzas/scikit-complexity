"""Theta neuron of Ermentrout and Kopell, a spiking phase.

The phase follows `theta' = (1 - cos theta) + (1 + cos theta) eta`.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import cos

from .....core.components.elements import Element
from .....core.components.interactions import Interaction
from .....core.components.laws import RateLaw
from .....core.components.spaces import BaseSpace
from .....core.types import Array, Period, PerMember, Role


class ThetaNeuronElement(Element):
    """Theta neurons, each with a phase `theta` that wraps around.

    `ThetaNeuronInteraction` turns the phase with the excitability of every neuron.

    Args:
        label:
            The label of the neuron or the group.

        theta:
            The initial phase, one per neuron or shared.

        n_members:
            The number of neurons, or `None` for one.

        space:
            The space whose sites hold one neuron each, such as a network, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.common.excitable import ThetaNeuronElement
        >>> ThetaNeuronElement('neurons', theta=0.5, n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[float | Array, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.theta = theta


class ThetaNeuronInteraction(Interaction):
    """Phase dynamics of theta neurons, `theta' = (1 - cos theta) + (1 + cos theta) eta`.

    The neuron fires when its phase passes π. With `eta > 0` it fires periodically with period `π / sqrt(eta)`, and
    with `eta < 0` it is excitable. The change of variable `V = tan(theta / 2)` turns it into the quadratic
    integrate-and-fire neuron `V' = V² + eta`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the neurons, whose value is `theta`.

        eta:
            The excitability of every neuron.

    Examples:
        >>> from skcomplex.systems.biology.common.excitable import ThetaNeuronInteraction
        >>> ThetaNeuronInteraction('phases', target='neurons').target
        'neurons'
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, eta: Annotated[npt.ArrayLike, PerMember('target')] = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the phase dynamics of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta, eta = context.target.theta, context.eta
        self.laws_ = [RateLaw(theta, 1 - cos(theta) + (1 + cos(theta)) * eta)]
