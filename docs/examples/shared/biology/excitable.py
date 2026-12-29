"""Excitable kinetics shared by the biology packages.

They are theta neurons and spike resets.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import cos

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element, Interaction
from skcomplex.types import Array, Period, PerMember, Role


class SpikeResetInteraction(Interaction):
    """Spike of a neuron that resets its potential when it crosses a threshold upwards.

    When the potential `v` rises through `threshold`, it is set to `after`, and the state `kicked`, such as a recovery
    variable or a synaptic trace, grows by `kick`. Every spike is an event labelled by the interaction.

    Args:
        label:
            The label of the interaction and of its events.

        target:
            The path of the neuron.

        state:
            The name of the potential.

        threshold:
            The potential of a spike.

        after:
            The potential after a spike.

        kicked:
            The name of the state a spike increments, or `None` for none.

        kick:
            The increment of the kicked state at a spike.

    Raises:
        ValidationError:
            The direction is not -1, 0, or 1, or the guard or a new value is not a function.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'v',
        threshold: float = 1.0,
        after: float = 0.0,
        kicked: str | None = None,
        kick: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.threshold = threshold
        self.after = after
        self.kicked = kicked
        self.kick = kick

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the spike, an event when the potential rises through the threshold.

        Args:
            context:
                The namespace of the neuron, the threshold, the potential after a spike, and the kick.
        """
        super()._prepare(context)
        neuron = context.get_value(self.target)
        potential = getattr(neuron, self.state)
        reset = {potential: context.get_value('after')}
        if self.kicked is not None:
            kicked = getattr(neuron, self.kicked)
            reset[kicked] = kicked + context.get_value('kick')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                events={
                    self.label: {'when': potential - context.get_value('threshold'), 'reset': reset, 'direction': 1},
                },
            ),
        ]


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
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[float | Array, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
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
    """

    def __init__(self, label: str, *, target: Role, eta: Annotated[npt.ArrayLike, PerMember('target')] = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the phase dynamics of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        theta, eta = context.get_value(f'{self.target}.theta'), context.get_value('eta')
        self.laws_ = [DynamicLaw(target=theta, rate=1 - cos(theta) + (1 + cos(theta)) * eta)]


__all__: list[str] = [
    'SpikeResetInteraction',
    'ThetaNeuronElement',
    'ThetaNeuronInteraction',
]
