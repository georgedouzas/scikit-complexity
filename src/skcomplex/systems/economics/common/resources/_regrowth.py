"""Define regrowth, the linear growth back of a renewable resource.

It grows back up to its capacity.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated, cast

import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from .....core.components.interactions import Interaction
from .....core.components.laws import BaseLaw, UpdateLaw
from .....core.components.types import SystemViewProtocol
from .....core.types import PerMember, Role


class RegrowthInteraction(Interaction):
    """Linear regrowth of a resource held by the agents of a group.

    It grows by a fixed amount a step up to their capacity. Every step the resource `x` of an agent grows by the amount
    `growth`, `x = min(K, x + growth)`, or by that share of its capacity `K` when the regrowth is relative,
    `x = min(K, x + growth K)`. It holds the capacity of every agent. It is a rule of the system that grows every agent,
    such as the sugar of a patch of Sugarscape or the food of a plot of land.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group whose resource grows back.

        state:
            The name of the state that holds the resource.

        capacity:
            The capacity of every agent, the most of the resource it holds.

        growth:
            The regrowth in a step, an amount or a share of the capacity.

        relative:
            Whether the regrowth is a share of the capacity rather than an amount.

        phase:
            The phase of the step the regrowth runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.economics.common.resources import RegrowthInteraction
        >>> regrowth = RegrowthInteraction('regrowth', target='patches', state='sugar', capacity=[4.0, 2.0])
        >>> regrowth.capacity
        [4.0, 2.0]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str,
        capacity: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        growth: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        relative: bool = False,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.capacity = capacity
        self.growth = growth
        self.relative = relative
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the regrowth of every agent of the target as a rule of the system, in its phase.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._regrow, phase=self.phase)]

    def _regrow(self, system: SystemViewProtocol) -> None:
        """Grow the resource of every agent back, at most to its capacity."""
        for agent in system.get_agents('target'):
            capacity = system.get_parameter('capacity', agent)
            growth = system.get_parameter('growth') * (capacity if self.relative else 1.0)
            agent.set_value(self.state, min(capacity, cast(float, agent.get_value(self.state)) + growth))
