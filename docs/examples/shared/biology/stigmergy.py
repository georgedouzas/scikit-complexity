"""Stigmergy realizations shared by the biology packages.

They cover marks that animals leave in the environment.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.types import Role


class EvaporationInteraction(Interaction):
    """Evaporation of a mark, `dm/dt = -e m`.

    The rate `e` is a parameter of the interaction.

    Animals leave marks such as pheromone or emotional traces in the cells of a field, and every mark evaporates at
    the same rate.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element or field that holds the mark.

        state:
            The name of the state of the target that holds the mark.

        evaporation:
            The rate of evaporation.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'level',
        evaporation: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.evaporation = evaporation

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=getattr(context.target, self.state), rate=self._get_rate(context)),
        ]

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the loss `-e m` of the mark.

        Args:
            namespace:
                The namespace of the interaction, with its rate and the namespace of the target.

        Returns:
            rate:
                The rate of the mark.
        """
        loss: Expression = -namespace.evaporation * getattr(namespace.target, self.state)
        return loss


__all__: list[str] = [
    'EvaporationInteraction',
]
