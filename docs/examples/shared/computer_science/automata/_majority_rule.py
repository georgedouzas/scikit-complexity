"""Define the majority rule of a binary automaton on a group."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

import numpy as np

from shared.computer_science.automata._generator_neighborhood import GeneratorNeighborhood
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseNeighborhood
from skcomplex.types import Array, Role

FREE_GENERATORS = GeneratorNeighborhood(('a', 'b'))


class MajorityRuleInteraction(Interaction):
    """Majority rule of binary cells on the sites of a group.

    Every cell takes the value held by more than half of itself and its neighbours, and a tie keeps its value. Only the
    neighbours inside the space count, so the cells on the boundary of a ball read fewer neighbours.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        neighborhood:
            The neighbours of every cell, such as the generators of the group and their inverses.
    """

    def __init__(self, label: str, *, target: Role = 'cells', neighborhood: BaseNeighborhood = FREE_GENERATORS) -> None:
        super().__init__(label)
        self.target = target
        self.neighborhood = neighborhood

    @staticmethod
    def _get_majority(center: Array, *values: Array, degree: Array, **kwargs: object) -> Array:
        """Return the value held by more than half of a cell and its neighbours, keeping it on a tie."""
        total = center + np.sum(values, axis=0)
        count = degree + 1
        return np.where(2 * total > count, 1.0, np.where(2 * total < count, 0.0, center))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the majority of every cell and its neighbours as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=alive,
                update=self._get_majority,
                update_params={'neighborhood': self.neighborhood},
                label=self.label,
            ),
        ]
