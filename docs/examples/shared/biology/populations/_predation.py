"""Lotka-Volterra predation, where encounters remove prey and feed predators."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Interaction
from skcomplex.types import Role


class PredationInteraction(Interaction):
    """Lotka-Volterra predation, where encounters remove prey and feed predators.

    The prey loses `a * predator * prey` per unit time and the predator gains `b * predator * prey`.

    Args:
        label:
            The label of the interaction.

        predator:
            The path of the predator population.

        prey:
            The path of the prey population.

        a:
            The attack rate.

        b:
            The conversion rate of eaten prey into predators.
    """

    def __init__(
        self,
        label: str,
        *,
        predator: Role,
        prey: Role,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.predator = predator
        self.prey = prey
        self.a = a
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates `-a * predator * prey` and `b * predator * prey`.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        encounters = s.get_value(f'{self.predator}.x') * s.get_value(f'{self.prey}.x')
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.prey}.x'), rate=-s.get_value('a') * encounters),
            DynamicLaw(target=s.get_value(f'{self.predator}.x'), rate=s.get_value('b') * encounters),
        ]
