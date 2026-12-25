"""Define the life-like rule of cells, such as `B3/S23` of Conway's Game of Life."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace

from shared.computer_science.automata._codes import life
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseNeighborhood, Neighborhood
from skcomplex.types import Role

MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})


class LifeRuleInteraction(Interaction):
    """Life-like rule of cells, such as `B3/S23` of Conway's Game of Life.

    A dead cell comes to life when its number of live neighbours is one of `born`, and a live cell stays alive when it
    is one of `survive`. Every other cell is dead at the next step.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        born:
            The numbers of live neighbours that bring a dead cell to life.

        survive:
            The numbers of live neighbours that keep a live cell alive.

        neighborhood:
            The neighbours every cell counts, the eight cells around it by default.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'cells',
        born: Sequence[int] = (3,),
        survive: Sequence[int] = (2, 3),
        neighborhood: BaseNeighborhood = MOORE,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.born = born
        self.survive = survive
        self.neighborhood = neighborhood

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the local rule of the cells as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        rule = life(self.born, self.survive)
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=alive,
                update=rule,
                update_params={'neighborhood': self.neighborhood, 'rule': 'outer-totalistic'},
                label=self.label,
            ),
        ]
