"""Player of the spatial public goods game.

It is a cooperator at 1 and a defector at 0, with its payoff.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated

from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace


class ContributorElement(Element):
    """Player of the spatial public goods game, with its payoff.

    It is a cooperator at 1 and a defector at 0. The play is a `PublicGoodsInteraction` of the lattice or a
    `HyperedgeGoodsInteraction` of a hypergraph, and the imitation an `ImitationInteraction` that reads the payoffs of
    the same step, which `PublicGoodsGameSystem` and `HypergraphPublicGoodsSystem` add. The play holds the synergy and
    the imitation the intensity of its choice, the inverse of the noise.

    Args:
        label:
            The label of the player or the lattice group.

        strategy:
            The initial strategy, 1 or 0.

        payoff:
            The payoff of the last play, the sum of the shares of its groups minus its contributions.

        space:
            The lattice or network with one player per site, or `None` for one player.

    Examples:
        >>> from skcomplex.systems.social.cooperation import ContributorElement
        >>> ContributorElement('player', strategy=0.0).strategy
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        payoff: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.strategy = strategy
        self.payoff = payoff
