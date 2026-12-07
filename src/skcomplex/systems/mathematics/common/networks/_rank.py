"""Ranks of the nodes of a network and the PageRank iteration that sets them."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from .....core.components.elements import Element
from .....core.components.interactions import Interaction
from .....core.components.laws import BaseLaw, UpdateLaw
from .....core.components.laws.utils import neighbors
from .....core.components.spaces import BaseSpace
from .....core.types import Role


class NodeRankElement(Element):
    """Pages of a network, each with its rank `rank` and its number `degree` of links.

    Args:
        label:
            The label of the pages.

        rank:
            The initial rank, one per page or shared.

        degree:
            The number of links, one per page or shared.

        space:
            The network with one page per node, or `None` for one page.

    Examples:
        >>> from skcomplex.systems.mathematics.common.networks import NodeRankElement
        >>> NodeRankElement('pages', degree=2.0).degree
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        rank: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        degree: Annotated[object, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rank = rank
        self.degree = degree


class PagerankInteraction(Interaction):
    """The PageRank iteration `r_i' = Σ_j A_ij (d r_j / k_j + (1 - d) / (n k_i))` of a random surfer.

    The surfer follows a link with the probability `d` and jumps to a random page of the `n` pages otherwise, so the
    ranks of an undirected network without isolated pages stay normalized.

    Args:
        label:
            The label of the interaction.

        target:
            The pages whose ranks the iteration sets.

        damping:
            The probability `d` that the surfer follows a link rather than jumping to a random page.

        n_nodes:
            The number `n` of pages of the network.

    Examples:
        >>> from skcomplex.systems.mathematics.common.networks import PagerankInteraction
        >>> PagerankInteraction('links', damping=0.9).damping
        0.9
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'pages', damping: float = 0.85, n_nodes: int = 1) -> None:
        super().__init__(label)
        self.target = target
        self.damping = damping
        self.n_nodes = n_nodes

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next rank, summed over the links of every page, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        page, other, damping = context.target, context.target.other, context.damping
        term = damping * other.rank / other.degree + (1 - damping) / (context.n_nodes * page.degree)
        self.laws_: list[BaseLaw] = [UpdateLaw(page.rank, neighbors(term))]
