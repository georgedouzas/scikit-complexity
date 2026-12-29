"""Nodes of networks shared by the mathematics packages.

They are network nodes, regulated nodes, vertices, and ranked nodes with the PageRank iteration.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element, Interaction
from skcomplex.types import Role


class NetworkNodeElement(Element):
    """Nodes of a network, each with its degree, clustering, betweenness, and community.

    Args:
        label:
            The label of the nodes.

        degree:
            The degree of every node, one per node or shared.

        clustering:
            The clustering coefficient of every node, one per node or shared.

        betweenness:
            The normalized betweenness centrality of every node, one per node or shared.

        community:
            The index of the community of every node, one per node or shared.

        n_members:
            The number of nodes, or `None` for one.

        space:
            The network with one node per site, or `None`.
    """

    _visual = ('agents', {'color_by': 'community'})

    def __init__(
        self,
        label: str,
        *,
        degree: Annotated[object, NN] = 0.0,
        clustering: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        betweenness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        community: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.degree = degree
        self.clustering = clustering
        self.betweenness = betweenness
        self.community = community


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
    """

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
        page, other, damping = (
            context.get_value(self.target),
            context.get_value(f'{self.target}.other'),
            context.get_value('damping'),
        )
        term = damping * other.rank / other.degree + (1 - damping) / (context.get_value('n_nodes') * page.degree)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=page.rank, update=neighbors(term))]


ACTIVITY_VISUAL = ('sites', {'states': ['active'], 'low': 0.0, 'high': 1.0})


class RegulatedNodeElement(Element):
    """Node of a network with triadic regulation.

    The node is active when it belongs to the giant component of the active links.

    Args:
        label:
            The label of the node group.

        active:
            1 when the node is in the giant component of the active links, and 0 otherwise.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = ACTIVITY_VISUAL

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.active = active


DEGREE_VISUAL = ('sites', {'states': ['degree']})


class VertexElement(Element):
    """Node of a growing network, with its age in steps and its degree.

    New nodes start with the age their growth gives, and the maps of the system age the node and read its degree from
    the edges at the start of every step.

    Args:
        label:
            The label of the node group.

        age:
            The number of steps since the node joined.

        degree:
            The number of edges of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = DEGREE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        age: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        degree: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.age = age
        self.degree = degree


__all__: list[str] = [
    'NetworkNodeElement',
    'NodeRankElement',
    'PagerankInteraction',
    'RegulatedNodeElement',
    'VertexElement',
]
