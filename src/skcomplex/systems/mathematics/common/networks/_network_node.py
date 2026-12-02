"""Nodes of a network.

The nodes carry their degree, clustering, betweenness, and community.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated

from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from .....core.components.elements import Element
from .....core.components.spaces import BaseSpace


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

    Examples:
        >>> from skcomplex.systems.mathematics.common.networks import NetworkNodeElement
        >>> NetworkNodeElement('nodes', degree=[1.0, 2.0, 1.0], n_members=3).degree
        [1.0, 2.0, 1.0]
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
        super().__init__(label, n_members=n_members, space=space)
        self.degree = degree
        self.clustering = clustering
        self.betweenness = betweenness
        self.community = community
