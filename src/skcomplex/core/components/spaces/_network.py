"""Define the space of the nodes of a graph, which members occupy."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import ClassVar, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
import scipy.sparse
import xgi

from ..._tags import SystemTags, Tags
from ...errors import SpaceError, ValidationError
from ...types import Indices
from ._base import BaseNeighborhood, BaseSpace
from ._neighborhood import Neighborhood

MIN_HYPEREDGE_NODES = 2


class NetworkSpace(BaseSpace):
    """A space of a graph whose nodes the members occupy, with layers of relations.

    It places one member on every node of a NetworkX graph, in the order of `graph.nodes`, and the neighbours of a node
    are the nodes its edges reach, such as the 100 people of `NetworkSpace(nx.erdos_renyi_graph(100, 0.1, seed=0))`.
    Edges are numbered in the order of `graph.edges`, and on an undirected graph an edge starts at the end that comes
    first. Named layers add more edges over the same nodes, such as work and home, and hyperedges join more than two
    nodes at once. A disease spreads on a contact network, generators keep in step on a power grid, banks lend to each
    other, and neurons fire along their synapses.

    Read more in the user guide, under Spaces.

    Args:
        graph:
            The NetworkX graph, the default layer.

        layers:
            The named layers over the nodes of the graph, a dict of NetworkX graphs by label, such as
            `{'work': nx.complete_graph(3)}`, or `None` for none. A law reads the neighbours along a layer with
            `Neighborhood('adjacency', {'layer': 'work'})`.

        capacity:
            The largest number of agents on a node, or `None` for no limit.

        fill:
            The value lattice rules read in the padding slots of nodes with fewer neighbours than the largest degree.

        hyperedges:
            The hyperedges of the network, which hyperedge interactions and groups on hyperedges read: sequences of at
            least two nodes, an XGI `Hypergraph`, or an XGI `SimplicialComplex`, whose faces of at least two nodes are
            its hyperedges. The members of an XGI hyperedge follow the order of the nodes of the graph.

        label:
            The name of the space in its system, such as `'grid'`.

    Attributes:
        axes_:
            The name of the one coordinate of the network, `('node',)`, so an agent's value `node` places it at that
            node.

        graphs_:
            The graph of every layer by label, `None` first for the graph of the network.

        edges_:
            The source and target node index of every edge of every layer by label, in the order of `graph.edges`.

        adjacency_:
            The neighbours of every node of every layer by label in compressed sparse row form: the start of the
            neighbours of every node with the number of entries last, the sorted neighbours of every node in turn, the
            successors on a directed graph, and the edge that joins every node to every neighbour.

        hyperedges_:
            The node index of every member of every hyperedge, in the order of the hyperedges.

        incidence_:
            The sparse incidence matrix of the hyperedges, with one row per node and one column per hyperedge.

        memberships_:
            The indices of the hyperedges every node belongs to, in increasing order.

    See Also:
        LatticeSpace: Places members on a regular grid.
        CellComplexSpace: Adds faces and directions to the nodes and edges.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.core.components.spaces import NetworkSpace
        >>> space = NetworkSpace(nx.path_graph(3)).prepare()
        >>> space.size_, [edge.tolist() for edge in space.edges_[None]]
        (3, [[0, 1], [1, 2]])
    """

    _space_tag: ClassVar[str] = 'network'

    def _get_tags(self) -> Tags:
        """Return the tags of the network: a hypergraph with hyperedges, and no laws."""
        hypergraph = isinstance(self.hyperedges, xgi.Hypergraph) or len(self.hyperedges) > 0
        tag = 'hypergraph' if hypergraph else self._space_tag
        return Tags('space', system_tags=SystemTags(space=frozenset({tag})))

    def __init__(
        self,
        graph: nx.Graph,
        *,
        layers: Mapping[str, nx.Graph] | None = None,
        capacity: int | None = None,
        fill: float = 0.0,
        hyperedges: Sequence[Sequence[object]] | xgi.Hypergraph = (),
        label: str = 'space',
    ) -> None:
        super().__init__(label)
        self.graph = graph
        self.layers = layers
        self.capacity = capacity
        self.fill = fill
        self.hyperedges = hyperedges

    def _get_edges(self, graph: nx.Graph) -> tuple[Indices, Indices]:
        """Return the source and target node of every edge of a layer.

        If undirected, the end first in node order comes first.
        """
        index = {node: number for number, node in enumerate(self.graph.nodes)}
        pairs = np.array([(index[first], index[second]) for first, second in graph.edges()], dtype=np.intp)
        pairs = pairs.reshape(-1, 2)
        if not graph.is_directed():
            pairs = np.sort(pairs, axis=1)
        return pairs[:, 0].copy(), pairs[:, 1].copy()

    def _get_adjacency(self, sources: Indices, targets: Indices, directed: bool) -> tuple[Indices, Indices, Indices]:
        """Return the neighbours of every node in compressed sparse row form.

        It also returns the edge of every entry.
        """
        edges = np.arange(sources.size, dtype=np.intp)
        readers = sources if directed else np.concatenate([sources, targets])
        others = targets if directed else np.concatenate([targets, sources])
        ids = edges if directed else np.concatenate([edges, edges])
        order = np.lexsort((others, readers))
        counts = np.bincount(readers, minlength=self.size_)
        indptr = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(counts)]).astype(np.intp)
        return indptr, others[order].astype(np.intp), ids[order].astype(np.intp)

    def _get_hyperedges(self) -> list[tuple[object, ...]]:
        """Return the nodes of every hyperedge.

        Those of an XGI hyperedge come in the order of the nodes of the graph.
        """
        if not isinstance(self.hyperedges, xgi.Hypergraph):
            return [tuple(hyperedge) for hyperedge in self.hyperedges]
        order = {node: number for number, node in enumerate(self.graph.nodes)}
        members = self.hyperedges.edges.members(dtype=list)
        return [
            tuple(sorted(hyperedge, key=lambda node: order.get(node, len(order))))
            for hyperedge in members
            if len(hyperedge) >= MIN_HYPEREDGE_NODES
        ]

    def _get_lacks(self) -> frozenset[str]:
        """Return that a network shows no image, having no grid of sites."""
        return frozenset({'image'})

    def _count_parts(self, on: str, layer: str | None = None) -> int:
        """Return the number of nodes, of edges of a layer, or of hyperedges.

        A group has one member on each.

        Args:
            on:
                `'sites'`, `'edges'`, or `'hyperedges'`.

            layer:
                The layer whose edges a group lives on, or `None` for the graph of the network.

        Returns:
            count:
                The number of parts.

        Raises:
            SpaceError:
                The network has no such layer, or no hyperedges.
        """
        if on == 'edges':
            self._check_layer(layer)
            return int(self.edges_[layer][0].size)
        if on == 'hyperedges' and self.hyperedges_:
            return len(self.hyperedges_)
        return super()._count_parts(on, layer)

    def _check_layer(self, layer: str | None) -> None:
        """Raise an error for a layer the network does not have.

        Args:
            layer:
                The label of the layer, or `None` for the graph of the network.

        Raises:
            SpaceError:
                The network has no such layer.
        """
        if layer not in self.edges_:
            known = ', '.join(repr(label) for label in self.edges_)
            error_msg = f'{self._get_owner()} has no layer {layer!r}. Its layers are {known}.'
            raise SpaceError(error_msg)

    def _check_layers(self, nodes: set[object]) -> None:
        """Raise an error for layers that are no dict of graphs over the nodes.

        Args:
            nodes:
                The nodes of the graph of the network.

        Raises:
            ValidationError:
                The layers are no mapping, a label is no string, a layer is no graph, or a layer has other nodes than
                the graph.
        """
        if self.layers is None:
            return
        if not isinstance(self.layers, Mapping):
            error_msg = f'The layers of {self._get_owner()} are a dict of graphs by label, not {self.layers!r}.'
            raise ValidationError(error_msg)
        for label, graph in self.layers.items():
            if not isinstance(label, str):
                error_msg = f'A label in `layers` of {self._get_owner()} must be a string, but it is {label!r}.'
                raise ValidationError(error_msg)
            if not isinstance(graph, nx.Graph):
                error_msg = (
                    f'The layer {label!r} in `layers` of {self._get_owner()} must be a NetworkX graph, but it is '
                    f'{graph!r}.'
                )
                raise ValidationError(error_msg)
            if set(graph.nodes) != nodes:
                error_msg = (
                    f'The layer {label!r} in `layers` of {self._get_owner()} has other nodes than the graph. Give it '
                    'the nodes '
                    'of the graph.'
                )
                raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a hyperedge or a layer that does not fit the graph nodes.

        Raises:
            ValidationError:
                A hyperedge has fewer than two nodes of the graph, or a layer is invalid.
        """
        super()._check()
        nodes = set(self.graph.nodes)
        for hyperedge in self._get_hyperedges():
            if len(hyperedge) < MIN_HYPEREDGE_NODES or not set(hyperedge) <= nodes:
                error_msg = (
                    f'The hyperedge {tuple(hyperedge)} in `hyperedges` of {self._get_owner()} needs at least two nodes '
                    'of the graph.'
                )
                raise ValidationError(error_msg)
        self._check_layers(nodes)

    def _prepare(self, context: None = None) -> None:
        """Set the graph, the edges, the adjacency of every layer, and the node positions."""
        super()._prepare(context)
        self.size_ = int(self.graph.number_of_nodes())
        self.axes_ = ('node',)
        self.n_dim_ = 1
        self.shape_ = (self.size_,)
        self.periodic_ = False
        self.default_visual_ = 'sites'
        graphs: dict[str | None, nx.Graph] = {None: self.graph}
        graphs.update(self.layers or {})
        self.graphs_ = graphs
        self.edges_ = {label: self._get_edges(graph) for label, graph in self.graphs_.items()}
        self.adjacency_ = {
            label: self._get_adjacency(*self.edges_[label], graph.is_directed())
            for label, graph in self.graphs_.items()
        }
        given = nx.get_node_attributes(self.graph, 'pos')
        if self.size_ and len(given) == self.size_:
            self.positions_ = np.asarray([given[node] for node in self.graph.nodes], dtype=float)
        else:
            layout = nx.circular_layout(self.graph)
            self.positions_ = np.asarray([layout[node] for node in self.graph.nodes], dtype=float).reshape(-1, 2)
        index = {node: number for number, node in enumerate(self.graph.nodes)}
        self.hyperedges_ = tuple(tuple(index[node] for node in hyperedge) for hyperedge in self._get_hyperedges())
        rows = [node for hyperedge in self.hyperedges_ for node in hyperedge]
        columns = [number for number, hyperedge in enumerate(self.hyperedges_) for _ in hyperedge]
        shape = (self.size_, len(self.hyperedges_))
        incidence = scipy.sparse.csr_array((np.ones(len(rows)), (rows, columns)), shape=shape)
        incidence.sort_indices()
        self.incidence_ = incidence
        self.memberships_ = tuple(
            tuple(int(item) for item in self.incidence_.indices[start:stop])
            for start, stop in zip(self.incidence_.indptr[:-1], self.incidence_.indptr[1:], strict=True)
        )

    def _has_sites(self) -> bool:
        """Check whether the space has sites joined by neighbours, which its nodes are."""
        return True

    def _get_default_neighborhood(self) -> Neighborhood:
        """Return the neighbours along the edges of the graph."""
        return Neighborhood('adjacency')

    def _get_index_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the node index of every neighbour of every node.

        It is padded with the number of nodes. The table has one row per node and one column per neighbour slot, as wide
        as the largest degree, plus one column for the node itself when the neighbourhood includes it.
        """
        if not (isinstance(neighborhood, Neighborhood) and neighborhood.kind == 'adjacency'):
            error_msg = f'{self._get_owner()} reads an adjacency neighbourhood, but it was given {neighborhood!r}.'
            raise ValidationError(error_msg)
        layer = cast(str | None, neighborhood._get_setting('layer'))
        self._check_layer(layer)
        size = self.size_
        indptr, indices, _ = self.adjacency_[layer]
        degrees = np.diff(indptr)
        table = np.full((size, int(degrees.max(initial=0))), size, dtype=np.intp)
        slots = np.arange(indices.size) - np.repeat(indptr[:-1], degrees)
        table[np.repeat(np.arange(size), degrees), slots] = indices
        if neighborhood._get_center():
            return np.column_stack([np.arange(size, dtype=np.intp), table])
        return table

    def _get_neighbor_pairs(self, layer: str | None = None) -> list[tuple[int, int]]:
        """Return the pairs of distinct nodes joined by an edge of a layer.

        They come in the order of its edges.
        """
        self._check_layer(layer)
        sources, targets = self.edges_[layer]
        return [
            (first, second) for first, second in zip(sources.tolist(), targets.tolist(), strict=True) if first != second
        ]
