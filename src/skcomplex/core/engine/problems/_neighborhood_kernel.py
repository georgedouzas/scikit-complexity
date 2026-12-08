"""Neighbourhood reduction that laws read, one value per member."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import itertools
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import cast

import networkx as nx
import numpy as np
import scipy.sparse
from sage.all__sagemath_symbolics import Expression
from scipy.sparse.csgraph import connected_components

from ...components.spaces import (
    BaseNeighborhood,
    BaseSpace,
    CellComplexSpace,
    ContinuousSpace,
    LatticeSpace,
    Neighborhood,
    NetworkSpace,
)
from ...errors import ValidationError
from ...types import Array, Indices
from ..types import Pairs
from ._base import BaseKernel
from ._compiled_element import _Variable
from ._entry import Entry
from ._expression_printer import ExpressionPrinter
from ._neighbor_search import NeighborSearch, _Direction
from ._reduction_kernel import ReductionKernel, _Read
from ._run_state import RunState

SPACES_OF: dict[str, tuple[type, ...]] = {
    'adjacency': (NetworkSpace,),
    'lattice': (LatticeSpace,),
    'radius': (ContinuousSpace, LatticeSpace),
    'nearest': (ContinuousSpace,),
    'delaunay': (ContinuousSpace,),
    'coface': (CellComplexSpace,),
}
PLANE = 2


@dataclass(frozen=True)
class _PairRead:
    """A record of how a reduction over neighbours reads a symbol for each pair.

    Args:
        read:
            The values of the symbol, one per member or one shared value.

        side:
            `'shared'` for one value, `'reader'` for the value of the member that reads the reduction, `'other'`
            for the value of the neighbour, `'edge'` for the value of the member of a group on the edges of a
            network layer that joins them, or `'pair'` for the value of the pair itself, the entry of a shaped
            parameter at the position of the pair among the pairs of every member and every other member.

        image:
            Whether the symbol is a position component of the neighbour, read by its minimum image from the reader.

        table:
            The member that every neighbour stands for, for an `'other'` read whose neighbours are rows of a table,
            such as one other member of the hyperedges around the reader, or `None` for the neighbour itself.

        position:
            The place among the other members of a set of current neighbours of the reader, for an `'other'` read of
            a reduction over neighbour hyperedges, or `None` for a reduction over single neighbours.

        axis:
            The axis of the space a scalar position read by its minimum image runs along, such as 1 for `y` in a
            plane, or `None` for a component of a vector position.

        sites:
            The member every pair reads, or the number of members for a site beyond fixed edges, for an `'other'` read
            of a lattice state with edges of its own, such as `{'u': ('fixed', 0.5)}`, or `None` for the neighbour.

        fill:
            The value of the state beyond fixed edges.
    """

    read: _Read
    side: str
    image: bool = False
    table: Indices | None = field(default=None, compare=False)
    position: int | None = None
    axis: int | None = None
    sites: Indices | None = field(default=None, compare=False)
    fill: float = 0.0


class NeighborhoodKernel(BaseKernel):
    """A kernel of a sum, mean, or other reduction over the neighbours of every member.

    Laws often read a value over the neighbours of a member, such as the number of infected neighbours of a person or
    the size of the connected component a node belongs to. The kernel computes one such value per member before the laws
    run and stores it after the parameters, so the laws read it like any other value. It counts the infected contacts of
    a person, the live neighbours of a cell, and the friends of a voter who agree.

    Read more in the user guide, under Extend the library.

    Args:
        symbol:
            The placeholder symbol that kernels read instead of the reduction.

        kind:
            One of `'sum'`, `'mean'`, `'count'`, `'max'`, `'min'`, `'normalized-mean'`, `'argmax'`, the components
            reductions `'component-label'`, `'component-size'`, `'component-largest'`, and `'component-giant'`, and the
            shortest paths reductions `'path-betweenness'` and `'path-closeness'`.

        argument:
            The value of one neighbour, or the activity of one link for a components or a shortest paths reduction, with
            nested reductions replaced by their placeholders.

        weight:
            The weight of one neighbour, 1 without one.

        entry:
            The hidden entry that holds one value per member, after the parameters in the extended parameter vector.

        group:
            The path of the group whose members read the reduction and are each other's neighbours.

        search:
            The neighbours of every member.

        reads:
            A mapping from every symbol of the argument and the weight to how it is read.

        time:
            The time symbol.

        coefficients:
            The factor of every pair of the search, such as the oriented entries of an incidence, or `None` for 1.

        hyperedge:
            The size of the hyperedges that every member forms with sets of its current neighbours, which the reduction
            runs over instead of single neighbours, or `None` for single neighbours.

    Attributes:
        paths_:
            The active links of the last shortest paths reduction with its values, which a run reuses while the links
            stay the same, or `None` before the first one.

    See Also:
        ReductionKernel: A reduction over the members of a group.
        NeighborSearch: The neighbours a reduction runs over.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> problem = BarabasiAlbertSystem(random_state=0).prepare().simulate(horizon=0).problem
        >>> kernel = problem.topology.reductions.neighbourhoods[0]
        >>> kernel.kind, kernel.group
        ('sum', 'nodes')
    """

    values_: None
    paths_: tuple[Indices, Indices, Array] | None

    def __init__(
        self,
        symbol: Expression,
        kind: str,
        argument: Expression,
        weight: Expression,
        entry: Entry,
        *,
        group: str,
        search: NeighborSearch,
        reads: dict[Expression, _PairRead],
        time: Expression,
        coefficients: Array | None = None,
        hyperedge: int | None = None,
    ) -> None:
        self.symbol = symbol
        self.kind = kind
        self.argument = argument
        self.weight = weight
        self.entry = entry
        self.group = group
        self.search = search
        self.reads = reads
        self.time = time
        self.coefficients = coefficients
        self.hyperedge = hyperedge

    def _prepare(self, context: object | None) -> None:
        """Start a run with no shortest paths reduction kept."""
        self.paths_ = None

    @functools.cached_property
    def _symbols(self) -> list[Expression]:
        """Symbols the argument and the weight read, sorted by name."""
        return sorted(self.reads, key=str)

    @functools.cached_property
    def _function(self) -> Callable[..., object]:
        """NumPy function of the argument and the weight, compiled once."""
        printer = ExpressionPrinter(time=self.time, compiled=True).prepare(self._symbols)
        return ExpressionPrinter._get_function_of(printer.apply([self.argument, self.weight]).code_)

    @property
    def symbols(self) -> list[Expression]:
        """Symbols the argument and the weight read.

        They come in the order the compiled function takes them after time.
        """
        return list(self._symbols)

    @property
    def size(self) -> int:
        """Number of members."""
        return self.entry.rows

    def _gather(self, x: Array, q: Array, readers: Indices, others: Indices, edges: Indices | None) -> list[Array]:
        """Return the values of every symbol for every pair.

        For a reduction over neighbour hyperedges, the pairs are the sets of neighbours, with one column of `others` per
        other member.
        """
        values = []
        differences: dict[int | None, Array] = {}
        for item in self._symbols:
            pair = self.reads[item]
            read = pair.read
            column = (x if read.is_state else q)[read.index]
            neighbours = others if pair.position is None else others[:, pair.position]
            if pair.side == 'shared':
                values.append(column)
            elif pair.side == 'reader':
                values.append(column[readers])
            elif pair.side == 'edge':
                values.append(column[edges])
            elif pair.side == 'pair':
                values.append(column[np.arange(others.size)])
            else:
                values.append(self._gather_other(pair, column, x, readers, neighbours, differences=differences))
        return values

    def _gather_other(
        self,
        pair: _PairRead,
        column: Array,
        x: Array,
        readers: Indices,
        neighbours: Indices,
        *,
        differences: dict[int | None, Array],
    ) -> Array:
        """Return the values of a symbol of the neighbour for every pair.

        A position is read by its minimum image from the reader, and a state with edges of its own by its own sites.
        """
        if pair.image:
            if self.search.method != 'metric':
                error_msg = f'The reduction {self.symbol} reads a periodic image, which only a metric search finds.'
                raise ValidationError(error_msg)
            if pair.position not in differences:
                differences[pair.position] = self.search.get_differences(x, readers, neighbours)
            axis = pair.read.column if pair.axis is None else pair.axis
            return column[readers] - differences[pair.position][:, axis]
        if pair.table is not None:
            return column[pair.table[neighbours]]
        if pair.sites is not None:
            return np.append(column, pair.fill)[pair.sites]
        return column[neighbours]

    def _apply(self, inputs: RunState | None) -> None:
        """Write the reduction of every member into the extended parameter vector.

        The vector is the `p` of `inputs`.
        """
        self.values_ = None
        state = self._get_state_of(inputs)
        t, x, q = state.t, state.x, state.p
        indptr, others, edges = self.search.apply(state).pairs_
        size = self.size
        if self.hyperedge is not None:
            indptr, others = self._get_neighbor_sets(indptr, others, self.hyperedge - 1)
        counts = np.diff(indptr)
        readers = np.repeat(np.arange(size, dtype=np.intp), counts)
        argument, weight = ExpressionPrinter._get_values_of(
            self._function(t, *self._gather(x, q, readers, others, edges)),
        )
        pairs = readers.size
        argument = np.broadcast_to(np.asarray(argument, dtype=float), (pairs,))
        weight = np.broadcast_to(np.asarray(weight, dtype=float), (pairs,))
        if self.kind.startswith('component-'):
            active = argument != 0
            q[self.entry.indices] = self._get_components_of(self.kind, readers[active], others[active], size)
            return
        if self.kind.startswith('path-'):
            q[self.entry.indices] = self._get_cached_paths(readers[argument != 0], others[argument != 0])
            return
        if self.coefficients is not None:
            weight = weight * self.coefficients
        q[self.entry.indices] = self._reduce_pairs(self.kind, readers, weight, argument, counts)

    @staticmethod
    def _get_neighbor_sets(indptr: Indices, others: Indices, number: int) -> tuple[Indices, Indices]:
        """Return the sets of a number of neighbours of every member in CSR form.

        The sets of a member are the combinations of its neighbours, each in increasing neighbour order. The members of
        equal neighbour counts share one table of combinations.

        Args:
            indptr:
                The row starts of the neighbours of every member.

            others:
                The neighbours of every member, in increasing order within a row.

            number:
                The number of neighbours in a set.

        Returns:
            sets:
                The row starts of the sets of every member, and one row of neighbours per set.
        """
        counts = np.diff(indptr)
        found = np.zeros(counts.size, dtype=np.intp)
        rows = [np.zeros((0, number), dtype=np.intp)]
        readers = [np.zeros(0, dtype=np.intp)]
        for count in np.unique(counts[counts >= number]):
            combinations = np.asarray(list(itertools.combinations(range(int(count)), number)), dtype=np.intp)
            members = np.flatnonzero(counts == count)
            found[members] = len(combinations)
            places = indptr[members][:, None, None] + combinations[None, :, :]
            rows.append(others[places].reshape(-1, number))
            readers.append(np.repeat(members, len(combinations)))
        order = np.argsort(np.concatenate(readers), kind='stable')
        sets = np.concatenate(rows)[order].astype(np.intp)
        return np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(found)]).astype(np.intp), sets

    def _get_cached_paths(self, readers: Indices, others: Indices) -> Array:
        """Return the shortest paths reduction of the active links.

        It is computed again only when the links changed.

        Args:
            readers:
                The first member of every active link.

            others:
                The second member of every active link.

        Returns:
            values:
                One value per member.
        """
        cached = self.paths_
        if cached is not None and np.array_equal(cached[0], readers) and np.array_equal(cached[1], others):
            return cached[2]
        values = self._get_paths_of(self.kind, readers, others, self.size)
        self.paths_ = (readers.copy(), others.copy(), values)
        return values

    @staticmethod
    def _get_paths_of(kind: str, readers: Indices, others: Indices, size: int) -> Array:
        """Return the betweenness or the closeness of every member.

        They are taken on the undirected graph of the active links.

        Args:
            kind:
                `'path-betweenness'` or `'path-closeness'`.

            readers:
                The first member of every active link.

            others:
                The second member of every active link.

            size:
                The number of members.

        Returns:
            values:
                One value per member, by NetworkX.

        Raises:
            ValidationError:
                The kind is unknown.
        """
        graph = nx.Graph()
        graph.add_nodes_from(range(size))
        graph.add_edges_from(zip(readers.tolist(), others.tolist(), strict=True))
        if kind == 'path-betweenness':
            found = nx.betweenness_centrality(graph, normalized=False)
        elif kind == 'path-closeness':
            found = nx.closeness_centrality(graph)
        else:
            error_msg = f'Unknown shortest paths reduction {kind!r}.'
            raise ValidationError(error_msg)
        return np.asarray([found[member] for member in range(size)], dtype=float)

    @staticmethod
    def _get_components_of(kind: str, readers: Indices, others: Indices, size: int) -> Array:
        """Return a giant component reduction of every member.

        The reduction is the label, the size, the largest size, or the membership of the giant component. The components
        are those of the undirected graph of the active links. The label of a component is its smallest member, and the
        giant component is the largest one, the one of the smallest label among components of equal size.

        Args:
            kind:
                One of `'component-label'`, `'component-size'`, `'component-largest'`, and `'component-giant'`.

            readers:
                The first member of every active link.

            others:
                The second member of every active link.

            size:
                The number of members.

        Returns:
            values:
                One value per member.

        Raises:
            ValidationError:
                The kind is unknown.
        """
        links = scipy.sparse.csr_array((np.ones(readers.size), (readers, others)), shape=(size, size))
        _, found = connected_components(links, directed=False)
        smallest = np.full(size, size, dtype=np.intp)
        np.minimum.at(smallest, found, np.arange(size, dtype=np.intp))
        labels = smallest[found]
        sizes = np.bincount(labels, minlength=size)[labels]
        if kind == 'component-label':
            return labels.astype(float)
        if kind == 'component-size':
            return sizes.astype(float)
        largest = sizes.max(initial=0)
        if kind == 'component-largest':
            return np.full(size, float(largest))
        if kind == 'component-giant':
            giant = labels[sizes == largest].min(initial=size)
            return (labels == giant).astype(float)
        error_msg = f'Unknown components reduction {kind!r}.'
        raise ValidationError(error_msg)

    @staticmethod
    def _reduce_pairs(kind: str, readers: Indices, weight: Array, argument: Array, counts: Indices) -> Array:
        """Return the reduction of the weighted values of the pairs of every member.

        A member without neighbours gets 0.

        Args:
            kind:
                One of `'sum'`, `'mean'`, `'count'`, `'max'`, `'min'`, `'normalized-mean'`, and `'argmax'`.

            readers:
                The member of every pair, in increasing order.

            weight:
                The weight of every pair.

            argument:
                The value of every pair.

            counts:
                The number of neighbours of every member.

        Returns:
            values:
                One value per member.

        Raises:
            ValidationError:
                The kind is unknown.
        """
        size = counts.size
        if kind == 'argmax':
            values = np.zeros(size)
            order = np.lexsort((-weight, readers))
            starts = np.cumsum(counts) - counts
            present = counts > 0
            values[present] = argument[order[starts[present]]]
            return values
        if kind in {'max', 'min'}:
            values = np.full(size, -np.inf if kind == 'max' else np.inf)
            (np.maximum if kind == 'max' else np.minimum).at(values, readers, weight * argument)
            return np.where(counts > 0, values, 0.0)
        if kind == 'count':
            return np.bincount(readers, weights=weight * (argument != 0), minlength=size).astype(float)
        total = np.bincount(readers, weights=weight * argument, minlength=size).astype(float)
        if kind == 'sum':
            return total
        if kind == 'mean':
            return np.divide(total, counts, out=np.zeros(size), where=counts > 0)
        if kind == 'normalized-mean':
            weights = np.bincount(readers, weights=weight, minlength=size).astype(float)
            return np.divide(total, weights, out=np.zeros(size), where=weights != 0)
        error_msg = f'Unknown neighbourhood reduction {kind!r}.'
        raise ValidationError(error_msg)

    @staticmethod
    def _get_network_rows(space: NetworkSpace, neighborhood: Neighborhood) -> tuple[Indices, Indices, Indices]:
        """Return the neighbours of every node of a layer in CSR form, with their edges.

        On a directed graph, the neighbours are the successors.

        Args:
            space:
                The network space.

            neighborhood:
                The graph neighbourhood of a layer, with the node itself when it is centred.

        Returns:
            rows:
                The row starts and the neighbours of every node, in node order, and the edge of the layer that joins
                every node to every neighbour, -1 for the node itself.
        """
        indptr, others, edges = space.adjacency_[cast(str | None, neighborhood._get_setting('layer'))]
        size = space.size_
        if not neighborhood._get_center():
            return indptr, others, edges
        readers = np.repeat(np.arange(size, dtype=np.intp), np.diff(indptr))
        keep = readers != others
        readers, others = NeighborSearch._copy_with_center(readers[keep], others[keep], size)
        edges = np.concatenate([edges[keep], np.full(size, -1, dtype=np.intp)])
        order = np.lexsort((others, readers))
        counts = np.bincount(readers, minlength=size)
        indptr = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(counts)]).astype(np.intp)
        return indptr, others[order].astype(np.intp), edges[order].astype(np.intp)

    @staticmethod
    def _get_lattice_rows(space: BaseSpace, neighborhood: BaseNeighborhood) -> Pairs:
        """Return the neighbours of every site of a space in CSR form.

        They come in neighbourhood order, without outside sites.

        Args:
            space:
                The prepared lattice or other space of sites.

            neighborhood:
                The neighbourhood with lattice offsets, or the memory set of a group space.

        Returns:
            rows:
                The row starts and the neighbours of every site.
        """
        table = space._get_index_table(neighborhood)
        inside = table < len(table)
        indptr = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(inside.sum(axis=1))]).astype(np.intp)
        return indptr, table[inside].astype(np.intp)

    @staticmethod
    def _get_default_neighborhood(
        space: object,
    ) -> BaseNeighborhood | None:
        """Return the neighbourhood that a reduction without one reads.

        It is a network's graph, or a lattice's or group's own.

        Args:
            space:
                The prepared space of the group.

        Returns:
            neighbourhood:
                The neighbourhood, or `None` for a space without one of its own.
        """
        if isinstance(space, BaseSpace) and space._has_sites():
            return space._get_default_neighborhood()
        return None

    @staticmethod
    def _get_position_state(states: Mapping[str, _Variable]) -> str | None:
        """Return the position state of an element type.

        It is the first vector state with the role position or site.

        Args:
            states:
                The state declarations by name.

        Returns:
            name:
                The name of the position state, or `None` without one.
        """
        return next((name for name, item in states.items() if item.is_place), None)

    @staticmethod
    def _get_axis_states(space: object, states: Mapping[str, _Variable]) -> tuple[str, ...] | None:
        """Return the scalar positions of the members on every axis, or `None`.

        A value named after an axis, such as `x` and `y` of walkers in a plane, is the position of a member along it.

        Args:
            space:
                The space of the group.

            states:
                The state declarations by name.

        Returns:
            names:
                The names of the positions in the order of the axes, or `None` when a member lacks one.
        """
        if not isinstance(space, ContinuousSpace):
            return None
        axes = tuple(space.prepare().axes_)
        placed = all(name in states and states[name].role == 'position' and not states[name].vector for name in axes)
        return axes if axes and placed else None

    @staticmethod
    def _get_cone_direction(
        cone: Neighborhood,
        states: Mapping[str, _Variable],
        n_dim: int,
        parameters: Collection[str] = (),
    ) -> str:
        """Return the value that holds the direction of a cone.

        It is the named state or parameter, such as a heading no law changes, else the derivative of the position.

        Args:
            cone:
                The radius neighbourhood whose angle is below pi.

            states:
                The state declarations of the element type of the members.

            n_dim:
                The dimension of the space.

            parameters:
                The names of the parameters of the members.

        Returns:
            name:
                The name of the direction, a vector or in two dimensions a scalar angle.

        Raises:
            ValidationError:
                The members have no such state.
        """
        given = cast(str | None, cone._get_setting('direction'))
        if given is not None:
            declaration = states.get(given)
            if given in parameters or (declaration is not None and (declaration.vector or n_dim == PLANE)):
                return given
            error_msg = (
                f'The cone reads the direction {given!r}, which is not a vector state of the members, or a '
                'scalar angle state in two dimensions.'
            )
            raise ValidationError(error_msg)
        position = NeighborhoodKernel._get_position_state(states)
        if position is None or states[position].order <= 1:
            error_msg = (
                'The cone has no direction: the position of the members has no first derivative. Give the position a '
                "rate law on `x.diff(t, 2)` or a starting velocity `x'`, or name a direction state, such as "
                "`Neighborhood('radius', {'radius': r, 'angle': angle, 'direction': 'theta'})`."
            )
            raise ValidationError(error_msg)
        return f'{position}_d1'

    @staticmethod
    def _check_rows(space: BaseSpace, rows: int) -> None:
        """Raise an error unless a group holds one member per node or site of its space.

        Args:
            space:
                The space of the group.

            rows:
                The number of members.

        Raises:
            ValidationError:
                The group does not hold one member per node or site.
        """
        size = getattr(space, 'size_', None)
        if rows != size:
            error_msg = (
                f'A reduction over the neighbours of {space!r} needs one member per node or site, {size}, but the '
                f'group has {rows} members.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_neighbor_search(
        over: BaseNeighborhood,
        space: object,
        rows: int,
        entries: Mapping[str, Entry],
        states: Mapping[str, _Variable],
        *,
        changing: Mapping[str | None, tuple[Entry, Entry, Entry]] | None = None,
    ) -> NeighborSearch:
        """Return the search of the neighbours of the members of a group in its space.

        Args:
            over:
                The neighbourhood.

            space:
                The space of the group.

            rows:
                The number of members.

            entries:
                The layout entries of the group's variables by name.

            states:
                The state declarations of the element type of the members.

            changing:
                The source, target, and activity entries of the variable edge group of every layer of a network whose
                edges change, or `None` for fixed edges.

        Returns:
            search:
                The search, static on a fixed network or a lattice, by edge rows on a changing network, and by positions
                in a continuous space.

        Raises:
            ValidationError:
                The space does not offer the neighbourhood, the group does not hold one member per node or site, or the
                members lack a position or a direction.
        """
        offered = NeighborhoodKernel._get_spaces_of(over)
        if not isinstance(space, offered):
            names = ' or '.join(item.__name__ for item in offered)
            error_msg = f'The neighbourhood {over!r} needs a {names}, but the group lives on {space!r}.'
            raise ValidationError(error_msg)
        if isinstance(over, Neighborhood) and over.kind == 'adjacency' and isinstance(space, NetworkSpace):
            layer = cast(str | None, over._get_setting('layer'))
            if changing is not None and layer in changing:
                source, target, active = changing[layer]
                directed = space.graphs_[layer].is_directed()
                return NeighborSearch(
                    'edge_rows',
                    source=source,
                    target=target,
                    active=active,
                    size=rows,
                    directed=directed,
                    center=over._get_center(),
                ).prepare()
            NeighborhoodKernel._check_rows(space, rows)
            indptr, indices, edges = NeighborhoodKernel._get_network_rows(space, over)
            return NeighborSearch(indptr=indptr, indices=indices, edges=edges).prepare()
        if isinstance(space, BaseSpace) and space._has_sites():
            NeighborhoodKernel._check_rows(space, rows)
            indptr, indices = NeighborhoodKernel._get_lattice_rows(space, over)
            return NeighborSearch(indptr=indptr, indices=indices).prepare()
        if isinstance(over, Neighborhood) and over.kind == 'radius' and over._get_setting('metric') != 'euclidean':
            error_msg = (
                f'The neighbourhood {over!r} measures {over._get_setting("metric")} distances, but a continuous space '
                'measures euclidean ones.'
            )
            raise ValidationError(error_msg)
        position = NeighborhoodKernel._get_position_state(states)
        axes = NeighborhoodKernel._get_axis_states(space, states)
        if (
            (position is None and axes is None)
            or not isinstance(space, ContinuousSpace)
            or not (isinstance(over, Neighborhood) and over.kind in ('radius', 'nearest', 'delaunay'))
        ):
            error_msg = (
                f'A reduction over {over!r} measures distances between positions, but the members have no position. '
                'Give them a value named after every axis of the space, such as `x` and `y`.'
            )
            raise ValidationError(error_msg)
        continuous = space
        positions = entries[position] if position is not None else tuple(entries[name] for name in axes or ())
        periods = continuous.extent_ if continuous.periodic_ else None
        direction = None
        if isinstance(over, Neighborhood) and over._is_cone():
            name = NeighborhoodKernel._get_cone_direction(over, states, continuous.n_dim_, set(entries) - set(states))
            angle = not states[name].vector if name in states else name in entries and entries[name].columns == 1
            direction = _Direction(entries[name], angle, name in states) if name in entries else None
            if direction is None:
                error_msg = f'The cone reads the direction {name!r}, which the members do not hold.'
                raise ValidationError(error_msg)
        return NeighborSearch(
            'metric',
            neighbourhood=over,
            positions=positions,
            periods=periods,
            direction=direction,
        ).prepare()

    @staticmethod
    def _get_spaces_of(neighborhood: BaseNeighborhood) -> tuple[type, ...]:
        """Return the classes of the spaces a neighbourhood is read on.

        A neighbourhood that names its spaces, such as one defined outside the core, gives them, and the table of the
        core gives the others.

        Args:
            neighborhood:
                The neighbourhood.

        Returns:
            spaces:
                The space classes.
        """
        named = neighborhood._get_spaces()
        if named:
            return named
        if not isinstance(neighborhood, Neighborhood):
            return ()
        return SPACES_OF[neighborhood.kind]


@dataclass(frozen=True)
class _ReductionSchedule:
    """A record of the reductions of a problem, in the order they must run.

    A reduction may read another, such as a variance that reads a mean, so the record lists every reduction over a group
    or over neighbours after those it reads, and says where their values start after the parameters. The engine runs
    them in that order before the laws at every evaluation. It orders the mean field of oscillators, the totals of a
    market, and the counts of an epidemic.

    Read more in the user guide, under Extend the library.

    Args:
        reductions:
            The compiled reductions over groups, every one after the reductions it reads.

        parameters:
            The size of the parameter vector, where the reductions start.

        neighbourhoods:
            The compiled reductions over the neighbours of every member.

        sequence:
            Every reduction of both kinds in dependency order, or empty for the reductions over groups in their order.

    See Also:
        ReductionKernel: One reduction over a group.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import KuramotoSystem
        >>> schedule = KuramotoSystem().prepare().simulate(horizon=0).problem.jacobian.reductions
        >>> [kernel.kind for kernel in schedule.reductions]
        ['count', 'sum', 'sum']
    """

    reductions: tuple[ReductionKernel, ...] = ()
    parameters: int = 0
    neighbourhoods: tuple[NeighborhoodKernel, ...] = ()
    sequence: tuple[ReductionKernel | NeighborhoodKernel, ...] = ()

    @property
    def steps(self) -> tuple[ReductionKernel | NeighborhoodKernel, ...]:
        """Every reduction in the order it is evaluated."""
        return self.sequence or (*self.reductions, *self.neighbourhoods)

    @property
    def extent(self) -> int:
        """Size of the extended parameter vector."""
        return max((item.entry.start + item.entry.size for item in self.steps), default=self.parameters)

    def extend(self, t: float, x: Array, p: Array) -> Array:
        """Return the parameter vector followed by the value of every reduction at a state.

        Args:
            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector.

        Returns:
            extended:
                The extended parameter vector.
        """
        q = np.zeros(self.extent)
        given = min(p.size, self.parameters)
        q[:given] = p[:given]
        for reduction in self.steps:
            reduction.apply(RunState(t, x, q))
        return q

    def wrap[R](
        self,
        function: Callable[[float, Array, Array], R] | None,
    ) -> Callable[[float, Array, Array], R] | None:
        """Return a function of the state and the parameters.

        The function reads the reductions at the state it receives.

        Args:
            function:
                A function `f(t, x, q)` of the extended parameter vector, or `None`.

        Returns:
            wrapped:
                The function `f(t, x, p)`, or the function itself without reductions.
        """
        if function is None or not self.steps:
            return function

        def reduced(t: float, x: Array, p: Array) -> R:
            return function(t, x, self.extend(t, x, p))

        return reduced
