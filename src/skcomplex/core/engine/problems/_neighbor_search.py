"""Define the search of the neighbours or the pairs of members that a kernel reads."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial import Delaunay, QhullError, cKDTree

from ...components import Entry
from ...components.spaces import DelaunayNeighborhood, NearestNeighborhood, RadiusNeighborhood
from ...errors import ValidationError
from ...types import Array, Indices
from ..types import EdgesFound, Pairs
from ._base import BaseSearch
from ._run_state import RunState

ACTIVE_THRESHOLD = 0.5
METHODS = ('edge_rows', 'edges', 'metric', 'pairs', 'static')


@dataclass(frozen=True)
class _Direction:
    """A record of the value that holds the direction of the members.

    The direction is a vector, or an angle in two dimensions. It is a state, such as a heading that turns, or a
    parameter, such as the fixed heading of a sensor.

    Args:
        entry:
            The entry of the value.

        angle:
            Whether the value is a scalar angle, whose direction is `(cos, sin)`.

        is_state:
            Whether the value is a state, read from the state vector, or a parameter, read from the parameters.
    """

    entry: Entry
    angle: bool
    is_state: bool = True

    def get_vectors(self, x: Array, p: Array) -> Array:
        """Return the direction of every member as one row of components.

        Args:
            x:
                The state vector.

            p:
                The parameter vector.

        Returns:
            directions:
                One row per member.
        """
        values = self.entry.get_view(x if self.is_state else p)
        if self.angle:
            return np.column_stack([np.cos(values[:, 0]), np.sin(values[:, 0])])
        return values


class NeighborSearch(BaseSearch):
    """A search of the neighbours or the pairs of members that the laws of a kernel run over.

    The method chooses how the search finds them at every evaluation. `'static'` gives neighbours that stay the same
    during a run, such as the friends of a person on a fixed network or the eight cells around a cell, held once as the
    start of every member's list and the neighbours in turn. `'edge_rows'` reads the rows of a group with the source,
    target, and activity of every edge of a network that grows or rewires, such as the nodes a new node joined.
    `'metric'` reads the positions of the members in a continuous space and finds the members within a radius, the
    nearest few, those inside a cone of vision, or those that share a triangle of a Delaunay triangulation, such as the
    neighbours of a bird in a flock. `'edges'` gives the source and target node of every edge a law runs along, such as
    the two people of a contact that may pass on an infection, from fixed arrays or from the edge group of a network
    that rewires. `'pairs'` gives the pairs of members of two groups closer than a cutoff, such as two molecules that
    repel each other. Distances wrap around a periodic box when the space has one.

    Read more in the user guide, under Spaces.

    Args:
        method:
            How the search finds the neighbours, `'static'`, `'edge_rows'`, `'metric'`, `'edges'`, or `'pairs'`.

        indptr:
            The start of the neighbours of every member, and the number of pairs last, of `'static'`.

        indices:
            The neighbours of every member in turn, of `'static'`.

        edges:
            The edge of a network layer that joins every member to every neighbour of `'static'`, or `None` on a
            lattice.

        sources:
            The node index of the source of every edge of a fixed layer, of `'edges'`.

        targets:
            The node index of the target of every edge of a fixed layer, of `'edges'`.

        source:
            The parameter entry of the source node of every edge row, of `'edge_rows'` and of a changing layer of
            `'edges'`, or `None` for fixed edges.

        target:
            The parameter entry of the target node of every edge row, of `'edge_rows'` and of a changing layer of
            `'edges'`, or `None` for fixed edges.

        active:
            The parameter entry of the activity of every edge row, of `'edge_rows'`.

        size:
            The number of node rows, the capacity of the groups on the nodes, of `'edge_rows'`.

        directed:
            Whether the edges of `'edge_rows'` are directed, so a node reads its successors.

        center:
            Whether a node of `'edge_rows'` is its own neighbour.

        first:
            The entry of the positions of the first members, of `'pairs'`.

        second:
            The entry of the positions of the second members, of `'pairs'`.

        cutoff:
            The parameter entry of the cutoff distance of `'pairs'`, or the distance itself.

        period:
            The side of a periodic box of `'pairs'`, or `None` for an open space.

        neighbourhood:
            The radius, nearest, cone, or Delaunay neighbourhood of `'metric'`.

        positions:
            The entry of the vector position state of the members of `'metric'`, or the entries of their scalar
            positions along every axis of the space, such as `x` and `y` of walkers in a plane.

        periods:
            The sides of a periodic box of `'metric'`, or `None` for distances without minimum images.

        direction:
            The state with the direction of a cone of `'metric'`, or `None`.

    Attributes:
        pairs_:
            The neighbours of the last run: the row starts, the neighbours, and the edges of every member, or the first
            and second member of every pair or edge with no edges.

    See Also:
        NeighborhoodKernel: Reduces the values of the neighbours a search finds.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.engine.problems import RunState
        >>> from skcomplex.core.engine.problems._neighbor_search import NeighborSearch
        >>> from skcomplex.systems.physics.statistical_mechanics import LennardJonesFluidSystem
        >>> state = RunState(0.0, np.zeros(0), np.zeros(0))
        >>> search = NeighborSearch(indptr=np.array([0, 1, 2]), indices=np.array([1, 0])).prepare()
        >>> search.run(state).pairs_[1].tolist()
        [1, 0]
        >>> search = NeighborSearch('edges', sources=np.array([0, 1]), targets=np.array([1, 2])).prepare()
        >>> [ends.tolist() for ends in search.run(state).pairs_[:2]]
        [[0, 1], [1, 2]]
        >>> search = LennardJonesFluidSystem().prepare().simulate(until=0).problem.neighbourhoods[0].search
        >>> search.method, search.neighbourhood
        ('metric', RadiusNeighborhood(radius=2.5))
    """

    pairs_: EdgesFound

    def __init__(
        self,
        method: str = 'static',
        *,
        indptr: Indices | None = None,
        indices: Indices | None = None,
        edges: Indices | None = None,
        sources: Indices | None = None,
        targets: Indices | None = None,
        source: Entry | None = None,
        target: Entry | None = None,
        active: Entry | None = None,
        size: int = 0,
        directed: bool = False,
        center: bool = False,
        first: Entry | None = None,
        second: Entry | None = None,
        cutoff: Entry | float | None = None,
        period: float | None = None,
        neighbourhood: RadiusNeighborhood | NearestNeighborhood | DelaunayNeighborhood | None = None,
        positions: Entry | tuple[Entry, ...] | None = None,
        periods: tuple[float, ...] | None = None,
        direction: _Direction | None = None,
    ) -> None:
        self.method = method
        self.indptr = indptr
        self.indices = indices
        self.edges = edges
        self.sources = sources
        self.targets = targets
        self.source = source
        self.target = target
        self.active = active
        self.size = size
        self.directed = directed
        self.center = center
        self.first = first
        self.second = second
        self.cutoff = cutoff
        self.period = period
        self.neighbourhood = neighbourhood
        self.positions = positions
        self.periods = periods
        self.direction = direction

    def _check(self) -> None:
        """Raise an error for an unknown method.

        Raises:
            ValidationError:
                The method is not one of the choices.
        """
        super()._check()
        if self.method not in METHODS:
            error_msg = (
                f'The method of NeighborSearch is {self.method!r}. Choose one of {", ".join(map(repr, METHODS))}.'
            )
            raise ValidationError(error_msg)

    def _get_edge_rows(self, state: RunState) -> EdgesFound:
        """Return the neighbours of every node along the active edges."""
        assert self.source is not None and self.target is not None and self.active is not None
        q = state.p
        keep = self.active.get_view(q)[:, 0] > ACTIVE_THRESHOLD
        edges = np.flatnonzero(keep).astype(np.intp)
        sources = self.source.get_view(q)[keep, 0].astype(np.intp)
        targets = self.target.get_view(q)[keep, 0].astype(np.intp)
        readers = sources if self.directed else np.concatenate([sources, targets])
        others = targets if self.directed else np.concatenate([targets, sources])
        ids = edges if self.directed else np.concatenate([edges, edges])
        if self.center:
            own = np.arange(self.size, dtype=np.intp)
            readers, others = np.concatenate([readers, own]), np.concatenate([others, own])
            ids = np.concatenate([ids, np.full(self.size, -1, dtype=np.intp)])
        order = np.argsort(readers * self.size + others, kind='stable')
        counts = np.bincount(readers, minlength=self.size)
        indptr = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(counts)]).astype(np.intp)
        return indptr, others[order].astype(np.intp), ids[order].astype(np.intp)

    def _get_edges(self, state: RunState) -> EdgesFound:
        """Return the source and target node of every edge, with no edges."""
        assert self.sources is not None and self.targets is not None
        if self.source is None or self.target is None:
            return self.sources, self.targets, None
        p = state.p
        return self.source.get_view(p)[:, 0].astype(np.intp), self.target.get_view(p)[:, 0].astype(np.intp), None

    def _get_pair_positions(self, positions: Array) -> Array:
        """Return positions wrapped into the periodic box of the pairs when there is one."""
        return np.mod(positions, self.period) if self.period is not None else positions

    def _get_pairs(self, state: RunState) -> EdgesFound:
        """Return the first and second members of every pair within the cutoff, with no edges."""
        assert self.first is not None and self.second is not None and self.cutoff is not None
        x, p = state.x, state.p
        cutoff = self.cutoff if isinstance(self.cutoff, float) else float(self.cutoff.get_view(p)[0, 0])
        first = self._get_pair_positions(self.first.get_view(x))
        second = self._get_pair_positions(self.second.get_view(x))
        boxsize = self.period
        first_tree = cKDTree(first, boxsize=boxsize)
        if self.first == self.second:
            pairs = first_tree.query_pairs(cutoff, output_type='ndarray')
            return pairs[:, 0].astype(np.intp), pairs[:, 1].astype(np.intp), None
        matrix = first_tree.sparse_distance_matrix(cKDTree(second, boxsize=boxsize), cutoff, output_type='ndarray')
        return matrix['i'].astype(np.intp), matrix['j'].astype(np.intp), None

    @staticmethod
    def _get_nearest(tree: cKDTree, positions: Array, k: int) -> tuple[Indices, Indices]:
        """Return the pairs of every member with its `k` nearest other members."""
        size = positions.shape[0]
        k = min(k, size - 1)
        if k < 1:
            return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
        _, found = tree.query(positions, k=k + 1)
        found = np.asarray(found, dtype=np.intp).reshape(size, k + 1)
        own = found == np.arange(size)[:, None]
        own[~own.any(axis=1), -1] = True
        return np.repeat(np.arange(size, dtype=np.intp), k), found[~own].astype(np.intp)

    @staticmethod
    def _get_delaunay(positions: Array, periods: tuple[float, ...] | None) -> tuple[Indices, Indices]:
        """Return the pairs of members joined by an edge of the Delaunay triangulation.

        In a periodic box of the periods the positions are triangulated with their periodic images, and every edge joins
        the members of its two ends. Too few members, or members in a degenerate position, give every member all the
        others.
        """
        size, dimension = positions.shape
        if periods is None:
            points, owners = positions, np.arange(size, dtype=np.intp)
        else:
            grid = np.meshgrid(*([[-1.0, 0.0, 1.0]] * dimension), indexing='ij')
            shifts = np.stack(grid, axis=-1).reshape(-1, dimension) * np.asarray(periods)
            points = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, dimension)
            owners = np.tile(np.arange(size, dtype=np.intp), len(shifts))
        try:
            simplices = Delaunay(points).simplices
        except (QhullError, ValueError):
            readers, others = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
            keep = readers != others
            return readers[keep].astype(np.intp), others[keep].astype(np.intp)
        first, second = np.triu_indices(simplices.shape[1], k=1)
        starts = np.concatenate([simplices[:, first].ravel(), simplices[:, second].ravel()])
        ends = np.concatenate([simplices[:, second].ravel(), simplices[:, first].ravel()])
        readers, others = owners[starts], owners[ends]
        keep = readers != others
        pairs = np.unique(np.stack([readers[keep], others[keep]], axis=1), axis=0)
        return pairs[:, 0].astype(np.intp), pairs[:, 1].astype(np.intp)

    @staticmethod
    def _get_rows(readers: Indices, others: Indices, size: int) -> Pairs:
        """Return the row starts and the neighbours of a list of pairs.

        They are sorted by reader and then by neighbour.
        """
        order = np.lexsort((others, readers))
        counts = np.bincount(readers, minlength=size)
        indptr = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(counts)]).astype(np.intp)
        return indptr, others[order].astype(np.intp)

    @staticmethod
    def _copy_with_center(readers: Indices, others: Indices, size: int) -> tuple[Indices, Indices]:
        """Return pairs with every member paired with itself."""
        own = np.arange(size, dtype=np.intp)
        return np.concatenate([readers, own]), np.concatenate([others, own])

    def _get_inside(
        self,
        x: Array,
        q: Array,
        readers: Indices,
        others: Indices,
        cone: RadiusNeighborhood,
    ) -> npt.NDArray[np.bool_]:
        """Return whether every pair has its neighbour inside the reader's cone."""
        assert self.direction is not None
        separation = -self.get_differences(x, readers, others)
        direction = self.direction.get_vectors(x, q)[readers]
        dot = np.sum(direction * separation, axis=1)
        norms = np.sqrt(np.sum(direction * direction, axis=1)) * np.sqrt(np.sum(separation * separation, axis=1))
        return dot >= np.cos(cone.angle) * norms

    def _get_metric(self, state: RunState) -> EdgesFound:
        """Return the neighbours of every member at the current positions, with no edges."""
        x, q = state.x, state.p
        positions = self.get_wrapped(x)
        size = positions.shape[0]
        tree = cKDTree(positions, boxsize=np.asarray(self.periods) if self.periods is not None else None)
        neighbourhood = self.neighbourhood
        assert neighbourhood is not None
        if isinstance(neighbourhood, DelaunayNeighborhood):
            readers, others = self._get_delaunay(positions, self.periods)
        elif isinstance(neighbourhood, NearestNeighborhood):
            readers, others = self._get_nearest(tree, positions, neighbourhood.k)
        else:
            pairs = tree.query_pairs(neighbourhood.radius, output_type='ndarray').astype(np.intp)
            readers = np.concatenate([pairs[:, 0], pairs[:, 1]])
            others = np.concatenate([pairs[:, 1], pairs[:, 0]])
            if isinstance(neighbourhood, RadiusNeighborhood) and float(neighbourhood.angle) < math.pi:
                keep = self._get_inside(x, q, readers, others, neighbourhood)
                readers, others = readers[keep], others[keep]
        if neighbourhood.center:
            readers, others = self._copy_with_center(readers, others, size)
        return (*self._get_rows(readers, others, size), None)

    def _run(self, inputs: RunState | None) -> None:
        """Set the neighbours or the pairs of the method at a state."""
        state = self._get_state_of(inputs)
        if self.method == 'edge_rows':
            self.pairs_ = self._get_edge_rows(state)
        elif self.method == 'edges':
            self.pairs_ = self._get_edges(state)
        elif self.method == 'pairs':
            self.pairs_ = self._get_pairs(state)
        elif self.method == 'metric':
            self.pairs_ = self._get_metric(state)
        else:
            assert self.indptr is not None and self.indices is not None
            self.pairs_ = self.indptr, self.indices, self.edges

    def get_positions(self, x: Array) -> Array:
        """Return the positions of the members of `'metric'`, one row of components per member.

        Positions along every axis of the space are stacked as the columns of the rows.

        Args:
            x:
                The state vector.

        Returns:
            positions:
                One row of position components per member.
        """
        assert self.positions is not None
        if isinstance(self.positions, tuple):
            return np.column_stack([entry.get_view(x) for entry in self.positions])
        return self.positions.get_view(x)

    def get_wrapped(self, x: Array) -> Array:
        """Return the positions of the members of `'metric'`, wrapped into a periodic box.

        Args:
            x:
                The state vector.

        Returns:
            positions:
                One row of position components per member.
        """
        positions = self.get_positions(x)
        if self.periods is None:
            return positions
        periods = np.asarray(self.periods)
        wrapped = np.mod(positions, periods)
        return np.where(wrapped >= periods, wrapped - periods, wrapped)

    def get_differences(self, x: Array, readers: Indices, others: Indices) -> Array:
        """Return the displacement from every reader of `'metric'` to its neighbour.

        In a periodic box, it is the minimum image.

        Args:
            x:
                The state vector.

            readers:
                The reader of every pair.

            others:
                The neighbour of every pair.

        Returns:
            differences:
                One row of components per pair, `x_reader - x_other` wrapped.
        """
        positions = self.get_positions(x)
        difference = positions[readers] - positions[others]
        if self.periods is None:
            return difference
        periods = np.asarray(self.periods)
        return difference - periods * np.rint(difference / periods)

    def get_second_images(self, x: Array, first: Indices, second: Indices) -> Array:
        """Return the positions of the second members of `'pairs'` as seen from the first.

        They are taken at minimum image distances.

        Args:
            x:
                The state vector.

            first:
                The first member of every pair.

            second:
                The second member of every pair.

        Returns:
            positions:
                One row of second member positions per pair.
        """
        assert self.first is not None and self.second is not None
        first_positions, second_positions = self.first.get_view(x)[first], self.second.get_view(x)[second]
        if self.period is None:
            return second_positions
        difference = first_positions - second_positions
        return first_positions - (difference - self.period * np.rint(difference / self.period))
