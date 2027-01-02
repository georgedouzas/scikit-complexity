"""Define the abstract bases of spaces and neighbourhoods."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from ..._tags import SystemTags, Tags
from ...errors import SpaceError, ValidationError
from ...types import IntTuple
from ..base import BaseComponent

CELL_PARAMS = {
    'sites': (),
    'edges': ('layer',),
    'hyperedges': ('size',),
    'neighborhoods': (),
    'partition': ('size',),
    'pairs': ('layer',),
}
LINK_KINDS = ('edges', 'hyperedges', 'pairs')
MIN_SIZE = 2


class BaseNeighborhood(BaseComponent[None]):
    """An abstract neighbourhood, the members a law reads around a member of a space.

    A subclass says which members count as neighbours of a member, such as the eight cells around a site in
    `Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})`. It stores its arguments in `__init__`, and `prepare`
    checks them and derives what the engine reads, such as the offsets on a lattice. A space rejects a neighbourhood of
    a kind it cannot read. Its subclasses pick the cells around a tree in a forest fire, the contacts of a person in an
    epidemic, and the birds within sight of a bird in a flock.

    Read more in the user guide, under Spaces.

    Args:
        label:
            The name of the neighbourhood, such as `'moore'`.

    See Also:
        BaseSpace: Places the members whose neighbours it picks.

    Examples:
        >>> from skcomplex.components.spaces import BaseNeighborhood, Neighborhood
        >>> isinstance(Neighborhood('radius', {'radius': 1}), BaseNeighborhood)
        True
    """

    def _get_offsets(self, n_dim: int | None = None) -> tuple[IntTuple, ...] | None:
        """Return the lattice offsets of the neighbourhood, none by default.

        Args:
            n_dim:
                The number of dimensions of the lattice, or `None` when no lattice is known yet.

        Returns:
            offsets:
                The offsets in the order laws read them, or `None` for a neighbourhood that has none.
        """
        return None

    def _get_slots(self) -> tuple[Hashable, ...] | None:
        """Return the slots a rule reads before any space is known, such as offsets.

        A neighbourhood of fixed slots, such as the words of a memory set of a group, returns them in the order a rule
        reads them, and by default the slots are the offsets known without a lattice.

        Returns:
            slots:
                The slots in their order, or `None` for a neighbourhood whose slots depend on the space.
        """
        return self._get_offsets()

    def _join_slots(self, base: Hashable, slot: Hashable) -> Hashable:
        """Return the slot that reads a slot after a base slot, such as a sum of offsets.

        Args:
            base:
                The slot read first.

            slot:
                The slot read after it.

        Returns:
            joined:
                The slot that reads both in turn.

        Raises:
            SpaceError:
                The neighbourhood has no slots to join.
        """
        error_msg = f'{type(self).__name__} has no fixed slots, so its slots cannot be joined.'
        raise SpaceError(error_msg)

    def _get_from_slots(self, slots: Sequence[Hashable]) -> BaseNeighborhood:
        """Return a neighbourhood of the same kind that reads other slots.

        Args:
            slots:
                The slots of the new neighbourhood, in their order.

        Returns:
            neighborhood:
                The neighbourhood of the slots.

        Raises:
            SpaceError:
                The neighbourhood has no fixed slots.
        """
        error_msg = f'{type(self).__name__} has no fixed slots, so it cannot read other slots.'
        raise SpaceError(error_msg)

    def _get_centered(self) -> BaseNeighborhood | None:
        """Return the neighbourhood with the member itself first, or `None`.

        A memory set of a group, for example, puts the identity first. By default it is `None`, and the space decides
        where the member goes, as a lattice does with the zero offset.
        """
        return None

    def _count_centers(self, n_dim: int | None = None) -> int:
        """Return the number of slots that read the member itself, such as zero offsets.

        Args:
            n_dim:
                The number of dimensions of the lattice, or `None` when no lattice is known yet.

        Returns:
            count:
                The number of slots that read the member itself.
        """
        return sum(not any(offset) for offset in self._get_offsets(n_dim) or ())

    def _is_translated(self) -> bool:
        """Check whether the sites read move with the value each cell holds.

        They do not by default. A translated neighbourhood reads the translation table of its space,
        `_get_translation_table`, at the values of the first state a rule reads.
        """
        return False

    def _get_spaces(self) -> tuple[type, ...]:
        """Return the classes of the spaces the neighbourhood is read on, or none.

        A neighbourhood defined outside the core, such as a memory set of a group, names its spaces here. By default it
        names none, and the engine knows the spaces of the neighbourhoods of the core.
        """
        return ()


class BaseSpace(BaseComponent[None]):
    """An abstract space, where the members of a group live and who neighbours whom.

    A subclass places the members of a group and says which of them are neighbours, such as the 100 sites of
    `LatticeSpace((10, 10))`. It holds no values, only the structure the members sit on, and it gives vector values
    their length. It stores its arguments in `__init__`, and `prepare` checks them and derives its size, shape, and
    positions. A space with sites answers the private hooks the engine reads, such as `_get_neighbors` for the sites
    around a site, and a space without sites, such as a continuous box, answers none of them. Its subclasses hold the
    grid of a forest, the contact network of an epidemic, and the box of a gas.

    Read more in the user guide, under Spaces.

    Args:
        label:
            The name of the space in its system, such as `'grid'`.

    Attributes:
        size_:
            The number of sites, or `None` for a space without sites.

        n_dim_:
            The number of dimensions, the length of the vector states of members of the space.

        shape_:
            The shape of the arrays of the values of the sites, `()` for a space without sites.

        positions_:
            The position of every site, one row per site, or an empty array of `n_dim_` columns without sites.

        periodic_:
            Whether opposite sides of the space join.

        default_visual_:
            The name or class of the visual of groups on the space when neither the group nor its element sets one, or
            `None`.

    See Also:
        LatticeSpace: Places the members on a grid of sites.
        NetworkSpace: Places the members on the nodes of a graph.
        ContinuousSpace: Lets the members move to any real position.
        BaseNeighborhood: Picks the members a law reads around a member.

    Examples:
        >>> from skcomplex.components.spaces import BaseSpace, LatticeSpace
        >>> space = LatticeSpace((10, 10)).prepare()
        >>> isinstance(space, BaseSpace), space.size_
        (True, 100)
    """

    _space_tag: ClassVar[str] = ''

    fill: float = 0
    """The value read for a site outside the space, such as past the fixed edge of a lattice."""

    def _get_tags(self) -> Tags:
        """Return the tags of the space: the space tag its class declares, and no laws."""
        return Tags('space', system_tags=SystemTags(space=frozenset({self._space_tag} - {''})))

    def get_cells(self, kind: str = 'sites', **params: object) -> CellSpace:
        """Return the space of the cells of a kind, such as the edges of a network.

        An element on the cells holds one member per cell, and an interaction on them runs its laws once per cell.

        Args:
            kind:
                `'sites'`, `'edges'`, `'hyperedges'`, the name of a layer, `'neighborhoods'`, `'partition'`, or
                `'pairs'`.

            **params:
                The settings of the kind, `layer` for edges and pairs, and `size` for hyperedges and partitions.

        Returns:
            cells:
                The space of the cells, which checks when it is prepared that the space has them.

        Examples:
            >>> from skcomplex.components.spaces import LatticeSpace
            >>> LatticeSpace((4, 4)).get_cells('partition', size=2).params
            {'size': 2}
        """
        return CellSpace(self, kind=kind, params=params or None)

    def _has_edges(self) -> bool:
        """Return whether the prepared space links its sites by edges, as a network does."""
        return getattr(self, 'graphs_', None) is not None

    def _get_lacks(self) -> frozenset[str]:
        """Return the options lattices offer that the space does not.

        An example is `'image'`, and there are none by default.
        """
        return frozenset()

    def _count_parts(self, on: str, layer: str | None = None) -> int:
        """Return the number of sites of the space.

        A group on its sites has one member on each.

        Args:
            on:
                `'sites'`, `'edges'`, or `'hyperedges'`.

            layer:
                The layer of a network whose edges a group lives on, or `None` for the graph of the network.

        Returns:
            count:
                The number of parts.

        Raises:
            SpaceError:
                The space does not have the part.
        """
        if on == 'sites' and self.size_ is not None:
            return int(self.size_)
        error_msg = f'{type(self).__name__} has no {on}.'
        raise SpaceError(error_msg)

    def _has_sites(self) -> bool:
        """Check whether the space has sites joined by neighbours, as a lattice does.

        A space without sites, such as a continuous one, has none by default. A space with sites returns `True` and
        answers the hooks of its sites.
        """
        return False

    def _get_default_neighborhood(self) -> BaseNeighborhood:
        """Return the neighbourhood that `apply` reads when it is given none."""
        error_msg = f'{type(self).__name__} has no sites, so it has no neighbourhood.'
        raise SpaceError(error_msg)

    def _get_index_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site of every neighbour of every site.

        A neighbour outside the space gets `size_`.

        Args:
            neighborhood:
                The neighbourhood the space reads, such as offsets on a lattice.

        Returns:
            table:
                One row per site and one column per neighbour.
        """
        error_msg = f'{type(self).__name__} has no sites, so it has no neighbour table.'
        raise SpaceError(error_msg)

    def _get_translation_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site of `g h s` for every site, group element, and word.

        The site is `g`, the group element `h`, and the word `s` of a translated memory set.

        Args:
            neighborhood:
                The memory set translated by the value of a cell.

        Returns:
            table:
                One row per site `g`, one column per element `h`, and one layer per word `s`, with `size_` outside.
        """
        error_msg = f'{type(self).__name__} is no group space, so it reads no memory translated by a group element.'
        raise SpaceError(error_msg)

    def _get_ball(self, radius: int) -> BaseNeighborhood:
        """Return the neighbourhood of every site within a radius.

        The site itself is included.

        Args:
            radius:
                The radius.

        Returns:
            neighborhood:
                The neighbourhood.
        """
        error_msg = f'{type(self).__name__} has no sites, so it has no balls.'
        raise SpaceError(error_msg)

    def _get_neighbor_pairs(self, layer: str | None = None) -> list[tuple[int, int]]:
        """Return the pairs of distinct neighbouring sites, each pair once.

        Args:
            layer:
                The layer of a network, or `None` for the graph of the network or a space with one relation.

        Returns:
            pairs:
                The sites of every pair of neighbours.
        """
        error_msg = f'{type(self).__name__} has no sites, so it has no neighbour pairs.'
        raise SpaceError(error_msg)

    def _get_volumes(self) -> npt.NDArray[np.float64] | None:
        """Return the fraction of every cell inside the domain, or `None` for whole cells.

        Every cell is whole by default. A space whose domain cuts its cells, such as a simplex, returns the fractions.
        """
        return None

    def _get_apertures(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the open fraction of every face along every axis, empty for open faces.

        Every face is open by default.
        """
        return ()

    def _supports_operator(self, name: str) -> bool:
        """Check whether a field on the space takes an operator.

        Every space takes every operator by default.

        Args:
            name:
                The name of the operator, such as `'laplacian'`.

        Returns:
            supported:
                Whether a law may apply the operator to a field on the space.
        """
        return True

    def _get_neighbors(self, site: int, neighborhood: BaseNeighborhood | None = None) -> npt.NDArray[np.intp]:
        """Return the sites around a site inside the space.

        They come in the order of a neighbourhood or the default one.

        Args:
            site:
                The site.

            neighborhood:
                The neighbourhood to read, or `None` for the default neighbourhood of the space.

        Returns:
            sites:
                The sites around the site, without those outside the space.
        """
        reads = self._get_default_neighborhood() if neighborhood is None else neighborhood
        row = self._get_index_table(reads)[site]
        return row[row < self.size_]


class CellSpace(BaseSpace):
    """A space of the cells of another space, such as the edges of a network.

    A component whose space is a cell space lives on or runs over those cells. An element holds one member per cell,
    such as one weight per edge in `Element('links', states={'w': 1.0}, space=network.get_cells('edges'))`, and an
    interaction runs its laws once per cell and reads the members of a cell with `get_value(path, at=position)`. The
    kinds are `'sites'`, `'edges'`, `'hyperedges'`, the name of a layer of a network, `'neighborhoods'`, `'partition'`,
    and `'pairs'`. A space gives its cells with `get_cells`, which is the usual way to make one.

    Read more in the user guide, under Spaces.

    Args:
        space:
            The space the cells come from, such as a network, or `None` for the space of the system that holds the
            component.

        kind:
            The kind of the cells: `'sites'` for every site, `'edges'` for every edge, `'hyperedges'` for every
            hyperedge, the name of a layer for every edge of that layer, `'neighborhoods'` for every site with the
            sites around it, `'partition'` for every member of random groups drawn again at every step, or `'pairs'`
            for every pair of nodes that a jump may join.

        params:
            The settings of the kind, or `None` for none: `layer` for `'edges'` and `'pairs'`, and `size` for
            `'hyperedges'` and `'partition'`.

        label:
            The name of the space in its system.

    See Also:
        NetworkSpace: Places the members on the nodes of a graph, with edges and hyperedges.
        Neighborhood: Picks the members around a member, or the pairs within a radius.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.components.spaces import NetworkSpace
        >>> edges = NetworkSpace(nx.cycle_graph(5)).get_cells('edges')
        >>> edges.kind, edges.prepare().size_
        ('edges', 5)
    """

    def __init__(
        self,
        space: BaseSpace | None = None,
        *,
        kind: str = 'sites',
        params: Mapping[str, object] | None = None,
        label: str = 'space',
    ) -> None:
        super().__init__(label)
        self.space = space
        self.kind = kind
        self.params = params

    def _get_tags(self) -> Tags:
        """Return the tags of the space the cells come from."""
        return self.space.get_tags() if isinstance(self.space, BaseSpace) else super()._get_tags()

    def _get_kind(self) -> str:
        """Return the kind of the cells, `'edges'` for the name of a layer."""
        return self.kind if self.kind in CELL_PARAMS else 'edges'

    def _get_layer(self) -> str | None:
        """Return the layer of the edges, or `None` for the graph of the network."""
        if self.kind not in CELL_PARAMS:
            return self.kind
        layer = (self.params or {}).get('layer')
        return None if layer is None else str(layer)

    def _get_size(self) -> int | None:
        """Return the size of the hyperedges or of the groups of a partition, or `None`."""
        size = (self.params or {}).get('size')
        return None if size is None else int(str(size))

    def _get_on(self) -> str | None:
        """Return the part of the space that holds one member each, as `on` names it."""
        kind = self._get_kind()
        if kind == 'edges':
            return self._get_layer() or 'edges'
        return 'hyperedges' if kind == 'hyperedges' else None

    def _get_along(self) -> tuple[str | None, dict[str, object]]:
        """Return what the laws of an interaction run along, and its settings."""
        kind = self._get_kind()
        if kind == 'sites':
            return None, {}
        settings = {'layer': self._get_layer()} if kind in ('edges', 'pairs') else {'size': self._get_size()}
        if kind == 'neighborhoods':
            settings = {}
        return kind, {name: value for name, value in settings.items() if value is not None}

    def _check(self) -> None:
        """Raise an error for a kind or a setting the cells cannot take.

        Raises:
            ValidationError:
                The space is neither a space nor `None`, a setting is unknown, or a size is no whole number of at least
                two.
        """
        super()._check()
        if not isinstance(self.space, BaseSpace | None) or isinstance(self.space, CellSpace):
            error_msg = (
                f'The cells take the space they come from, not {self.space!r}. Ask a space for them, such as '
                "network.get_cells('edges')."
            )
            raise ValidationError(error_msg)
        if self.params is not None and not isinstance(self.params, Mapping):
            error_msg = f"The params of the cells are {self.params!r}. Give a dict, such as {{'size': 3}}."
            raise ValidationError(error_msg)
        kind = self._get_kind()
        unknown = sorted(set(self.params or {}) - set(CELL_PARAMS[kind]))
        if unknown:
            accepted = ', '.join(CELL_PARAMS[kind]) or 'no settings'
            error_msg = f'The cells {self.kind!r} have the unknown setting {unknown[0]!r}. They take {accepted}.'
            raise ValidationError(error_msg)
        size = (self.params or {}).get('size')
        sized = isinstance(size, int) and not isinstance(size, bool) and size >= MIN_SIZE
        if (kind == 'partition' or size is not None) and not sized:
            error_msg = (
                f'The cells {self.kind!r} have the size {size!r}. Give a whole number of 2 or more, such as '
                f"get_cells({self.kind!r}, size=3)."
            )
            raise ValidationError(error_msg)

    def _check_hyperedges(self) -> None:
        """Raise an error for laws that run on the hyperedges of a network that has none.

        A group on hyperedges may start with none, since laws add them, but laws need cells to run on.

        Raises:
            SpaceError:
                The cells are hyperedges of a network that has none.
        """
        if self._get_kind() == 'hyperedges' and not getattr(clone(self.space).prepare(), 'hyperedges_', ()):
            error_msg = (
                'The cells hyperedges need a network space with hyperedges. Give the network its hyperedges, such as '
                'NetworkSpace(graph, hyperedges=[(0, 1, 2)]).'
            )
            raise SpaceError(error_msg)

    def _get_unlinked_error(self) -> SpaceError:
        """Return the error of cells of links on a space that is no network."""
        error_msg = (
            f'The cells {self.kind!r} of a {type(self.space).__name__} need a network space, which has edges. '
            "Give the component a NetworkSpace, such as NetworkSpace(graph).get_cells('edges')."
        )
        return SpaceError(error_msg)

    def _prepare(self, context: None = None) -> None:
        """Check that the space has the cells, and set the size and the shape of the cells.

        The edges of a lattice join its neighbouring sites, so laws run on them, but no group lives on them.

        Args:
            context:
                Nothing: the cells prepare on the space they come from.

        Raises:
            SpaceError:
                The cells have no space of their own, so only their system places them, or they are edges,
                hyperedges, a layer, or pairs of a space that is no network, or a layer that the network does not
                have.
        """
        if self.space is None:
            error_msg = (
                f'The cells {self.kind!r} have no space, so they take the space of the system that holds their '
                "component. Prepare the system, or give them a space, such as network.get_cells('edges')."
            )
            raise SpaceError(error_msg)
        space = clone(self.space).prepare()
        kind = self._get_kind()
        graphs = getattr(space, 'graphs_', None)
        if kind in LINK_KINDS and graphs is None and not (kind == 'edges' and space._has_edges()):
            raise self._get_unlinked_error()
        layer = self._get_layer()
        if layer is not None and layer not in (graphs or {}):
            error_msg = (
                f'The cells name the layer {layer!r}, which the network does not have. Its layers are '
                f'{", ".join(map(repr, graphs or {})) or "none"}.'
            )
            raise SpaceError(error_msg)
        part = {None: 'sites', 'hyperedges': 'hyperedges'}.get(self._get_on(), 'edges')
        if part == 'sites':
            self.size_ = space.size_
        elif graphs is None:
            self.size_ = None
        elif part == 'hyperedges' and not getattr(space, 'hyperedges_', ()):
            self.size_ = 0
        else:
            self.size_ = space._count_parts(part, layer)
        self.n_dim_, self.periodic_ = space.n_dim_, space.periodic_
        self.shape_, self.default_visual_ = (self.size_,), space.default_visual_
        self.positions_ = space.positions_ if kind in ('sites', 'neighborhoods', 'partition') else space.positions_[:0]
