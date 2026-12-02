"""Define the neighbourhood of a named kind, the members a law reads around one."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Mapping, Sequence
from typing import cast

import numpy as np

from ...errors import ValidationError
from ...types import IntTuple
from ._base import BaseNeighborhood

KINDS: dict[str, dict[str, object]] = {
    'radius': {'radius': 1.0, 'metric': 'euclidean', 'angle': math.pi, 'direction': None, 'center': False},
    'nearest': {'k': 5, 'center': False},
    'delaunay': {'center': False},
    'adjacency': {'center': False, 'layer': None},
    'coface': {},
    'lattice': {'offsets': None},
}
METRICS = ('euclidean', 'chebyshev', 'manhattan', 'hexagonal')
HEXAGONAL_DIRECTIONS = ((0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1))
HEXAGONAL_DIMENSIONS = 2


class Neighborhood(BaseNeighborhood):
    """A neighbourhood of a named kind, the members a law reads around a member.

    The `kind` says who counts as a neighbour, and `kind_params` holds its settings, as `metric_params` holds those of
    `metric` in scikit-learn, with a default for every setting left out. `'radius'` reads every member within a
    distance, such as the eight cells around a cell in `Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})`,
    or only those in a cone ahead of a member with an `angle` below `pi`. `'nearest'` reads the `k` closest members of a
    continuous space, and `'delaunay'` those joined by a Delaunay triangulation, whatever their distance. `'adjacency'`
    reads the nodes joined by the edges of a network, `'coface'` the cells of the next degree that contain a cell of a
    `CellComplexSpace`, and `'lattice'` the ordered lattice `offsets` a local rule reads in turn. Birds align with the
    flockmates they see, starlings follow their seven nearest neighbours, a voter copies a friend, and a river carries a
    pollutant from the cell upstream.

    Read more in the user guide, under Spaces.

    Args:
        kind:
            `'radius'`, `'nearest'`, `'delaunay'`, `'adjacency'`, `'coface'`, or `'lattice'`.

        kind_params:
            The settings of the kind, or `None` for its defaults. `'radius'` takes `radius`, the largest distance of a
            neighbour, 1.0 by default, `metric`, how a lattice measures an offset, `'euclidean'`, `'chebyshev'` (the
            largest coordinate), `'manhattan'` (the sum of the coordinates), or `'hexagonal'` (`max(|a|, |b|, |a + b|)`
            on a triangular lattice, ring by ring counterclockwise), `angle`, the half-angle of the cone in `(0, pi]`,
            `pi` by default, `direction`, the state that holds the direction of a cone, or `None` for the velocity, and
            `center`. `'nearest'` takes `k`, the number of neighbours, 5 by default, and `center`. `'delaunay'` takes
            `center`. `'adjacency'` takes `center` and `layer`, the layer of a network whose edges join the
            neighbours, or `None` for its graph. `'lattice'` takes `offsets`, which it needs. `center` says whether a
            member is its own neighbour, the first one on a lattice or a network, `False` by default.

        label:
            The name of the neighbourhood, such as `'moore'`.

    Attributes:
        offsets_:
            The offsets of a `'lattice'` neighbourhood as tuples of integers, or `None` for another kind.

    See Also:
        LatticeSpace: Holds the sites that offsets step between.
        NetworkSpace: Holds the graph and the layers whose edges an adjacency reads.
        ContinuousSpace: Holds the positions that distances run between.

    Examples:
        >>> from skcomplex.core.components.spaces import Neighborhood
        >>> Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}).prepare().kind
        'radius'
        >>> Neighborhood('lattice', {'offsets': [(-1,), (0,), (1,)]}).prepare().offsets_
        ((-1,), (0,), (1,))
    """

    def __init__(
        self,
        kind: str,
        kind_params: Mapping[str, object] | None = None,
        *,
        label: str = 'neighborhood',
    ) -> None:
        super().__init__(label)
        self.kind = kind
        self.kind_params = kind_params

    def _get_setting(self, name: str) -> object:
        """Return a setting of the kind, from `kind_params` or else its default."""
        params = self.kind_params if isinstance(self.kind_params, Mapping) else {}
        return params.get(name, KINDS[self.kind][name])

    def _get_number(self, name: str) -> float:
        """Return a numeric setting of the kind, such as `radius`, as a float."""
        return float(cast(float, self._get_setting(name)))

    def _get_center(self) -> bool:
        """Return whether a member is its own neighbour, never for a coface or a lattice."""
        return 'center' in KINDS[self.kind] and bool(self._get_setting('center'))

    def _is_cone(self) -> bool:
        """Check whether the neighbourhood is a cone, a radius with an angle below `pi`."""
        return self.kind == 'radius' and self._get_number('angle') < math.pi

    def _get_hexagonal_offsets(self) -> tuple[IntTuple, ...]:
        """Return the offsets of a triangular lattice within the radius, ring by ring.

        Each ring runs counterclockwise, starts at the radius of the ring along the second axis, and walks its six
        sides. The site itself comes first.
        """
        offsets: list[IntTuple] = [(0, 0)]
        for ring in range(1, math.floor(self._get_number('radius')) + 1):
            first, second = 0, ring
            for side in range(6):
                step_first, step_second = HEXAGONAL_DIRECTIONS[(side + 2) % 6]
                for _ in range(ring):
                    offsets.append((first, second))
                    first, second = first + step_first, second + step_second
        return tuple(offsets)

    def _is_within(self, offset: IntTuple) -> bool:
        """Check whether an offset lies within the radius under the metric."""
        steps = [abs(step) for step in offset]
        radius = self._get_number('radius')
        metric = self._get_setting('metric')
        if metric == 'chebyshev':
            return max(steps, default=0) <= radius
        if metric == 'manhattan':
            return sum(steps) <= radius
        return sum(step**2 for step in steps) <= radius**2

    def _get_radius_offsets(self, n_dim: int | None) -> tuple[IntTuple, ...] | None:
        """Return the offsets within the radius on a lattice of some dimensions.

        Args:
            n_dim:
                The number of dimensions of the lattice, or `None` when no lattice is known yet.

        Returns:
            offsets:
                The offsets in their order, or `None` without a number of dimensions, unless the hexagonal metric
                fixes it to two.

        Raises:
            ValidationError:
                The neighbourhood is a cone, or the hexagonal metric is used outside two dimensions.
        """
        hexagonal = self._get_setting('metric') == 'hexagonal'
        if hexagonal and n_dim is None:
            n_dim = HEXAGONAL_DIMENSIONS
        if n_dim is None:
            return None
        if self._is_cone():
            error_msg = f'The radius neighbourhood {self.label!r} is a cone, which a lattice cannot read. Use angle=pi.'
            raise ValidationError(error_msg)
        if hexagonal and n_dim != HEXAGONAL_DIMENSIONS:
            error_msg = f'The hexagonal neighbourhood {self.label!r} lives in two dimensions, not {n_dim}.'
            raise ValidationError(error_msg)
        if hexagonal:
            offsets = self._get_hexagonal_offsets()
        else:
            reach = range(-math.floor(self._get_number('radius')), math.floor(self._get_number('radius')) + 1)
            offsets = tuple(offset for offset in itertools.product(reach, repeat=n_dim) if self._is_within(offset))
        site = (0,) * n_dim
        others = tuple(offset for offset in offsets if offset != site)
        return (site, *others) if self._get_center() else others

    def _get_offsets(self, n_dim: int | None = None) -> tuple[IntTuple, ...] | None:
        """Return the lattice offsets of a radius or a lattice, and none for another kind.

        Args:
            n_dim:
                The number of dimensions of the lattice, or `None` when no lattice is known yet. Lattice offsets fix
                their own number.

        Returns:
            offsets:
                The offsets in the order laws read them, or `None`.
        """
        self._check()
        return self._get_radius_offsets(n_dim) if self.kind == 'radius' else self._get_lattice_offsets()

    def _join_slots(self, base: Hashable, slot: Hashable) -> Hashable:
        """Return the sum of an offset and the base offset it is read after, on a lattice.

        Args:
            base:
                The offset read first, such as `(1, 0)`.

            slot:
                The offset read after it, such as `(0, -1)`.

        Returns:
            offset:
                The sum of both, such as `(1, -1)`.
        """
        if self.kind != 'lattice':
            return super()._join_slots(base, slot)
        return tuple(int(step) for step in np.array(base, ndmin=1) + np.array(slot, ndmin=1))

    def _get_from_slots(self, slots: Sequence[Hashable]) -> BaseNeighborhood:
        """Return the lattice neighbourhood of other offsets, for lattice offsets."""
        if self.kind != 'lattice':
            return super()._get_from_slots(slots)
        offsets = tuple(tuple(int(step) for step in np.array(slot, ndmin=1)) for slot in slots)
        return Neighborhood('lattice', {'offsets': offsets})

    def _count_centers(self, n_dim: int | None = None) -> int:
        """Return the number of slots that read the member itself.

        An adjacency counts the node itself when it comes first, and another kind counts its zero offsets.
        """
        if self.kind == 'adjacency':
            return int(self._get_center())
        return super()._count_centers(n_dim)

    def _check(self) -> None:
        """Raise an error for an unknown kind or setting, or a setting of a bad value.

        Raises:
            ValidationError:
                The kind is unknown, `kind_params` is no mapping or holds a key the kind does not take, the centre is
                no boolean, or a setting of the kind has a bad value.
        """
        super()._check()
        if self.kind not in KINDS:
            error_msg = f'The kind of {self._get_owner()} is {self.kind!r}. Use one of {", ".join(KINDS)}.'
            raise ValidationError(error_msg)
        if self.kind_params is not None and not isinstance(self.kind_params, Mapping):
            error_msg = f'The kind_params of {self._get_owner()} are {self.kind_params!r}. Give a dict or None.'
            raise ValidationError(error_msg)
        unknown = sorted(set(self.kind_params or {}) - set(KINDS[self.kind]))
        if unknown:
            error_msg = (
                f'The kind_params of {self._get_owner()} hold {", ".join(map(repr, unknown))}, which the kind '
                f'{self.kind!r} does not take. It takes {", ".join(map(repr, KINDS[self.kind])) or "nothing"}.'
            )
            raise ValidationError(error_msg)
        if 'center' in KINDS[self.kind] and not isinstance(self._get_setting('center'), bool):
            error_msg = f'The center of {self._get_owner()} is {self._get_setting("center")!r}. Use True or False.'
            raise ValidationError(error_msg)
        if self.kind == 'radius':
            self._check_radius()
        if self.kind == 'nearest':
            self._check_nearest()
        if self.kind == 'lattice':
            self._check_offsets()

    def _check_radius(self) -> None:
        """Raise an error for an unknown metric, or a bad radius or half-angle.

        The radius must be positive, and the half-angle in `(0, pi]`.

        Raises:
            ValidationError:
                The metric is unknown, the radius is not positive, or the half-angle lies outside `(0, pi]`.
        """
        metric = self._get_setting('metric')
        if metric not in METRICS:
            error_msg = f'The metric of {self._get_owner()} is {metric!r}. Use one of {", ".join(METRICS)}.'
            raise ValidationError(error_msg)
        if not self._get_number('radius') > 0:
            radius = self._get_setting('radius')
            error_msg = f'The radius of {self._get_owner()} is {radius!r}. Give a positive radius.'
            raise ValidationError(error_msg)
        if not 0 < self._get_number('angle') <= math.pi:
            angle = self._get_setting('angle')
            error_msg = f'The angle of {self._get_owner()} is {angle!r}. Give a half-angle in (0, pi].'
            raise ValidationError(error_msg)

    def _check_nearest(self) -> None:
        """Raise an error for a number of neighbours that is no whole number of at least 1.

        Raises:
            ValidationError:
                `k` is no whole number of at least 1.
        """
        k = self._get_number('k')
        if int(k) != k or int(k) < 1:
            given = self._get_setting('k')
            error_msg = f'The k of {self._get_owner()} is {given!r}. Give a whole number of neighbours of at least 1.'
            raise ValidationError(error_msg)

    def _check_offsets(self) -> None:
        """Raise an error for missing offsets, or offsets of different dimensions.

        Raises:
            ValidationError:
                The offsets are missing, or two of them have different numbers of dimensions.
        """
        given = self._get_setting('offsets')
        if given is None:
            error_msg = f'{self._get_owner()} reads lattice offsets, but none were given. Give them as offsets.'
            raise ValidationError(error_msg)
        offsets = [np.atleast_1d(offset) for offset in cast(Sequence[IntTuple], given)]
        if len({len(offset) for offset in offsets}) > 1:
            error_msg = (
                f'The offsets of {self._get_owner()} have different numbers of dimensions. Give every offset the same '
                'number.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: None = None) -> None:
        """Set `offsets_`, the lattice offsets as tuples of integers.

        It is `None` for a kind other than `'lattice'`.
        """
        super()._prepare(context)
        self.offsets_ = self._get_lattice_offsets()

    def _get_lattice_offsets(self) -> tuple[IntTuple, ...] | None:
        """Return the lattice offsets as tuples of integers.

        They are `None` for a kind other than `'lattice'`.
        """
        offsets = cast(Sequence[IntTuple], self._get_setting('offsets')) if self.kind == 'lattice' else None
        return (
            None if offsets is None else tuple(tuple(int(step) for step in np.atleast_1d(offset)) for offset in offsets)
        )
