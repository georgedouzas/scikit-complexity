"""Gauge observables of lattice gauge fields.

`gauge_observables` measures Wilson and Polyakov loops of U(1) link angles and of SU(2) and SU(3) link matrices, and the
topological charge and the Gauss residual of U(1) links. The scripts of lattice gauge fields and of lattice Yang-Mills
theory share it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from skcomplex.core.components.spaces import CellComplexSpace, LatticeSpace
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.errors import AnalysisError
from skcomplex.core.types import Array, Indices, MatrixGroup

KINDS = ('wilson', 'polyakov', 'charge', 'gauss')


MATRIX_KINDS = ('wilson', 'polyakov')


CHARGE_DIMENSIONS = 2


LOOP_AXES = 2


@dataclass(frozen=True)
class GaugeObservablesResult:
    """Gauge observable of a link state at every frame.

    Args:
        values:
            The link states, with one row per frame.

        value:
            The observable of every frame.
    """

    values: Array
    value: Array


def gauge_observables(
    source: object,
    *,
    kind: str,
    space: CellComplexSpace,
    variables: str | None = None,
    extents: tuple[int, int] = (1, 1),
    charges: Sequence[float] | None = None,
    group: MatrixGroup | None = None,
) -> GaugeObservablesResult:
    """Return a gauge observable of a link state on a periodic lattice's cell complex.

    There is one value per frame.

    The kind `'wilson'` is the mean cosine of the oriented sum of the link angles around the rectangles of given extents
    in every plane. The kind `'polyakov'` is the mean cosine of the sum of the link angles along the last axis. The kind
    `'charge'` is the sum over the plaquettes of a two-dimensional lattice of the oriented sums wrapped into one period
    around 0, over `2 pi`. The kind `'gauss'` is the largest absolute value of the codifferential of an electric link
    state minus a site charge.

    An array of one dimension holds one snapshot, and an array of two dimensions one frame per row.

    With a matrix group, the link states are the real components of the link matrices, and a loop is the path-ordered
    product of the link matrices around it. The kind `'wilson'` is then the mean of `Re tr W / N` over the rectangles of
    every plane, and the kind `'polyakov'` the modulus of the mean of `tr P / N` over the loops `P` that wind once along
    the last axis, the order parameter of deconfinement. An array of two dimensions then holds one snapshot, with the
    components of every link on the last axis, and an array of three dimensions one frame per row.

    Args:
        source:
            A trajectory, or an array of link states.

        kind:
            `'wilson'`, `'polyakov'`, `'charge'`, or `'gauss'`.

        space:
            The cell complex of the links.

        variables:
            The dotted name of the state of a trajectory, or `None` for a source that is an array.

        extents:
            The sides of the rectangles of the kind `'wilson'`.

        charges:
            The charge of every site for the kind `'gauss'`, or `None` for none.

        group:
            The matrix group of the links, or `None` for link angles.

    Returns:
        result:
            The link states and the observable of every frame.

    Raises:
        AnalysisError:
            The kind is unknown, the space is not the cell complex of a periodic lattice, the charge is asked of a
            lattice that does not have two dimensions, or a kind other than a loop is asked of matrix links.
    """
    if kind not in KINDS:
        error_msg = f'gauge_observables has kind={kind!r}. Use one of {", ".join(KINDS)}.'
        raise AnalysisError(error_msg)
    place = getattr(space, 'space', None)
    if not isinstance(place, LatticeSpace) or place.boundary != 'periodic':
        error_msg = f'gauge_observables reads the cell complex of a periodic lattice, not {space!r}.'
        raise AnalysisError(error_msg)
    if group is not None and kind not in MATRIX_KINDS:
        error_msg = f'The kind {kind!r} reads link angles. Matrix links take the kind wilson or polyakov.'
        raise AnalysisError(error_msg)
    if kind == 'charge' and len(np.ravel(place.shape)) != CHARGE_DIMENSIONS:
        error_msg = f'The topological charge is defined on a two-dimensional lattice, not on {place!r}.'
        raise AnalysisError(error_msg)
    space.prepare()
    if isinstance(source, TrajectoryResult):
        values = np.asarray(source.get_values(str(variables)), dtype=float)
    else:
        values = np.asarray(source, dtype=float)
        frame = 1 if group is None else 2
        values = values[None] if values.ndim == frame else values
    if group is not None:
        if kind == 'wilson':
            return GaugeObservablesResult(values, _matrix_wilson(space, values, group, extents))
        return GaugeObservablesResult(values, _matrix_polyakov(space, values, group))
    return GaugeObservablesResult(values, _angle_observable(space, values, kind, extents, charges))


def _angle_observable(
    space: CellComplexSpace,
    values: Array,
    kind: str,
    extents: tuple[int, int],
    charges: Sequence[float] | None,
) -> Array:
    """Return the observable of a kind of link angles at every frame."""
    if kind == 'wilson':
        return _wilson(space, values, extents)
    if kind == 'polyakov':
        return _polyakov(space, values)
    if kind == 'charge':
        return np.angle(np.exp(1j * (space.incidences_[1] @ values.T).T)).sum(axis=1) / (2 * np.pi)
    divergence = -(space.incidences_[0].T @ values.T).T / space.stars_[0]
    sites = np.zeros(divergence.shape[1]) if charges is None else np.asarray(charges, dtype=float)
    return np.abs(divergence - sites).max(axis=1)


def _rectangles_of(space: CellComplexSpace, extents: tuple[int, int], first: int, second: int, sums: Array) -> Array:
    """Return the oriented sums around the rectangles of a plane.

    The frame comes first and the sites next.
    """
    shape = cast(LatticeSpace, space.space_).shape_
    faces = np.flatnonzero(np.all(space.face_planes_ == (first, second), axis=1))
    corners = np.asarray([space.hyperedges_[face][0] for face in faces], dtype=np.intp)
    flat = np.zeros((sums.shape[0], int(np.prod(shape))))
    flat[:, corners] = sums[:, faces]
    grid = flat.reshape(sums.shape[0], *shape)
    loops = np.zeros_like(grid)
    for steps in itertools.product(range(extents[0]), range(extents[1])):
        loops += np.roll(grid, (-steps[0], -steps[1]), axis=(first + 1, second + 1))
    return loops


def _get_paths(space: CellComplexSpace, moves: Sequence[tuple[int, int]]) -> tuple[Indices, Array]:
    """Return the links and signs of the path of steps along axes from every site.

    A step is forward 1 or backward -1.
    """
    place = cast(LatticeSpace, space.space_)
    sites = np.arange(place.size_).reshape(place.shape_)
    forward = np.stack([np.roll(sites, -1, axis=axis).ravel() for axis in range(place.n_dim_)])
    backward = np.stack([np.roll(sites, 1, axis=axis).ravel() for axis in range(place.n_dim_)])
    table = np.empty((place.n_dim_, place.size_), dtype=np.intp)
    table[space.link_axes_, space.edges_[None][0]] = np.arange(space.link_axes_.size)
    current = np.arange(place.size_)
    edges, signs = [], []
    for axis, direction in moves:
        if direction < 0:
            current = backward[axis, current]
        edges.append(table[axis, current])
        signs.append(np.full(place.size_, float(direction)))
        if direction > 0:
            current = forward[axis, current]
    return np.stack(edges, axis=1), np.stack(signs, axis=1)


def _get_traces(values: Array, group: MatrixGroup, edges: Indices, signs: Array) -> Array:
    """Return the trace over `N` of the path-ordered product along every path.

    There is one row per frame.
    """
    return np.stack(
        [
            np.trace(group.get_holonomy_of(group.get_matrices_of(frame), edges, signs), axis1=-2, axis2=-1)
            / group.degree
            for frame in values
        ],
    )


def _matrix_wilson(space: CellComplexSpace, values: Array, group: MatrixGroup, extents: tuple[int, int]) -> Array:
    """Return the mean of `Re tr W / N` over the rectangles of every plane."""
    rows, columns = extents
    planes = np.unique(space.face_planes_, axis=0).reshape(-1, LOOP_AXES)
    loops = []
    for first, second in planes.tolist():
        moves = [(first, 1)] * rows + [(second, 1)] * columns + [(first, -1)] * rows + [(second, -1)] * columns
        loops.append(_get_traces(values, group, *_get_paths(space, moves)).real)
    return np.concatenate(loops, axis=1).mean(axis=1)


def _matrix_polyakov(space: CellComplexSpace, values: Array, group: MatrixGroup) -> Array:
    """Return the modulus of the mean of `tr P / N` over the loops along the last axis.

    The loops wind along the last axis.
    """
    place = cast(LatticeSpace, space.space_)
    last = place.n_dim_ - 1
    traces = _get_traces(values, group, *_get_paths(space, [(last, 1)] * place.shape_[last]))
    return np.abs(traces.mean(axis=1))


def _wilson(space: CellComplexSpace, values: Array, extents: tuple[int, int]) -> Array:
    """Return the mean cosine of the rectangles of every plane."""
    sums = (space.incidences_[1] @ values.T).T
    planes = np.unique(space.face_planes_, axis=0).reshape(-1, LOOP_AXES)
    loops = [_rectangles_of(space, extents, int(first), int(second), sums) for first, second in planes]
    axes = tuple(range(1, cast(LatticeSpace, space.space_).n_dim_ + 1))
    return np.mean([np.cos(loop).mean(axis=axes) for loop in loops], axis=0)


def _polyakov(space: CellComplexSpace, values: Array) -> Array:
    """Return the mean cosine of the sums of the link angles along the last axis."""
    place = cast(LatticeSpace, space.space_)
    last = place.n_dim_ - 1
    links = np.flatnonzero(space.link_axes_ == last)
    flat = np.zeros((values.shape[0], place.size_))
    flat[:, space.edges_[None][0][links]] = values[:, links]
    grid = flat.reshape(values.shape[0], *place.shape_)
    return np.cos(grid.sum(axis=last + 1)).mean(axis=tuple(range(1, place.n_dim_)))
