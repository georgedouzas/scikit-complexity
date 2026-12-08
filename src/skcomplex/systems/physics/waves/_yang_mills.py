"""Lattice Yang-Mills theory.

SU(2) and SU(3) link matrices are sampled by the Wilson action, pure lattice QCD for SU(3).
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Annotated, cast

import numpy as np
import numpy.typing as npt

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, CellComplexSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.runtime import TrajectoryResult
from ....core.engine.solvers import BaseSolver
from ....core.errors import AnalysisError, ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Indices, MatrixGroup, Observable, check_random_state
from ..common.fields import WilsonSamplingInteraction

COLOR = MatrixGroup('SU', 3)
ISOSPIN = MatrixGroup('SU', 2)
KINDS = ('wilson', 'polyakov', 'charge', 'gauss')
MATRIX_KINDS = ('wilson', 'polyakov')
CHARGE_DIMENSIONS = 2
LOOP_AXES = 2


class ColorLinkElement(Element):
    """Link of a lattice with an SU(3) matrix `U`.

    The matrix is the parallel transport of color along the link.

    Args:
        label:
            The label of the link or the group on the links.

        U:
            The real components of the matrix of the link, the identity by default.

        space:
            The cell complex whose edges hold one link each, or `None` for one link.

        on:
            `'edges'` for one link per edge of the space.

    Examples:
        >>> from skcomplex.systems.physics.waves import ColorLinkElement
        >>> len(ColorLinkElement('link').U)
        18
    """

    def __init__(
        self,
        label: str,
        *,
        U: Annotated[object, COLOR] = tuple(COLOR.identity),
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.U = U


class IsospinLinkElement(Element):
    """Link of a lattice with an SU(2) matrix `U`.

    The matrix is the parallel transport of isospin along the link.

    Args:
        label:
            The label of the link or the group on the links.

        U:
            The real components of the matrix of the link, the identity by default.

        space:
            The cell complex whose edges hold one link each, or `None` for one link.

        on:
            `'edges'` for one link per edge of the space.

    Examples:
        >>> from skcomplex.systems.physics.waves import IsospinLinkElement
        >>> len(IsospinLinkElement('link').U)
        8
    """

    def __init__(
        self,
        label: str,
        *,
        U: Annotated[object, ISOSPIN] = tuple(ISOSPIN.identity),
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.U = U


LINKS = {2: (IsospinLinkElement, ISOSPIN), 3: (ColorLinkElement, COLOR)}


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

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.spaces import CellComplexSpace, LatticeSpace
        >>> from skcomplex.systems.physics.waves import gauge_observables
        >>> space = CellComplexSpace(LatticeSpace((4, 4))).prepare()
        >>> gauge_observables(np.zeros(32), kind='wilson', space=space).value.tolist()
        [1.0]
        >>> from skcomplex.core.types import MatrixGroup
        >>> group = MatrixGroup('SU', 2)
        >>> identity = np.tile(group.identity, (32, 1))
        >>> gauge_observables(identity, kind='polyakov', space=space, group=group).value.tolist()
        [1.0]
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


class LatticeYangMillsSystem(BaseSystem):
    """SU(2) or SU(3) matrices on the links of a periodic lattice.

    The matrices are sampled by the Wilson action.

    The link matrices sample the Wilson action `-(beta / N) sum_p Re tr U_p` under discrete time, where `U_p` is the
    ordered product of the link matrices around the plaquette `p`, with the inverse of a link traversed against its
    orientation. Every sweep proposes `hits` Metropolis moves per link, each a product with a random matrix of the group
    near the identity, and projects the links back onto the group. SU(2) is the isospin connection of the weak force,
    and SU(3) the color connection of the strong force, so that SU(3) is pure lattice QCD. The last axis has `extent`
    sites, the inverse temperature of the lattice, along which the Polyakov loop winds. In two dimensions the plaquettes
    are independent, and the SU(2) mean plaquette at large size is `I_2(beta) / I_1(beta)`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        shape:
            The number of sites along every axis but the last.

        dimension:
            The number of axes of the lattice.

        extent:
            The number of sites along the last axis, or `None` for `shape`.

        colors:
            The degree `N` of the group SU(N), 2 or 3.

        beta:
            The inverse coupling of the Wilson action, `2 N / g^2`.

        width:
            The spread around the identity of the matrices that move a link.

        hits:
            The number of moves proposed per link and sweep.

        links:
            The initial link matrices, one `N` by `N` complex matrix per link, or `None` for matrices drawn from the
            Haar measure of the group.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial link matrices.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The number of colors is not 2 or 3, or the initial links do not hold one matrix of the group per link.

    References:
        - Satz 2022
        - Schwichtenberg 2020
        - Wilson 1974
        - Creutz 1980

    Examples:
        >>> from skcomplex.systems.physics.waves import LatticeYangMillsSystem
        >>> [element.label for element in LatticeYangMillsSystem(shape=2, dimension=2).prepare().system_.elements]
        ['links']
        >>> type(LatticeYangMillsSystem(shape=2, dimension=2, colors=3).prepare().system_.elements[0]).__name__
        'ColorLinkElement'
    """

    _horizon = np.arange(101.0)

    _topics = ('gauge', 'lattice', 'monte carlo', 'yang-mills', 'qcd', 'cell complex')

    @staticmethod
    def _get_mean_plaquette(
        space: CellComplexSpace,
        group: MatrixGroup,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the mean of `Re tr U_p / N` over the plaquettes."""
        del t
        matrices = group.get_matrices_of(np.reshape(np.asarray(values['links.U'], dtype=float), (-1, group.size)))
        plaquettes = group.get_holonomy_of(matrices, space.boundaries_, space.boundary_signs_)
        return float(np.trace(plaquettes, axis1=-2, axis2=-1).real.mean() / group.degree)

    @staticmethod
    def _get_polyakov_loop(
        space: CellComplexSpace,
        group: MatrixGroup,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the modulus of the mean of `tr P / N` over the loops along the last axis.

        The loops wind along the last axis.
        """
        del t
        links = np.reshape(np.asarray(values['links.U'], dtype=float), (-1, group.size))
        return float(gauge_observables(links, kind='polyakov', space=space, group=group).value[0])

    def __init__(
        self,
        *,
        shape: int = 6,
        dimension: int = 4,
        extent: int | None = None,
        colors: int = 2,
        beta: float = 2.3,
        width: float = 0.5,
        hits: int = 4,
        links: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.dimension = dimension
        self.extent = extent
        self.colors = colors
        self.beta = beta
        self.width = width
        self.hits = hits
        self.links = links

    @staticmethod
    def _get_yang_mills_observables(space: CellComplexSpace, group: MatrixGroup) -> list[Observable]:
        """Return the mean plaquette and the Polyakov loop of the links."""
        return [
            Observable(
                'mean_plaquette',
                function=partial(LatticeYangMillsSystem._get_mean_plaquette, space, group),
            ),
            Observable('polyakov_loop', function=partial(LatticeYangMillsSystem._get_polyakov_loop, space, group)),
        ]

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of colors is not 2 or 3, or the initial links do not fit the lattice and the group.
        """
        super()._check()
        owner = self._get_owner()
        if self.colors not in LINKS:
            error_msg = (
                f'The colors of {owner} is {self.colors!r}. The lattice gauge group is SU(2) or SU(3), so give 2 or 3.'
            )
            raise ValidationError(error_msg)
        if self.links is None:
            return
        _, group = LINKS[self.colors]
        count = self._get_space().incidences_[0].shape[0]
        matrices = np.asarray(self.links, dtype=complex)
        if matrices.shape != (count, self.colors, self.colors) or not np.allclose(
            group.get_projection_of(matrices),
            matrices,
        ):
            error_msg = (
                f'The links of {owner} are {matrices.shape[0]} matrices of the shape {matrices.shape[1:]}, but the '
                f'lattice takes {count} matrices of SU({self.colors}), one per link.'
            )
            raise ValidationError(error_msg)

    def _get_space(self) -> CellComplexSpace:
        """Return the prepared cell complex of the periodic lattice, longer along time when an extent is given."""
        shape = (self.shape,) * (self.dimension - 1) + (self.shape if self.extent is None else self.extent,)
        return CellComplexSpace(LatticeSpace(shape)).prepare()

    def _build_system(self) -> System:
        """Return SU(2) or SU(3) matrices on the links of a periodic lattice, sampled by the Wilson action."""
        element, group = LINKS[self.colors]
        space = self._get_space()
        count = space.incidences_[0].shape[0]
        if self.links is None:
            matrices = group.get_uniform_of(check_random_state(self.random_state), count)
        else:
            matrices = np.asarray(self.links, dtype=complex)
        group_links = element('links', U=group.get_components_of(matrices), space=space, on='edges')
        sampling = WilsonSamplingInteraction(
            'wilson',
            target='links',
            beta=self.beta,
            state='U',
            width=self.width,
            group=group,
            hits=self.hits,
        )
        observables = tuple(self._get_yang_mills_observables(space, group))
        return System(self.label, elements=[group_links], interactions=[sampling], observables=observables)
