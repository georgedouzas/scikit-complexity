"""Field realizations shared by the physics scripts.

The package holds advection by a drift, diffusion by a diffusivity, the one-particle density of kinetic theory, and the
Monte Carlo sampling of lattice gauge fields.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, cos, oo
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import divergence, exterior_derivative, laplacian, neighbors
from skcomplex.components.spaces import BaseSpace, CellComplexSpace, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction
from skcomplex.types import Array, ComplexArray, Indices, MatrixGroup, Role


class AdvectionInteraction(Interaction):
    """Advection `du/dt + divergence(a u) = source(ns)` of a state `u` of a field by a drift.

    Physics names it advection, the transport of a state by a flow or by the streaming of a phase-space density.
    The drift field is `a(ns)`. The flux of the conservation law is the drift times the state, written in conservative
    form, so the total of the state on a periodic field stays constant and, on a spectral field, the dealiasing of
    products applies to it. The drift is one expression for a field of one dimension, or one per dimension, of the
    states and constants of the field, and may read other states than the one it carries, such as the flow of a fluid
    derived from a streamfunction, or the drift of a probability density in a Fokker-Planck equation.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field whose state is carried.

        state:
            The name of the carried state of the field.

        drift:
            A function of the namespace that returns the drift, or one drift per dimension.

        source:
            A function of the namespace that returns the source, or `None` for none.

        constants:
            The model constants the drift and the source read as `s.<name>`, such as `{'beta': 1.0}`, or `None` for
            none.

    Raises:
        ValidationError:
            The state is not a name, or a function is not callable.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'u',
        drift: Callable[[SimpleNamespace], object] | None = None,
        source: Callable[[SimpleNamespace], object] | None = None,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.state = state
        self.drift = drift
        self.source = source

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, the drift is not callable, or the source is neither callable nor `None`.
        """
        super()._check()
        if not isinstance(self.state, str) or not self.state.isidentifier():
            error_msg = f'{type(self).__name__} {self.label!r} carries the state {self.state!r}, which is no name.'
            raise ValidationError(error_msg)
        if not callable(self.drift):
            error_msg = f'The drift of {self.label!r} is {self.drift!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)
        if self.source is not None and not callable(self.source):
            error_msg = f'The source of {self.label!r} is {self.source!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the divergence of the flux `a u` and the rate of the source.

        Args:
            context:
                The view of the interaction, which reads the field, the time, and the constants by path.

        """
        super()._prepare(context)
        u = context.get_value(f'{self.target}.{self.state}')
        drift = cast('Callable[[SimpleNamespace], object]', self.drift)(context)
        components = drift if isinstance(drift, FreeModuleElement | list | tuple) else [drift]
        self.laws_ = [DynamicLaw(target=u, rate=-divergence([SR(component) * u for component in components]))]
        if self.source is not None:
            self.laws_.append(DynamicLaw(target=u, rate=self.source(context)))


class DiffusivityInteraction(Interaction):
    """Diffusion `du/dt = D laplacian(u)` of a state `u` of a field by a diffusivity `D`.

    Physics names the coefficient a diffusivity, as the thermal diffusivity of heat conduction or the kinematic
    viscosity of the vorticity of a fluid. The diffusivity is uniform in space, a number or a function of the namespace
    that returns an expression of constants and time. The rate is the Laplacian of the field, which its discretization
    evaluates, so the total of the state on a periodic field stays constant and a point mass spreads as the heat kernel.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field whose state diffuses.

        state:
            The name of the state of the field that diffuses.

        coefficient:
            A function of the namespace that returns the diffusivity, or a number.

    Raises:
        ValidationError:
            The state is not a name, or the coefficient is neither callable nor a number.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'u',
        coefficient: Callable[[SimpleNamespace], object] | float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.coefficient = coefficient

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, or the coefficient is neither callable nor a number.
        """
        super()._check()
        if not isinstance(self.state, str) or not self.state.isidentifier():
            error_msg = f'{type(self).__name__} {self.label!r} diffuses the state {self.state!r}, which is no name.'
            raise ValidationError(error_msg)
        if not (callable(self.coefficient) or isinstance(self.coefficient, int | float)):
            error_msg = f'The coefficient of {self.label!r} is {self.coefficient!r}. Give a function or a number.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `D laplacian(u)` of the state, with a number `D` read as the constant `coefficient`.

        Args:
            context:
                The view of the interaction, which reads the field, the time, and the constants by path.

        """
        super()._prepare(context)
        u = context.get_value(f'{self.target}.{self.state}')
        coefficient = self.coefficient(context) if callable(self.coefficient) else context.get_value('coefficient')
        self.laws_ = [DynamicLaw(target=u, rate=coefficient * laplacian(u))]


class PhaseSpaceDensityElement(Element):
    """Value `x` of the one-particle density of kinetic theory at every point of a phase space.

    A gas is one member per position and velocity of a `PhaseSpace`, and streaming, collisions, and relaxation change
    it. The density is nonnegative.

    Args:
        label:
            The label of the density, unique among the components of its system.

        x:
            The initial density, one nonnegative value per point or one for all.

        space:
            The phase space of the points, or `None` for one point.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


HOLONOMY_MOVES = ('rotate', 'random-value')
HOLONOMY_SCHEDULES = ('colored', 'random-sequential')
COLORING_STRATEGY = 'largest_first'
MATRIX_AXES = 2


@dataclass(frozen=True)
class _HolonomyScore:
    """The objective of a matrix group state on the edges of a cell complex, a sum over the holonomies of faces.

    The function `function(holonomies, **constants)` of an array of holonomies returns one number per holonomy, a class
    function such as the real part of the trace, `group` is the matrix group of the state, and `hits` is the number of
    moves proposed per edge and sweep.
    """

    function: Callable[..., object]
    group: MatrixGroup
    hits: int = 1


class WilsonSamplingInteraction(Interaction):
    """Boltzmann weight of link variables under the local Wilson action of the plaquettes of a link.

    For link angles the action is `-beta sum_p cos(theta_p)`, where `theta_p` is the oriented sum of the link angles
    around the plaquette `p`. It is the objective of every link, which the `MetropolisSolver` of the system moves, such
    as `MetropolisSolver(moves={'links.theta': 'rotate'}, schedule='colored', width=1.5)` for U(1) or
    `moves={'links.theta': 'random-value'}` for Z_N. For the matrices of a group `SU(N)` the action is
    `-(beta / N) sum_p Re tr U_p`, where `U_p` is the path-ordered product of the link matrices around `p`, and the
    interaction sweeps the links itself: the move `'rotate'` multiplies a link by a random matrix of the group near the
    identity of spread `width`, and `'random-value'` draws a uniform matrix of the group, `hits` times per link.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group on the edges of a cell complex.

        beta:
            The inverse coupling of the Wilson action.

        state:
            The name of the state that holds the link angles or matrices.

        group:
            The matrix group of the links, or `None` for link angles.

        move:
            The move of matrix links, `'rotate'` or `'random-value'`, or a function of the matrices and the random
            generator.

        width:
            The spread of a rotation of matrix links.

        rule:
            The acceptance of the moves of matrix links, `'metropolis'` or `'glauber'`.

        schedule:
            The order of the moves of matrix links, `'colored'` or `'random-sequential'`.

        hits:
            The number of moves proposed per matrix link and sweep.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        state: str = 'theta',
        group: MatrixGroup | None = None,
        move: str | Callable[..., object] = 'rotate',
        width: float = 1.5,
        rule: str = 'metropolis',
        schedule: str = 'colored',
        hits: int = 1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.state = state
        self.group = group
        self.move = move
        self.width = width
        self.rule = rule
        self.schedule = schedule
        self.hits = hits

    def _get_score(self) -> _HolonomyScore | None:
        """Return the holonomy score of matrix links, or `None` for link angles."""
        return None if self.group is None else _HolonomyScore(self._get_trace_action, self.group, self.hits)

    def _get_action(self, namespace: SimpleNamespace) -> Expression:
        """Return the terms of the Wilson action that hold the angle of a link."""
        theta = namespace.get_value(f'{self.target}.{self.state}')
        return -namespace.get_value('beta') * neighbors(
            cos(exterior_derivative(theta)),
            neighborhood=Neighborhood('coface'),
        )

    def _get_trace_action(self, holonomies: ComplexArray, beta: float) -> Array:
        """Return the Wilson action `-(beta / N) Re tr U_p` of the plaquette holonomies."""
        degree = holonomies.shape[-1]
        return -beta / degree * np.trace(holonomies, axis1=-2, axis2=-1).real

    @staticmethod
    def _get_keywords(function: Callable[..., object], constants: Mapping[str, object]) -> dict[str, object]:
        """Return the constants that a function names."""
        try:
            names = inspect.signature(function).parameters
        except (TypeError, ValueError):
            return {}
        return {name: value for name, value in constants.items() if name in names}

    def _check(self) -> None:
        """Raise an error for options matrix links do not take.

        Raises:
            ValidationError:
                The group of matrix links is invalid, the number of hits is not positive, or the holonomy score of
                matrix links has a move, a rule, or a schedule they do not take.
        """
        super()._check()
        score = self._get_score()
        if score is not None:
            self._check_holonomy_score(score)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the action or the sweep of the links.

        Args:
            context:
                The namespace of the links, the time `t`, and the constants.
        """
        super()._prepare(context)
        links = getattr(self._get_member(context, 'target'), self.state)
        if self._get_score() is None:
            self.laws_: list[DynamicLaw | StaticLaw] = [StaticLaw(objective=self._get_action(context), over=links)]
        else:
            self.laws_ = [
                DynamicLaw(
                    target=links,
                    update=self._sample_holonomies,
                    update_params={'arrays': True, 'stochastic': True},
                    label=self.label,
                ),
            ]

    def _check_holonomy_score(self, score: _HolonomyScore) -> None:
        """Raise an error for a bad group or number of hits, or options a matrix group does not take.

        The options are a move, a rule, or a schedule.
        """
        if not isinstance(score.group, MatrixGroup):
            error_msg = f'The group of sampling {self.label!r} is a MatrixGroup, but it is {score.group!r}.'
            raise ValidationError(error_msg)
        score.group._check()
        if not isinstance(score.hits, int) or score.hits < 1:
            error_msg = (
                f'The sampling {self.label!r} proposes at least one move per edge, but it has hits={score.hits!r}.'
            )
            raise ValidationError(error_msg)
        if not callable(self.move) and self.move not in HOLONOMY_MOVES:
            error_msg = (
                f'The holonomy score of sampling {self.label!r} moves matrices of a group. Use the move '
                f'{" or ".join(map(repr, HOLONOMY_MOVES))}, or a function of the matrices and the random generator.'
            )
            raise ValidationError(error_msg)
        if self.rule == 'heat-bath':
            error_msg = f"The holonomy score of sampling {self.label!r} takes the rule 'metropolis' or 'glauber'."
            raise ValidationError(error_msg)
        if self.schedule not in HOLONOMY_SCHEDULES:
            error_msg = (
                f'The holonomy score of sampling {self.label!r} updates edges of a cell complex. Use the schedule '
                f'{" or ".join(map(repr, HOLONOMY_SCHEDULES))}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    @functools.cache
    def _get_staples(space: CellComplexSpace) -> tuple[tuple[Indices, ...], Indices, Array, Array, Array]:
        """Return the tables of the faces around every edge of a cell complex.

        They are read once per complex.

        Args:
            space:
                The prepared cell complex.

        Returns:
            classes:
                The classes of a proper coloring of the graph that joins the edges that share a face.

            edges:
                For every edge and face around it, the other edges of the face in path order after the edge.

            signs:
                The sign of the traversal of every edge of `edges`, 0 for padding.

            orientations:
                The sign of the traversal of the edge itself in every face around it.

            real:
                Whether every face around an edge is a face of the complex and not padding.
        """
        cofaces, boundaries, turns = space.cofaces_[1], space.boundaries_, space.boundary_signs_
        real = cofaces < boundaries.shape[0]
        faces = np.where(real, cofaces, 0)
        around, signs = boundaries[faces], turns[faces]
        lengths = (signs != 0).sum(axis=-1)
        position = np.argmax(around == np.arange(cofaces.shape[0])[:, None, None], axis=-1)
        orientations = np.take_along_axis(signs, position[..., None], axis=-1)[..., 0]
        steps = np.arange(max(boundaries.shape[1] - 1, 0))
        after = (position[..., None] + 1 + steps) % np.maximum(lengths, 1)[..., None]
        kept = (steps < lengths[..., None] - 1) & real[..., None]
        edges = np.where(kept, np.take_along_axis(around, after, axis=-1), 0)
        shared = (abs(space.incidences_[1]).T @ abs(space.incidences_[1])).tocoo()
        graph = nx.Graph()
        graph.add_nodes_from(range(cofaces.shape[0]))
        graph.add_edges_from(zip(shared.row.tolist(), shared.col.tolist(), strict=True))
        graph.remove_edges_from(nx.selfloop_edges(graph))
        colors = nx.greedy_color(graph, strategy=COLORING_STRATEGY)
        found = np.asarray([colors[edge] for edge in range(cofaces.shape[0])], dtype=np.intp)
        classes = tuple(np.flatnonzero(found == color) for color in range(int(found.max(initial=-1)) + 1))
        return classes, edges, np.where(kept, np.take_along_axis(signs, after, axis=-1), 0.0), orientations, real

    def _get_local_scores(
        self,
        matrices: ComplexArray,
        staples: ComplexArray,
        orientations: Array,
        real: Array,
        keywords: Mapping[str, object],
    ) -> Array:
        """Return the local objective of every edge.

        It is the score of the holonomies of its faces that start at it.
        """
        score = self._get_score()
        assert score is not None
        inverse = np.conj(np.swapaxes(matrices, -1, -2))
        oriented = np.where((orientations > 0)[..., None, None], matrices[:, None], inverse[:, None])
        values = np.asarray(score.function(oriented @ staples, **keywords), dtype=float)
        return np.where(real, values, 0.0).sum(axis=-1)

    def _propose_matrices(
        self,
        matrices: ComplexArray,
        group: MatrixGroup,
        rng: np.random.Generator,
    ) -> ComplexArray:
        """Return the proposed matrices of some edges by the move."""
        if callable(self.move):
            return np.asarray(self.move(matrices.copy(), rng), dtype=complex)
        if self.move == 'random-value':
            return group.get_uniform_of(rng, len(matrices))
        return group.get_near_identity_of(rng, self.width, len(matrices)) @ matrices

    def _accept_changes(self, changes: Array, intensity: float, rng: np.random.Generator) -> npt.NDArray[np.bool_]:
        """Return whether the rule accepts every change of an objective at the intensity."""
        exponents = np.where(changes == 0.0, 0.0, changes * np.where(changes == 0.0, 1.0, intensity))
        draws = rng.random(changes.shape)
        with np.errstate(over='ignore'):
            if self.rule == 'metropolis':
                return (exponents <= 0.0) | (draws < np.exp(-np.maximum(exponents, 0.0)))
            return draws < 1.0 / (1.0 + np.exp(exponents))

    def _sample_holonomies(
        self,
        values: Array,
        *,
        random: np.random.Generator,
        time: float,
        space: BaseSpace,
        **constants: object,
    ) -> Array:
        """Return a matrix group state on the edges of a cell complex after one sweep.

        The sweep makes moves of every edge.
        """
        score = self._get_score()
        if (
            score is None
            or not isinstance(space, CellComplexSpace)
            or values.ndim != MATRIX_AXES
            or values.shape[0] != len(space.cofaces_[1])
        ):
            error_msg = (
                f'The holonomy score of sampling {self.label!r} reads a group on the edges of a CellComplexSpace.'
            )
            raise ValidationError(error_msg)
        intensity = 1.0
        group = score.group
        matrices = group.get_matrices_of(values)
        classes, edges, signs, orientations, real = self._get_staples(space)
        keywords = self._get_keywords(score.function, constants)
        order = classes if self.schedule == 'colored' else tuple(random.permutation(values.shape[0])[:, None])
        for links in order:
            local = {
                name: (
                    value[links][:, None]
                    if isinstance(value, np.ndarray) and value.shape[:1] == values.shape[:1]
                    else value
                )
                for name, value in keywords.items()
            }
            staples = group.get_holonomy_of(matrices, edges[links], signs[links])
            current = self._get_local_scores(matrices[links], staples, orientations[links], real[links], local)
            for _ in range(score.hits):
                proposal = self._propose_matrices(matrices[links], group, random)
                proposed = self._get_local_scores(proposal, staples, orientations[links], real[links], local)
                accepted = self._accept_changes(proposed - current, intensity, random)
                matrices[links[accepted]] = proposal[accepted]
                current = np.where(accepted, proposed, current)
        return group.get_components_of(group.get_projection_of(matrices))


__all__: list[str] = [
    'AdvectionInteraction',
    'DiffusivityInteraction',
    'PhaseSpaceDensityElement',
    'WilsonSamplingInteraction',
]
