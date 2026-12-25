"""
# Cellular Potts model of cell sorting

Every site of a lattice belongs to one cell, and the sites of one cell form a region. Monte Carlo moves copy the label
of a random neighbour into a random site, accepted from the change of the energy
`sum_<i,j> w_ij J(t_i, t_j) [s_i != s_j] + lambda sum_s (a_s - A)^2`: the adhesion between the kinds of the cells that
touch, and an elastic constraint on the area of every cell. When the adhesion between cells of different kinds exceeds
the mean of the adhesions within one kind, the kinds sort into patches, the differential adhesion of Steinberg as
modelled by Graner and Glazier. Nemati and de Graaf run the same model on a disordered lattice, the Voronoi
tessellation of irregular points, whose contacts are weighted by the length of the shared sides.
"""

# %%
# Sorting on a square lattice
# ---------------------------
# Forty cells of two kinds start as 5 by 8 rectangles in random order. The more cohesive kind gathers into patches.

import functools
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated, ClassVar, cast

import matplotlib.pyplot as plt
import networkx as nx
import numba
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, RR, SR, ConditionSet, Expression, oo
from sage.sets.real_set import RealSet
from scipy.spatial import Voronoi

from shared.checks import check_system, expect_error
from skcomplex import Tags
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseNeighborhood, BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Indices, Observable, Role, check_random_state

MATRIX_AXES = 2


LATTICES = ('square', 'triangular', 'disordered')


DEFAULT_ADHESION = ((1.0, 2.0), (2.0, 1.5))


RULES = ('metropolis', 'glauber')


def _is_positive(value: float) -> bool:
    """Return whether a value is above zero."""
    return bool(value > 0)


POSITIVE_VALUES = ConditionSet(RR, _is_positive)


@numba.njit(cache=True)
def _elastic_change(strength: float, target: float, total: float, step: float) -> float:  # pragma: no cover
    """Return the change of `strength * (total - target)^2` when the total grows.

    The total grows by a step.
    """
    return strength * step * (2.0 * (total - target) + step)


@numba.njit(cache=True)
def _copy_labels(
    labels: Indices,
    contacts: tuple[Indices, Indices, Array, Array],
    scores: tuple[Array, Array, Array],
    proposals: tuple[Indices, Array, Array],
    acceptance: tuple[float, bool],
) -> None:  # pragma: no cover
    """Propose label copies at the given sites and accept them in place.

    It keeps the totals of every label. Every attempt copies the label of a neighbour of a site, the neighbour at the
    fraction `picks` of its neighbours, into the site. The contacts are the neighbours of every site, their number, the
    weights of the contacts, and the volumes of the sites. The change of the objective sums the contact energies
    `contact` between labels weighted by the contacts of the site, and the change of the elastic constraints of the two
    labels, of strengths `constraints[0]` and targets `constraints[1]` on the volumes `totals[0]`, and of strengths
    `constraints[2]` and targets `constraints[3]` on the surfaces `totals[1]`. An accepted copy updates the totals of
    the two labels only. The proposals are the sites, the picks, and the uniform numbers of the acceptance, and the
    acceptance the intensity and whether the rule is the Metropolis rule.
    """
    neighbors, counts, weights, sizes = contacts
    contact, constraints, totals = scores
    sites, picks, draws = proposals
    intensity, metropolis = acceptance
    for attempt in range(sites.size):
        site = sites[attempt]
        count = counts[site]
        if count == 0:
            continue
        old = labels[site]
        new = labels[neighbors[site, min(int(picks[attempt] * count), count - 1)]]
        if old == new:
            continue
        change = 0.0
        old_surface = 0.0
        new_surface = 0.0
        for slot in range(count):
            other = labels[neighbors[site, slot]]
            weight = weights[site, slot]
            if other == new:
                new_surface -= weight
            else:
                change += weight * contact[new, other]
                new_surface += weight
            if other == old:
                old_surface += weight
            else:
                change -= weight * contact[old, other]
                old_surface -= weight
        size = sizes[site]
        change += _elastic_change(constraints[0, old], constraints[1, old], totals[0, old], -size)
        change += _elastic_change(constraints[0, new], constraints[1, new], totals[0, new], size)
        change += _elastic_change(constraints[2, old], constraints[3, old], totals[1, old], old_surface)
        change += _elastic_change(constraints[2, new], constraints[3, new], totals[1, new], new_surface)
        exponent = 0.0 if change == 0.0 else change * intensity
        if metropolis:
            accepted = exponent <= 0.0 or draws[attempt] < math.exp(-exponent)
        else:
            accepted = draws[attempt] < 1.0 / (1.0 + math.exp(min(exponent, 700.0)))
        if accepted:
            labels[site] = new
            totals[0, old] -= size
            totals[0, new] += size
            totals[1, old] += old_surface
            totals[1, new] += new_surface


class TissueSiteElement(Element):
    """Site of a lattice tissue, holding the label of the cell that covers it.

    The sites of one label form a cell of the cellular Potts model, and `CellAdhesionInteraction` moves the boundaries
    between cells by copying the label of a neighbouring site.

    Args:
        label:
            The label of the site or the lattice group.

        cell:
            The initial label of the cell that covers the site, from 0.

        space:
            The lattice or network whose sites hold one site each, or `None` for one site.

    Attributes:
        default_visual_:
            How the site is drawn by default, the `_visual` of its class.
    """

    def __init__(
        self,
        label: str,
        *,
        cell: Annotated[float | Array, NN] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.cell = cell


class RegionSamplingInteraction(Interaction):
    """Monte Carlo sampling of regions of integer labels by copies of the labels of neighbours.

    The state holds integer labels from 0 on the sites of a `LatticeSpace` or the nodes of a `NetworkSpace`, whose
    sites of one label form a region. The objective is `sum_<i,j> w_ij c(l_i, l_j) [l_i != l_j] + sum_l a_l (V_l -
    A_l)^2 + b_l (S_l - B_l)^2`, a cost of the boundaries between labelled regions and a quadratic penalty on the
    volume and the surface of every region. The first sum runs over the pairs of neighbouring sites `i` and `j` with
    the weight `w_ij` of their contact, `l_i` is the label of site `i`, `V_l` the volume of region `l`, the sum of the
    volumes of its sites, and `S_l` its surface, the sum of the weights of the contacts of its sites with sites of other
    labels. Every sweep proposes `hits` copies per site,
    each at a random site, of the label of one of its neighbours drawn at random, and accepts it from the change of the
    contact energy between regions and of the volume and surface constraints of the two regions it changes. The sampler
    keeps the volume and the surface of every region and updates them on every accepted copy. The neighbourhood is that
    of the copies and the contacts, by default the Moore neighbourhood of a square lattice, the six neighbours of a
    triangular lattice, or the edges of a network, whose edge attribute `'weight'` weighs the contact and node
    attribute `'volume'` the volume of a site. It samples the cells of a tissue, the grains of a foam, or the domains
    of a polycrystal.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of sites.

        state:
            The name of the state that holds the label of a site.

        contact:
            The function `contact(first, second, **parameters)` of two arrays of labels, which broadcast, and the
            parameters of the system that it names, which returns the cost `c` per unit of boundary between regions of
            the labels, symmetric in the labels.

        volume:
            The function `volume(labels, **parameters)` of an array of labels, which returns the strength `a_l` and the
            target `A_l` of the volume constraint of every label, or `None` for no volume constraint.

        surface:
            The function `surface(labels, **parameters)` of an array of labels, which returns the strength `b_l` and
            the target `B_l` of the surface constraint of every label, or `None` for no surface constraint.

        hits:
            The number of copies proposed per site and sweep.

        move:
            `'copy'`, the copy of the label of a neighbour, the one move of regions.

        intensity:
            The factor of the change of the score in the acceptance `exp(-intensity * change)`, positive and possibly
            infinite.

        rule:
            The acceptance, `'metropolis'` or `'glauber'`.

        neighborhood:
            The neighbours of a site, or `None` for the default neighbourhood of the space.

        cooling:
            The function of the time that multiplies one over the intensity, or `None` for a constant intensity.

    Raises:
        ValidationError:
            The move is not a copy, the rule is unknown, the contact or a given constraint is not callable, or the
            number of hits is not positive, raised by `prepare`.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str,
        contact: Callable[..., object],
        volume: Callable[..., object] | None = None,
        surface: Callable[..., object] | None = None,
        hits: int = 1,
        move: str = 'copy',
        intensity: Annotated[float, POSITIVE_VALUES] = 1.0,
        rule: str = 'metropolis',
        neighborhood: BaseNeighborhood | None = None,
        cooling: Callable[[Expression | float], object] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.contact = contact
        self.volume = volume
        self.surface = surface
        self.hits = hits
        self.move = move
        self.intensity = intensity
        self.rule = rule
        self.neighborhood = neighborhood
        self.cooling = cooling

    def _get_tags(self) -> Tags:
        """Return the tags of the update of the labels, which draws."""
        return self._get_variant_tags((UpdateLaw,), stochastic=True)

    def _get_intensity(self, namespace: SimpleNamespace) -> object:
        """Return the intensity of the acceptance before cooling."""
        return self._get_parameter_symbol('intensity', namespace)

    def _get_keywords(self, function: Callable[..., object], parameters: Mapping[str, object]) -> dict[str, object]:
        """Return the parameters that a function names."""
        try:
            names = inspect.signature(function).parameters
        except (TypeError, ValueError):
            return {}
        return {name: value for name, value in parameters.items() if name in names}

    def _check(self) -> None:
        """Raise an error for a sampling it cannot run.

        Raises:
            ValidationError:
                The move is not a copy, the rule is unknown, the contact, a given constraint, or the cooling is not
                callable, or the number of hits is not positive.
        """
        super()._check()
        if self.move != 'copy':
            error_msg = f"The region sampling {self.label!r} moves labels by the move 'copy', not {self.move!r}."
            raise ValidationError(error_msg)
        if self.rule not in RULES:
            error_msg = f"The region score of sampling {self.label!r} takes the rule 'metropolis' or 'glauber'."
            raise ValidationError(error_msg)
        if self.cooling is not None and not callable(self.cooling):
            error_msg = f'The cooling of sampling {self.label!r} must be a function of the time.'
            raise ValidationError(error_msg)
        for name, function in (('contact', self.contact), ('volume', self.volume), ('surface', self.surface)):
            if not callable(function) and (name == 'contact' or function is not None):
                error_msg = f'The {name} of region sampling {self.label!r} must be callable, but it is {function!r}.'
                raise ValidationError(error_msg)
        if not isinstance(self.hits, int) or self.hits < 1:
            error_msg = (
                f'The hits of region sampling {self.label!r} are {self.hits!r}. Give at least one copy per site.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the law that samples the labels.

        Args:
            context:
                The namespace of the target and the parameters.
        """
        super()._prepare(context)
        target = getattr(self._get_member(context, 'target'), self.state)
        self.laws_ = [
            DynamicLaw(
                target=target,
                update=self._sample_regions,
                update_params={'arrays': True, 'stochastic': True},
                label=self.label,
            ),
        ]

    @staticmethod
    @functools.cache
    def _get_contacts(space: BaseSpace, neighborhood: BaseNeighborhood | None) -> tuple[Indices, Indices, Array, Array]:
        """Return the tables of the neighbours of every site, their contacts, and volumes.

        The tables hold the weights of the contacts and the site volumes.

        A lattice site has the neighbours of the neighbourhood, or of the default neighbourhood of the lattice, with
        contacts of weight 1 and a volume of 1. A node of a network has its neighbours along the edges of the layer of
        the neighbourhood, with the edge attribute `'weight'` of the contact and the node attribute `'volume'`, both 1
        by default.

        Args:
            space:
                The prepared lattice or network.

            neighborhood:
                The neighbourhood of the contacts, or `None` for the default neighbourhood of the space.

        Returns:
            neighbors:
                The index of every neighbour of every site, the other sites first, padded with the site itself.

            counts:
                The number of neighbours of every site.

            weights:
                The weight of the contact of every site with every neighbour, 0 for padding.

            sizes:
                The volume of every site.
        """
        over = space._get_default_neighborhood() if neighborhood is None else neighborhood
        size = space.size_
        sizes = np.ones(size)
        if isinstance(space, NetworkSpace):
            layer = (
                cast(str | None, over._get_setting('layer'))
                if isinstance(over, Neighborhood) and over.kind == 'adjacency'
                else None
            )
            graph = space.graphs_[layer]
            indptr, others, edges = space.adjacency_[layer]
            rows = np.repeat(np.arange(size), np.diff(indptr))
            edge_weights = np.asarray([data.get('weight', 1.0) for *_, data in graph.edges(data=True)], dtype=float)
            nodes = space.graph.nodes(data='volume', default=1.0)
            sizes = np.asarray([volume for _, volume in nodes], dtype=float)
            table = np.full((size, int(np.diff(indptr).max(initial=0))), size, dtype=np.intp)
            slots = np.arange(others.size) - indptr[rows]
            table[rows, slots] = others
            values = np.zeros(table.shape)
            values[rows, slots] = edge_weights[edges] if edges.size else 0.0
        else:
            table = space._get_index_table(over)
            values = np.ones(table.shape)
        sites = np.arange(size)[:, None]
        valid = (table < size) & (table != sites)
        order = np.argsort(~valid, axis=1, kind='stable')
        valid = np.take_along_axis(valid, order, axis=1)
        neighbors = np.where(valid, np.take_along_axis(table, order, axis=1), sites)
        weights = np.where(valid, np.take_along_axis(values, order, axis=1), 0.0)
        return neighbors, valid.sum(axis=1).astype(np.intp), weights, sizes

    def _get_constraint(
        self,
        function: Callable[..., object] | None,
        labels: Indices,
        parameters: Mapping[str, object],
    ) -> tuple[Array, Array]:
        """Return the strength and the target of a constraint of every label.

        They are zero for no constraint.
        """
        if function is None:
            return np.zeros(labels.size), np.zeros(labels.size)
        constraint = np.asarray(function(labels, **self._get_keywords(function, parameters)), dtype=object)
        strengths = np.asarray(np.broadcast_to(np.asarray(constraint[0], dtype=np.float64), labels.shape), dtype=float)
        targets = np.asarray(np.broadcast_to(np.asarray(constraint[1], dtype=np.float64), labels.shape), dtype=float)
        return strengths, targets

    def _sample_regions(
        self,
        values: Array,
        *,
        random: np.random.Generator,
        time: float,
        space: BaseSpace,
        **parameters: object,
    ) -> Array:
        """Return a state of labels after one sweep of label copies.

        The sweep makes as many copies as `hits` times the sites.
        """
        rng = random
        if not isinstance(space, (LatticeSpace, NetworkSpace)) or values.size != space.size_:
            error_msg = f'The region score of sampling {self.label!r} reads a label per site of a lattice or a network.'
            raise ValidationError(error_msg)
        labels = np.rint(values).astype(np.intp).ravel()
        if labels.size and labels.min() < 0:
            error_msg = f'The region score of sampling {self.label!r} reads labels from 0, but got {labels.min()}.'
            raise ValidationError(error_msg)
        intensity = float(SR(self._get_intensity(SimpleNamespace(**parameters))))
        if self.cooling is not None:
            intensity /= float(SR(self.cooling(time)))
        neighbors, counts, weights, sizes = self._get_contacts(space, self.neighborhood)
        ids = np.arange(int(labels.max(initial=-1)) + 1)
        contact = self.contact(ids[:, None], ids[None, :], **self._get_keywords(self.contact, parameters))
        contact = np.ascontiguousarray(np.broadcast_to(np.asarray(contact, dtype=float), (ids.size, ids.size)))
        constraints = np.stack(
            [
                *self._get_constraint(self.volume, ids, parameters),
                *self._get_constraint(self.surface, ids, parameters),
            ],
        )
        foreign = (weights * (labels[neighbors] != labels[:, None])).sum(axis=1)
        totals = np.stack(
            [
                np.bincount(labels, weights=sizes, minlength=ids.size),
                np.bincount(labels, weights=foreign, minlength=ids.size),
            ],
        )
        attempts = self.hits * labels.size
        _copy_labels(
            labels,
            (neighbors, counts, weights, sizes),
            (contact, constraints, totals),
            (rng.integers(labels.size, size=attempts), rng.random(attempts), rng.random(attempts)),
            (intensity, self.rule == 'metropolis'),
        )
        return labels.reshape(values.shape).astype(values.dtype)


class CellAdhesionInteraction(RegionSamplingInteraction):
    """Cellular Potts sampling of a tissue, whose cells move their boundaries.

    The cells move under adhesion and area constraints.

    The energy of the Graner-Glazier model is `sum_<i,j> w_ij J(t(s_i), t(s_j)) [s_i != s_j] + lambda sum_s (a_s -
    A)^2 + mu sum_s (p_s - P)^2`, where `s_i` is the cell of site `i`, `t(s)` the kind of cell `s`, `J` the adhesion
    energy per unit contact between kinds, `w_ij` the weight of the contact of two sites, `a_s` the area of a cell, and
    `p_s` its perimeter, the weighted number of its contacts with other cells. Every sweep proposes `hits` copies per
    site of the cell of a random neighbour into a random site, accepted by the Metropolis rule at the temperature. A
    heterotypic adhesion above the mean of the homotypic ones sorts the kinds, the differential adhesion of Steinberg.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of sites.

        kinds:
            The kind of every cell, by label.

        adhesion:
            The adhesion energy per unit contact between cells of every pair of kinds, a symmetric matrix.

        temperature:
            The temperature of the copies, the amplitude of the fluctuations of the cell boundaries.

        area_strength:
            The strength `lambda` of the area constraint.

        target_area:
            The target area `A` of every cell.

        perimeter_strength:
            The strength `mu` of the perimeter constraint.

        target_perimeter:
            The target perimeter `P` of every cell.

        state:
            The name of the state that holds the cell of a site.

        rule:
            The acceptance, `'metropolis'` or `'glauber'`.

        neighborhood:
            The neighbours of a site, or `None` for the default neighbourhood of the space.

        hits:
            The number of copies proposed per site and sweep.

    Raises:
        ValidationError:
            The adhesion is not a symmetric square matrix, or a kind is not one of its rows.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        kinds: Sequence[int],
        adhesion: npt.ArrayLike,
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
        area_strength: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        target_area: Annotated[float, RealSet.closed_open(0, oo)] = 40.0,
        perimeter_strength: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        target_perimeter: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        state: str = 'cell',
        rule: str = 'metropolis',
        neighborhood: BaseNeighborhood | None = None,
        hits: int = 1,
    ) -> None:
        super().__init__(
            label,
            target=target,
            state=state,
            contact=self._get_contact,
            volume=self._get_area,
            surface=self._get_perimeter,
            hits=hits,
            move='copy',
            rule=rule,
            neighborhood=neighborhood,
        )
        self.kinds = kinds
        self.adhesion = adhesion
        self.temperature = temperature
        self.area_strength = area_strength
        self.target_area = target_area
        self.perimeter_strength = perimeter_strength
        self.target_perimeter = target_perimeter

    def _get_intensity(self, namespace: SimpleNamespace) -> object:
        """Return the intensity of the acceptance, one over the temperature."""
        return 1 / SR(self._get_parameter_symbol('temperature', namespace))

    def _get_contact(self, first: Indices, second: Indices) -> Array:
        """Return the adhesion energy per unit contact between the cells of two arrays.

        The arrays hold labels of cells.
        """
        kinds = np.asarray(self.kinds, dtype=np.intp)
        return np.asarray(self.adhesion, dtype=float)[kinds[first], kinds[second]]

    def _get_area(self, labels: Indices, area_strength: float, target_area: float) -> tuple[float, float]:
        """Return the strength and the target of the area constraint.

        They are the same for every cell.
        """
        del labels
        return area_strength, target_area

    def _get_perimeter(
        self,
        labels: Indices,
        perimeter_strength: float,
        target_perimeter: float,
    ) -> tuple[float, float]:
        """Return the strength and the target of the perimeter constraint.

        They are the same for every cell.
        """
        del labels
        return perimeter_strength, target_perimeter

    def _check(self) -> None:
        """Raise an error for an invalid adhesion or kind.

        Raises:
            ValidationError:
                The adhesion is not a symmetric square matrix, or a kind is not one of its rows.
        """
        super()._check()
        adhesion = np.asarray(self.adhesion, dtype=float)
        if (
            adhesion.ndim != MATRIX_AXES
            or adhesion.shape[0] != adhesion.shape[1]
            or not np.allclose(adhesion, adhesion.T)
        ):
            error_msg = f'The adhesion of {self.label!r} is a symmetric matrix over the kinds, but got {adhesion!r}.'
            raise ValidationError(error_msg)
        kinds = np.asarray(self.kinds)
        if kinds.ndim != 1 or (kinds.size and (kinds.min() < 0 or kinds.max() >= adhesion.shape[0])):
            error_msg = f'The kinds of {self.label!r} are rows of the adhesion, from 0 to {adhesion.shape[0] - 1}.'
            raise ValidationError(error_msg)


class CellularPottsSystem(BaseSystem):
    """The cellular Potts model of a confluent tissue sorting by differential adhesion.

    Its cells are of several kinds.

    Every site of a periodic lattice belongs to one cell, and the cells start as rectangles of `cell_shape` sites, whose
    area is the target area, with kinds in equal shares at random. Label copies sample the energy `sum_<i,j> w_ij J(t_i,
    t_j) [s_i != s_j] + lambda sum_s (a_s - A)^2 + mu sum_s (p_s - P)^2` of Nemati and de Graaf (2024), Eq. 3, extended
    to the adhesion `J` between kinds of Graner and Glazier (1992). The square lattice reads the Moore neighbourhood and
    the triangular lattice the six nearest neighbours, both with unit weights, and the disordered lattice is the
    periodic Voronoi tessellation of one jittered point per unit area, whose sites have the area of their Voronoi cell
    and touch along sides of weight `w_ij`, the length of the side over the mean length. A heterotypic adhesion above
    the mean of the homotypic ones raises the share of contacts between cells of one kind. The system has the states
    `tissue.cell`.

    Args:
        shape:
            The number of rows and columns of the lattice, or of points of the disordered lattice, multiples of the
            cell shape.

        geometry:
            `'square'`, `'triangular'`, or `'disordered'`.

        cell_shape:
            The rows and columns of the initial rectangle of every cell, whose area is the target area.

        adhesion:
            The adhesion energy per unit contact between kinds, a symmetric matrix with one row per kind.

        temperature:
            The temperature of the label copies.

        area_strength:
            The strength `lambda` of the area constraint.

        perimeter_strength:
            The strength `mu` of the perimeter constraint.

        target_perimeter:
            The target perimeter `P`, the weighted number of contacts of a cell with other cells.

        hits:
            The number of copies proposed per site and sweep.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the kinds of the cells and of the disordered lattice.

        observables:
            The observables recorded at every frame.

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
            The lattice is unknown, or the shape is not a multiple of the cell shape.

    References:
        - Nemati and de Graaf 2024, arXiv 2404.09055
        - Graner and Glazier 1992
    """

    _topics = ('cellular potts', 'tissue', 'cell sorting', 'differential adhesion', 'lattice', 'monte carlo')

    @staticmethod
    def _get_contact_pairs(space: LatticeSpace | NetworkSpace) -> tuple[Indices, Indices, Array]:
        """Return the two sites and the weight of every contact of the tissue.

        Each contact appears in both directions.
        """
        space.prepare()
        if isinstance(space, NetworkSpace):
            first, second = space.edges_[None]
            weights = np.asarray([weight for *_, weight in space.graph.edges(data='weight', default=1.0)], dtype=float)
            return np.concatenate([first, second]), np.concatenate([second, first]), np.concatenate([weights, weights])
        neighborhood = Neighborhood(
            'radius',
            {'radius': 1, 'metric': 'hexagonal' if space.geometry == 'triangular' else 'chebyshev'},
        )
        coordinates = np.indices(space.shape_).reshape(2, -1)
        sites = np.arange(space.size_)
        pairs = [
            (sites, np.ravel_multi_index(tuple(coordinates + np.asarray(offset)[:, None]), space.shape_, mode='wrap'))
            for offset in neighborhood._get_offsets(space.n_dim_) or ()
        ]
        first, second = (np.concatenate(items) for items in zip(*pairs, strict=True))
        return first, second, np.ones(first.size)

    @staticmethod
    def _get_homotypic_contacts(
        pairs: tuple[Indices, Indices, Array],
        kinds: Indices,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the share of the contact between different cells of the same kind.

        It is the share of the contact between different cells that joins cells of the same kind.
        """
        del t
        first, second, weights = pairs
        cells = np.rint(np.ravel(np.asarray(values['tissue.cell'], dtype=float))).astype(np.intp)
        boundary = cells[first] != cells[second]
        same = kinds[cells[first]] == kinds[cells[second]]
        return float((weights * boundary * same).sum() / max((weights * boundary).sum(), np.finfo(float).tiny))

    @staticmethod
    def _get_area_deviation(sizes: Array, target_area: float, t: float, values: Mapping[str, object]) -> float:
        """Return the mean absolute deviation of the cell areas from the target area.

        It is relative to the target area.
        """
        del t
        cells = np.rint(np.ravel(np.asarray(values['tissue.cell'], dtype=float))).astype(np.intp)
        areas = np.bincount(cells, weights=sizes)
        return float(np.abs(areas - target_area).mean() / target_area)

    @staticmethod
    def _get_cellular_potts_observables(system: System) -> list[Observable]:
        """Return the share of homotypic contacts and the deviation of the areas.

        The deviation is that of the areas from their target.
        """
        tissue = next(element for element in system.elements if element.label == 'tissue')
        adhesion = next(item for item in system.interactions if isinstance(item, CellAdhesionInteraction))
        space = tissue.space.prepare()
        sizes = np.ones(space.size_)
        if isinstance(space, NetworkSpace):
            sizes = np.asarray([volume for _, volume in space.graph.nodes(data='volume', default=1.0)], dtype=float)
        kinds = np.asarray(adhesion.kinds, dtype=np.intp)
        return [
            Observable(
                'homotypic_contacts',
                function=partial(
                    CellularPottsSystem._get_homotypic_contacts,
                    CellularPottsSystem._get_contact_pairs(space),
                    kinds,
                ),
            ),
            Observable(
                'area_deviation',
                function=partial(CellularPottsSystem._get_area_deviation, sizes, float(adhesion.target_area)),
            ),
        ]

    def __init__(
        self,
        *,
        shape: Sequence[int] = (40, 40),
        geometry: str = 'square',
        cell_shape: Sequence[int] = (5, 8),
        adhesion: npt.ArrayLike = DEFAULT_ADHESION,
        temperature: float = 2.0,
        area_strength: float = 1.0,
        perimeter_strength: float = 0.0,
        target_perimeter: float = 0.0,
        hits: int = 1,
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
        self.geometry = geometry
        self.cell_shape = cell_shape
        self.adhesion = adhesion
        self.temperature = temperature
        self.area_strength = area_strength
        self.perimeter_strength = perimeter_strength
        self.target_perimeter = target_perimeter
        self.hits = hits

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.geometry not in LATTICES:
            error_msg = (
                f'CellularPottsSystem {self.label!r}: the lattice of the cellular Potts model is one of '
                f'{", ".join(LATTICES)}, but got {self.geometry!r}.'
            )
            raise ValidationError(error_msg)
        rows, columns = (int(size) for size in self.shape)
        height, width = (int(size) for size in self.cell_shape)
        if rows % height or columns % width:
            error_msg = (
                f'CellularPottsSystem {self.label!r}: the shape {(rows, columns)} of the tissue is not a multiple of '
                f'the cell_shape {(height, width)}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_disordered_lattice(shape: tuple[int, int], rng: np.random.Generator) -> nx.Graph:
        """Return the periodic Voronoi tessellation of jittered points as a graph of sites.

        There is one point per unit area.

        Every node has the position `'pos'` of its point and the area `'volume'` of its Voronoi cell, and every edge
        joins two cells that share a side, with the length of the side over the mean length as its `'weight'`.
        """
        rows, columns = shape
        grid = np.stack(np.meshgrid(np.arange(columns), np.arange(rows)), axis=-1).reshape(-1, 2).astype(float)
        points = grid + rng.random(grid.shape)
        shifts = np.array([(x, y) for y in (0, -1, 1) for x in (0, -1, 1)], dtype=float) * (columns, rows)
        diagram = Voronoi((points[None] + shifts[:, None]).reshape(-1, 2))
        count = len(points)
        graph = nx.Graph()
        for node, point in enumerate(points):
            corners = diagram.vertices[diagram.regions[diagram.point_region[node]]]
            order = np.argsort(np.arctan2(*(corners - point).T[::-1]))
            x, y = corners[order].T
            area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            graph.add_node(node, pos=tuple(point), volume=area)
        for (first, second), corners in zip(diagram.ridge_points, diagram.ridge_vertices, strict=True):
            if min(first, second) < count:
                length = float(np.linalg.norm(np.subtract(*diagram.vertices[corners])))
                graph.add_edge(int(first % count), int(second % count), length=length)
        mean = np.mean([length for *_, length in graph.edges(data='length')])
        for *_, data in graph.edges(data=True):
            data['weight'] = data.pop('length') / mean
        return graph

    def _build_system(self) -> System:
        """Return the system of the cellular Potts model of a confluent tissue."""
        rows, columns = (int(size) for size in self.shape)
        height, width = (int(size) for size in self.cell_shape)
        rng = check_random_state(self.random_state)
        count = (rows // height) * (columns // width)
        kinds = np.asarray(self.adhesion, dtype=float).shape[0]
        kind_of = tuple(int(kind) for kind in rng.permutation(np.arange(count) % kinds))
        if self.geometry == 'disordered':
            graph = self._get_disordered_lattice((rows, columns), rng)
            x, y = np.asarray([point for _, point in graph.nodes(data='pos')]).T
            space: LatticeSpace | NetworkSpace = NetworkSpace(graph)
        else:
            y, x = np.indices((rows, columns)).reshape(2, -1).astype(float)
            space = LatticeSpace((rows, columns), geometry=self.geometry)
        cells = (y // height).astype(int) * (columns // width) + (x // width).astype(int)
        tissue = TissueSiteElement('tissue', cell=cells.astype(float), space=space)
        sampling = CellAdhesionInteraction(
            'adhesion',
            target='tissue',
            kinds=kind_of,
            adhesion=self.adhesion,
            temperature=self.temperature,
            area_strength=self.area_strength,
            target_area=float(height * width),
            perimeter_strength=self.perimeter_strength,
            target_perimeter=self.target_perimeter,
            hits=self.hits,
        )
        system = System(self.label, elements=[tissue], interactions=[sampling])
        return system.set_params(observables=tuple(CellularPottsSystem._get_cellular_potts_observables(system)))


SYSTEM = 'cellular_potts'
SHAPE = (40, 40)

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=30)
system = CellularPottsSystem(shape=SHAPE, random_state=0)
series = system.prepare().simulate(horizon=3000, observers=[observer])
kinds = np.asarray(system.system_.interactions[0].kinds)
cells = np.rint(series.get_values('tissue.cell')).astype(int).reshape(-1, *SHAPE)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, frame, title in ((axes[0], cells[0], 'start'), (axes[1], cells[-1], 'after 3000 sweeps')):
    ax.imshow(kinds[frame], cmap='coolwarm', interpolation='nearest')
    boundary = (frame != np.roll(frame, 1, axis=0)) | (frame != np.roll(frame, 1, axis=1))
    ax.imshow(np.ma.masked_where(~boundary, boundary), cmap='gray_r', interpolation='nearest', alpha=0.6)
    ax.set_title(title)
    ax.set_axis_off()
plt.show()

# %%
# Homotypic contacts and areas
# ----------------------------
# The share of the contact between different cells that joins cells of one kind grows with sorting, while the areas
# stay near the target of 40 sites. With equal adhesions the kinds stay mixed.

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(series.get_values('homotypic_contacts'), label='differential adhesion')
mixed = (
    CellularPottsSystem(shape=SHAPE, adhesion=((1.5, 1.5), (1.5, 1.5)), random_state=0).prepare().simulate(horizon=3000)
)
ax.plot(mixed.get_values('homotypic_contacts'), label='equal adhesion')
ax.set_xlabel('sweep')
ax.set_ylabel('share of homotypic contacts')
deviation = series.get_values('area_deviation')[100:].mean()
ax.set_title(f'Mean relative deviation of the areas from 40 sites: {deviation:.3f}')
ax.legend()
plt.show()

# %%
# Sorting on a disordered lattice
# -------------------------------
# On the Voronoi lattice the sites have their own areas and contacts, so the cell boundaries carry no preferred
# direction of the square lattice.

system = CellularPottsSystem(shape=SHAPE, geometry='disordered', random_state=0)
series = system.prepare().simulate(horizon=3000)
space = system.system_.elements[0].space
kinds = np.asarray(system.system_.interactions[0].kinds)
final = np.rint(series.get_values('tissue.cell')[-1]).astype(int).ravel()
x, y = space.positions_.T

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].scatter(x, y, c=kinds[final], cmap='coolwarm', s=6)
axes[0].set_aspect('equal')
axes[0].set_axis_off()
axes[0].set_title('kinds after 3000 sweeps')
axes[1].plot(series.get_values('homotypic_contacts'))
axes[1].set_xlabel('sweep')
axes[1].set_ylabel('share of homotypic contacts')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the area constraint holds the areas near the target on every
# lattice, differential adhesion sorts the kinds while equal adhesion does not, and the region sampling keeps its
# volume, surface, and contact energies and rejects what it cannot run.

_SHAPE = (30, 32)
_SIDE = 12
_TARGET = 30.0


def _series(lattice, until, **parameters):
    """Return the trajectory of a cellular Potts tissue on a lattice."""
    return (
        CellularPottsSystem(shape=_SHAPE, geometry=lattice, **parameters, random_state=0)
        .prepare()
        .simulate(horizon=until)
    )


def _area(labels):
    """Return a volume constraint of strength 1 and target 40."""
    del labels
    return 1.0, 40.0


def _unit_contact(first, second):
    """Return a contact energy of 1 between any two labels."""
    return np.ones(np.broadcast(first, second).shape)


def _region_volume(labels):
    """Return a volume constraint of strength 1 and target `_TARGET` for every label but the medium 0."""
    return np.where(labels == 0, 0.0, 1.0), np.full(labels.shape, _TARGET)


def _run(space, regions, score, *, until=200, intensity=1.0, neighborhood=None, seed=0):
    """Return the recorded labels of a sampling of regions on a space, scored by a dict of the score keywords."""
    copies = RegionSamplingInteraction(
        'copies',
        target='sites',
        state='cell',
        **score,
        move='copy',
        intensity=intensity,
        neighborhood=neighborhood,
    )
    sites = Element('sites', values={'cell': regions}, space=space)
    built = System(elements=[sites], interactions=[copies], random_state=seed).prepare()
    values = built.simulate(horizon=until).get_values('sites.cell')
    return np.rint(values.reshape(values.shape[0], -1)).astype(int)


def _energy(labels, table, contact, volume):
    """Return the objective of a region score recomputed from the labels, over a table of neighbours."""
    first, second = np.repeat(np.arange(labels.size), table.shape[1]), table.ravel()
    differ = labels[first] != labels[second]
    pairs = 0.5 * (contact(labels[first], labels[second]) * differ).sum()
    ids = np.arange(labels.max() + 1)
    strengths, targets = volume(ids)
    return pairs + (strengths * (np.bincount(labels, minlength=ids.size) - targets) ** 2).sum()


def _single_region():
    """Return a lattice of medium with one square region of 9 sites."""
    regions = np.zeros((_SIDE, _SIDE))
    regions[4:7, 4:7] = 1
    return regions


def _kind_contact(first, second):
    """Return a contact energy of 1 between different labels and 0 between equal ones."""
    return np.where(np.asarray(first) == np.asarray(second), 0.0, 1.0)


def _zero_contact(first, second):
    """Return no contact energy between any two labels."""
    return np.zeros(np.broadcast(first, second).shape)


def _surface(labels):
    """Return a surface constraint of strength 1 and target 40 for every label but the medium 0."""
    return np.where(labels == 0, 0.0, 1.0), np.full(labels.shape, 40.0)


def _moore_table(space):
    """Return the table of the neighbours within one site, diagonals included, of a prepared lattice."""
    return space._get_index_table(Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}))


check_system(CellularPottsSystem(shape=SHAPE, random_state=0))

for lattice in ('square', 'triangular', 'disordered'):
    run = _series(lattice, 200)
    labels = np.rint(run.get_values('tissue.cell')[-1]).astype(int).ravel()
    assert np.unique(labels).size == (_SHAPE[0] // 5) * (_SHAPE[1] // 8)
    assert run.get_values('area_deviation')[50:].mean() < 0.1

loose = _series('square', 200, area_strength=0.1).get_values('area_deviation')[50:].mean()
tight = _series('square', 200, area_strength=1.0).get_values('area_deviation')[50:].mean()
assert tight < loose

for lattice in ('square', 'disordered'):
    shares = _series(lattice, 1500).get_values('homotypic_contacts')
    assert shares[-100:].mean() > shares[0] + 0.1

shares = _series('square', 1500, adhesion=((1.5, 1.5), (1.5, 1.5))).get_values('homotypic_contacts')
assert abs(shares[-100:].mean() - shares[0]) < 0.1

tiling = (
    CellularPottsSystem(shape=_SHAPE, geometry='disordered', random_state=0).prepare().system_.elements[0].space.graph
)
assert abs(sum(area for _, area in tiling.nodes(data='volume')) - _SHAPE[0] * _SHAPE[1]) < 1e-6
assert abs(np.mean([weight for *_, weight in tiling.edges(data='weight')]) - 1.0) < 1e-12
assert 5.5 < 2 * tiling.number_of_edges() / tiling.number_of_nodes() < 6.5

for parameters, match in (({'geometry': 'hexagonal'}, 'lattice'), ({'shape': (31, 32)}, 'multiple of the cell_shape')):
    with expect_error(ValidationError, match):
        CellularPottsSystem(**{'shape': _SHAPE, **parameters}).prepare()

for arguments, match in (
    ({'kinds': (0, 1), 'adhesion': ((1.0, 2.0), (3.0, 1.0))}, 'symmetric matrix'),
    ({'kinds': (0, 2), 'adhesion': ((1.0, 2.0), (2.0, 1.0))}, 'rows of the adhesion'),
):
    with expect_error(ValidationError, match):
        CellAdhesionInteraction('adhesion', target='tissue', **arguments).prepare()

copies = RegionSamplingInteraction('copies', target='sites', state='cell', contact=np.maximum, volume=_area, hits=3)
assert (copies.prepare().volume, copies.surface, copies.hits) == (_area, None, 3)

for arguments, match in (
    ({'contact': 1.0}, "contact of region sampling 'copies' must be callable"),
    ({'contact': np.maximum, 'volume': 40.0}, "volume of region sampling 'copies' must be callable"),
    ({'contact': np.maximum, 'surface': 'perimeter'}, "surface of region sampling 'copies' must be callable"),
    ({'contact': np.maximum, 'hits': 0}, "hits of region sampling 'copies' are 0"),
    ({'contact': _unit_contact, 'move': 'flip'}, "move 'copy'"),
    ({'contact': _unit_contact, 'move': 'copy', 'rule': 'heat-bath'}, 'metropolis'),
    ({'contact': _unit_contact, 'hits': 0, 'move': 'copy'}, 'at least one copy'),
):
    with expect_error(ValidationError, match):
        RegionSamplingInteraction('copies', target='sites', state='region', **arguments).prepare()

labels = _run(LatticeSpace((_SIDE, _SIDE)), _single_region(), {'contact': _unit_contact, 'volume': _region_volume})
volumes = (labels[50:] == 1).sum(axis=1)
assert abs(volumes.mean() - _TARGET) < 2.0
assert volumes.std() < 5.0

lattice_space = LatticeSpace((_SIDE, _SIDE)).prepare()
quarters = np.kron(np.arange(4).reshape(2, 2), np.ones((_SIDE // 2, _SIDE // 2)))
labels = _run(
    lattice_space,
    quarters,
    {'contact': _unit_contact, 'volume': _region_volume},
    until=30,
    intensity=float('inf'),
)
energies = [_energy(frame, _moore_table(lattice_space), _unit_contact, _region_volume) for frame in labels]
assert np.all(np.diff(energies) <= 1e-9)

mixed = np.random.default_rng(0).integers(2, size=(_SIDE, _SIDE)).astype(float)
labels = _run(LatticeSpace((_SIDE, _SIDE)), mixed, {'contact': _kind_contact}, until=100, intensity=2.0)
table = _moore_table(LatticeSpace((_SIDE, _SIDE)).prepare())
boundaries = [(frame[:, None] != frame[table]).sum() for frame in labels]
assert boundaries[-1] < boundaries[0] / 3

lattice_space = LatticeSpace((_SIDE, _SIDE)).prepare()
labels = _run(lattice_space, _single_region(), {'contact': _zero_contact, 'surface': _surface})
table = _moore_table(lattice_space)
surfaces = [((frame[:, None] != frame[table]) & (frame[:, None] == 1)).sum() for frame in labels[50:]]
assert abs(np.mean(surfaces) - 40.0) < 4.0

torus = nx.grid_2d_graph(_SIDE, _SIDE, periodic=True)
nx.set_node_attributes(torus, 0.5, 'volume')
nx.set_edge_attributes(torus, 2.0, 'weight')
labels = _run(NetworkSpace(torus), _single_region().ravel(), {'contact': _unit_contact, 'volume': _region_volume})
assert abs(0.5 * (labels[50:] == 1).sum(axis=1).mean() - _TARGET) < 2.0

score = {'contact': _unit_contact, 'volume': _region_volume}
first = _run(LatticeSpace((_SIDE, _SIDE)), _single_region(), score, until=10)
second = _run(LatticeSpace((_SIDE, _SIDE)), _single_region(), score, until=10)
assert np.array_equal(first, second)

with expect_error(ValidationError, 'labels from 0'):
    _run(LatticeSpace((_SIDE, _SIDE)), -_single_region(), {'contact': _unit_contact}, until=1)
