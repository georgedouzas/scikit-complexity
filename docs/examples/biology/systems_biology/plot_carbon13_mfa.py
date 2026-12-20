"""
# Carbon-13 metabolic flux analysis

Labelled atoms of a tracer spread through a metabolic network along its atom transitions, so the labelling of a product
carries the fluxes that made it. Fitting the fluxes to measured labelling recovers fluxes that no balance fixes, here
the split of 2-oxoglutarate in the TCA example of Antoniewicz et al. (2007).
"""

# %%
# The example builds `Carbon13MFASystem`, and the data come from its known fluxes under two parallel tracers with noise
# of standard deviation 0.002 at seed 0. The network with the estimated fluxes runs once, and the primary view is its
# graph.

import importlib
import importlib.util
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy import linalg, sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from scipy.stats import chi2
from sklearn.base import clone

from shared.biology.metabolism import FluxBalanceInteraction, MetabolicCellElement
from shared.biology.metabolism.types import Reaction
from shared.checks import check_system, expect_error
from skcomplex.core.analysis.types import DataSource
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.problems import Problem, RunState
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

SUM_TOLERANCE = 1e-9


KINDS = ('simulation', 'estimation')


INTERVALS = ('linear', 'profile')


INTERVAL_THRESHOLD = 3.841458820694124


NORMAL_QUANTILE = 1.959963984540054


PENALTY = 1e3


FIT_TOLERANCE = 1e-13


MAXIMUM_EVALUATIONS = 400


PROFILE_ITERATIONS = 12


PROFILE_TOLERANCE = 1e-9


PROFILE_RELATIVE_STEP = 0.1


PROFILE_WEIGHT = 1e4


BOUND_TOLERANCE = 1e-6


PROFILE_WIDTH = 1e-3


VERTEX_DRAWS = 3


BOUND = 300.0


DEVIATION = 0.002


TCA_REACTIONS = {
    'v1': ({'OAC': -1.0, 'Cit': 1.0}, 0.0, BOUND, ''),
    'v2': ({'Cit': -1.0, 'AKG': 1.0}, 0.0, BOUND, ''),
    'v3': ({'AKG': -1.0, 'Glu': 1.0}, 0.0, BOUND, ''),
    'v4': ({'AKG': -1.0, 'Suc': 1.0}, 0.0, BOUND, ''),
    'v5': ({'Suc': -1.0, 'Fum': 1.0}, 0.0, BOUND, ''),
    'v6': ({'Fum': -1.0, 'OAC': 1.0}, -BOUND, BOUND, ''),
    'v8': ({'OAC': 1.0}, 0.0, BOUND, ''),
    'v9': ({'Glu': -1.0}, 0.0, BOUND, ''),
}


TCA_TRUE_FLUXES: dict[str, float | tuple[float, float]] = {
    'v1': 100.0,
    'v2': 100.0,
    'v3': 50.0,
    'v4': 50.0,
    'v5': 50.0,
    'v6': (125.0, 75.0),
    'v8': 50.0,
    'v9': 50.0,
}


TCA_SYMMETRIC = ('Suc', 'Fum')


TCA_OBJECTIVE: Mapping[str, float] = {}


TCA_ATOMS = (
    ('v1', [('AcCoA', 'ab'), ('OAC', 'cdef')], [('Cit', 'fedbac')]),
    ('v2', [('Cit', 'abcdef')], [('AKG', 'abcde')]),
    ('v3', [('AKG', 'abcde')], [('Glu', 'abcde')]),
    ('v4', [('AKG', 'abcde')], [('Suc', 'bcde')]),
    ('v5', [('Suc', 'abcd')], [('Fum', 'abcd')]),
    ('v6', [('Fum', 'abcd')], [('OAC', 'abcd')]),
    ('v8', [('Asp', 'abcd')], [('OAC', 'abcd')]),
)


ASPARTATE = {'0000': 1.0}


PUBLISHED_TRACERS = {'AcCoA': {'00': 0.5, '01': 0.25, '11': 0.25}, 'Asp': ASPARTATE}


PARALLEL_TRACERS = {
    'one': {'AcCoA': {'00': 0.5, '10': 0.5}, 'Asp': ASPARTATE},
    'two': {'AcCoA': {'00': 0.5, '11': 0.5}, 'Asp': ASPARTATE},
}


GLUTAMATE = ('Glu', (1, 2, 3, 4, 5), '')


ATOM_MAP_SIZE = 3


FRAGMENT_SIZE = 3


MEASUREMENT_SIZE = 4


type _Unit = tuple[str, tuple[int, ...]]


type _AtomMap = tuple[str, Sequence[tuple[str, str]], Sequence[tuple[str, str]]]


type _Fragment = tuple[str, Sequence[int], str]


type _Measurement = tuple[str, str, npt.ArrayLike, float]


type _Tracers = Mapping[str, Mapping[str, float]]


class TcaFluxBalanceInteraction(FluxBalanceInteraction):
    """Flux balance of the TCA example of Antoniewicz et al. (2007).

    Args:
        label:
            The label of the interaction.

        cell:
            The path of the cell whose values hold the fluxes and the bounds.

        reactions:
            The reactions by name.

        objective:
            The coefficient of every reaction in the objective, or nothing for any fluxes the balances allow.

        parsimonious:
            Whether to minimise the total absolute flux after the objective.

        infeasible:
            What a run does when the balances and bounds cannot all hold.

        name:
            The name of the network.
    """

    def __init__(
        self,
        label: str = 'fba',
        *,
        cell: Role = 'tca',
        reactions: Mapping[str, Reaction] = TCA_REACTIONS,
        objective: Mapping[str, float] = TCA_OBJECTIVE,
        parsimonious: bool = False,
        infeasible: str = 'raise',
        name: str | None = 'TcaNetwork',
    ) -> None:
        super().__init__(
            label,
            cell=cell,
            reactions=reactions,
            objective=objective,
            parsimonious=parsimonious,
            infeasible=infeasible,
            name=name,
        )


@dataclass(frozen=True)
class _Term:
    """Inflow to an elementary metabolite unit.

    It holds its directed flux, its weight, and the units it combines.
    """

    flux: int
    weight: float
    substrates: tuple[_Unit, ...]


@dataclass(frozen=True)
class _Labelling:
    """Units of a labelling problem.

    They are the network, the settings that read it, and the units of its fragments.
    """

    network: FluxBalanceInteraction
    reactions: list[str]
    tracers: Mapping[str, _Tracers]
    fragments: Sequence[_Fragment]
    terms: dict[_Unit, list[_Term]]
    leaves: set[_Unit]
    sizes: list[int]


@dataclass(frozen=True)
class _Fit:
    """Parametrization of the net fluxes over a null space basis of the balances.

    It has one exchange per reversible flux.

    It also holds the data the residuals read.
    """

    units: _Labelling
    measurements: Sequence[_Measurement]
    measured_fluxes: Mapping[str, tuple[float, float]]
    particular: Array
    basis: Array
    exchanges: list[str]
    lower: Array
    upper: Array
    exchange_limit: Array


@dataclass(frozen=True)
class LabellingResult:
    """Isotope labelling of a metabolic network.

    It holds simulated distributions, or estimated fluxes with their test.

    Args:
        network:
            The flux balance of the metabolic network, whose reactions hold the bounds of its cell.

        distributions:
            The distribution of every fragment of every experiment.

        fluxes:
            The estimated net flux of every reaction, and the exchange `<reaction>.exchange` of a reversible one, for
            `'estimation'`, or `None`.

        intervals:
            The 95% interval of every estimated flux, for `'estimation'`, or `None`.

        identifiable:
            Whether the data identify every estimated flux, false for an interval that reaches a bound, for
            `'estimation'`, or `None`.

        residual:
            The sum of the squares of the weighted residuals at the optimum, for `'estimation'`, or `None`.

        chi2:
            The range of the sum of squares that the test accepts at the 5% level, for `'estimation'`, or `None`.

        accepted:
            Whether the residual lies in that range, for `'estimation'`, or `None`.
    """

    network: FluxBalanceInteraction
    distributions: dict[str, dict[str, Array]]
    fluxes: dict[str, float] | None = None
    intervals: dict[str, tuple[float, float]] | None = None
    identifiable: dict[str, bool] | None = None
    residual: float | None = None
    chi2: tuple[float, float] | None = None
    accepted: bool | None = None


def _check_choice(name: str, value: object, choices: tuple[object, ...]) -> None:
    """Raise an error for a setting of the labelling that is not one of its choices."""
    if value not in choices:
        error_msg = f'labelling has {name}={value!r}. Use one of {", ".join(map(str, choices))}.'
        raise AnalysisError(error_msg)


def _check_records(
    tracers: Mapping[str, _Tracers],
    fragments: Sequence[_Fragment],
    measurements: Sequence[_Measurement],
) -> None:
    """Raise an error for a tracer, a fragment, or a measurement that the labelling cannot read.

    Args:
        tracers:
            The tracers by experiment.

        fragments:
            The fragments.

        measurements:
            The measurements.

    Raises:
        ValidationError:
            The fractions of a tracer do not sum to 1 or differ in length, a fragment or a measurement is no tuple of
            its size, or a deviation is not positive.
    """
    for experiment, found in tracers.items():
        for metabolite, fractions in found.items():
            where = f'The tracer {metabolite!r} of the experiment {experiment!r} in the tracers of labelling'
            if abs(sum(fractions.values()) - 1.0) > SUM_TOLERANCE:
                error_msg = f'{where} has fractions that sum to {sum(fractions.values())}, not 1.'
                raise ValidationError(error_msg)
            if len({len(item) for item in fractions}) != 1:
                error_msg = f'{where} has isotopomers that differ in length: {", ".join(fractions)}.'
                raise ValidationError(error_msg)
    for fragment in fragments:
        if not isinstance(fragment, tuple) or len(fragment) != FRAGMENT_SIZE:
            error_msg = (
                f'The fragment {fragment!r} in the fragments of labelling is no tuple (metabolite, atoms, name).'
            )
            raise ValidationError(error_msg)
    for measurement in measurements:
        if not isinstance(measurement, tuple) or len(measurement) != MEASUREMENT_SIZE:
            error_msg = (
                f'The measurement {measurement!r} in the measurements of labelling is no tuple (experiment, fragment, '
                'values, deviation).'
            )
            raise ValidationError(error_msg)
        experiment, fragment_name, _, deviation = measurement
        if not deviation > 0:
            error_msg = (
                f'The measurement of {fragment_name!r} in the experiment {experiment!r} in the measurements of '
                f'labelling has the deviation {deviation}. Give a positive deviation.'
            )
            raise ValidationError(error_msg)


def _check_atom_map(item: _AtomMap) -> None:
    """Raise an error for an atom map of a bad shape, a repeated reactant letter, or an unknown product letter.

    Args:
        item:
            The atom map.

    Raises:
        ValidationError:
            The atom map is no tuple of three items, a reactant letter is repeated, or a product names a letter that no
            reactant carries.
    """
    if not isinstance(item, tuple) or len(item) != ATOM_MAP_SIZE:
        error_msg = f'The atom map {item!r} in the atoms of labelling is no tuple (reaction, reactants, products).'
        raise ValidationError(error_msg)
    reaction, reactants, products = item
    where = f'The atom map of the reaction {reaction!r} in the atoms of labelling'
    letters = [letter for _, atoms in reactants for letter in atoms]
    for letter in letters:
        if letters.count(letter) > 1:
            error_msg = f'{where} repeats the reactant atom letter {letter!r}.'
            raise ValidationError(error_msg)
    for metabolite, atoms in products:
        for letter in atoms:
            if letter not in letters:
                error_msg = (
                    f'{where} gives the product {metabolite} the atom letter {letter!r}, which no reactant carries.'
                )
                raise ValidationError(error_msg)


def _atom_counts(atoms: Sequence[_AtomMap]) -> dict[str, int]:
    """Return the number of atoms of every metabolite.

    It first checks that every atom map agrees on it.

    Args:
        atoms:
            The atom maps.

    Returns:
        counts:
            The number of atoms by metabolite.

    Raises:
        ValidationError:
            An atom map is not valid, or two reactions give one metabolite different numbers of atoms.
    """
    counts: dict[str, tuple[int, str]] = {}
    for item in atoms:
        _check_atom_map(item)
        reaction, reactants, products = item
        for metabolite, letters in (*reactants, *products):
            known = counts.setdefault(metabolite, (len(letters), reaction))
            if known[0] != len(letters):
                error_msg = (
                    f'The reaction {known[1]} gives {metabolite} {known[0]} atoms, but the reaction '
                    f'{reaction} gives it {len(letters)}.'
                )
                raise ValidationError(error_msg)
    return {metabolite: count for metabolite, (count, _) in counts.items()}


def _network_of(system: System) -> FluxBalanceInteraction:
    """Return the flux balance of the metabolic network of a system, with the bounds of its cell in its reactions."""
    cells = {element.label: element for element in system.elements if isinstance(element, Element)}
    for interaction in system.interactions:
        if isinstance(interaction, FluxBalanceInteraction) and interaction.cell in cells:
            given = dict(cells[interaction.cell].get_params()['values'] or {})
            values = interaction.get_values() | {name: float(np.asarray(value)) for name, value in given.items()}
            reactions = {
                name: (
                    coefficients,
                    values[f'lower_{interaction._get_identifier(name)}'],
                    values[f'upper_{interaction._get_identifier(name)}'],
                    rule,
                )
                for name, (coefficients, _, _, rule) in interaction.reactions.items()
            }
            return clone(interaction).set_params(reactions=reactions)
    error_msg = 'labelling reads a system that holds the flux balance of a metabolic network and its cell.'
    raise AnalysisError(error_msg)


def _bounds_of(network: FluxBalanceInteraction, reaction: str) -> tuple[float, float]:
    """Return the bounds of a reaction of the network."""
    _, lower, upper, _ = network.reactions[reaction]
    return float(lower), float(upper)


def _reversible(network: FluxBalanceInteraction, reaction: str) -> bool:
    """Check whether a reaction may run backward."""
    return _bounds_of(network, reaction)[0] < 0


def _directed_maps(network: FluxBalanceInteraction, atoms: Sequence[_AtomMap]) -> list[tuple[int, _AtomMap]]:
    """Return the maps in both directions, each with the position of its directed flux."""
    reactions = list(network.reactions)
    count = len(reactions)
    directed = []
    for item in atoms:
        reaction, reactants, products = item
        if reaction not in reactions:
            error_msg = f'An atom map names the reaction {reaction}, which the network does not hold.'
            raise AnalysisError(error_msg)
        position = reactions.index(reaction)
        directed.append((position, item))
        if _reversible(network, reaction):
            directed.append((position + count, (reaction, products, reactants)))
    return directed


def _terms_of(
    unit: _Unit,
    maps: Sequence[tuple[int, _AtomMap]],
    symmetric: Sequence[str],
    atom_counts: Mapping[str, int],
) -> list[_Term]:
    """Return the inflows to a unit from every reaction that produces its metabolite."""
    metabolite, atoms = unit
    size = atom_counts.get(metabolite, max(atoms))
    scrambled = tuple(sorted(size + 1 - atom for atom in atoms))
    choices = [(atoms, 0.5), (scrambled, 0.5)] if metabolite in symmetric else [(atoms, 1.0)]
    terms = []
    for flux, (_, reactants, products) in maps:
        places = {
            letter: (name, position + 1) for name, letters in reactants for position, letter in enumerate(letters)
        }
        for name, letters in products:
            if name != metabolite:
                continue
            for chosen, weight in choices:
                grouped: dict[str, list[int]] = {}
                for atom in chosen:
                    origin, place = places[letters[atom - 1]]
                    grouped.setdefault(origin, []).append(place)
                substrates = tuple(sorted((origin, tuple(sorted(found))) for origin, found in grouped.items()))
                terms.append(_Term(flux, weight, substrates))
    return terms


def _collect_units(
    network: FluxBalanceInteraction,
    atoms: Sequence[_AtomMap],
    *,
    tracers: Mapping[str, _Tracers],
    fragments: Sequence[_Fragment],
    symmetric: Sequence[str],
    atom_counts: Mapping[str, int],
) -> _Labelling:
    """Walk the atom maps backward from the fragments.

    It returns the terms and the sizes of the units.
    """
    maps = _directed_maps(network, atoms)
    sources = {metabolite for found in tracers.values() for metabolite in found}
    terms: dict[_Unit, list[_Term]] = {}
    leaves: set[_Unit] = set()
    stack: list[_Unit] = [(metabolite, tuple(sorted(atoms))) for metabolite, atoms, _ in fragments]
    while stack:
        unit = stack.pop()
        if unit in terms or unit in leaves:
            continue
        if unit[0] in sources:
            leaves.add(unit)
            continue
        found = _terms_of(unit, maps, symmetric, atom_counts)
        if not found:
            error_msg = (
                f'No reaction produces {unit[0]} and no tracer labels it. Give it a tracer, even an unlabelled one.'
            )
            raise AnalysisError(error_msg)
        terms[unit] = found
        stack += [substrate for term in found for substrate in term.substrates]
    sizes = sorted({len(unit[1]) for unit in terms})
    return _Labelling(network, list(network.reactions), tracers, fragments, terms, leaves, sizes)


def _fragment_label(fragment: _Fragment) -> str:
    """Return the name of a fragment, the name of its metabolite without one of its own."""
    metabolite, _, name = fragment
    return name or metabolite


def _source_distribution(fractions: Mapping[str, float], atoms: Sequence[int]) -> Array:
    """Return the distribution of the labelled atoms of a tracer among some atoms."""
    distribution = np.zeros(len(atoms) + 1)
    for isotopomer, fraction in fractions.items():
        distribution[sum(isotopomer[atom - 1] == '1' for atom in atoms)] += fraction
    return distribution


def _source_units(units: _Labelling, tracers: _Tracers) -> dict[_Unit, Array]:
    """Return the distribution of every leaf unit in one experiment."""
    known = {}
    for unit in units.leaves:
        tracer = tracers.get(unit[0])
        unlabelled = np.zeros(len(unit[1]) + 1)
        unlabelled[0] = 1.0
        known[unit] = unlabelled if tracer is None else _source_distribution(tracer, unit[1])
    return known


def _solve_size(units: _Labelling, size: int, flows: Array, known: dict[_Unit, Array]) -> None:
    """Solve the units of one size, `A X = B`.

    It adds their distributions to the known ones.
    """
    chosen = [unit for unit in units.terms if len(unit[1]) == size]
    positions = {unit: position for position, unit in enumerate(chosen)}
    rows, columns, values = [], [], []
    right = np.zeros((len(chosen), size + 1))
    totals = np.zeros(len(chosen))
    for unit, position in positions.items():
        for term in units.terms[unit]:
            rate = term.weight * flows[term.flux]
            totals[position] += rate
            if len(term.substrates) == 1 and term.substrates[0] in positions:
                rows.append(position)
                columns.append(positions[term.substrates[0]])
                values.append(-rate)
                continue
            combined = np.ones(1)
            for substrate in term.substrates:
                combined = np.convolve(combined, known[substrate])
            right[position] += rate * combined
    closed = totals <= 0
    totals[closed] = 1.0
    right[closed, 0] = 1.0
    matrix = sparse.coo_array((values, (rows, columns)), shape=(len(chosen), len(chosen))).tocsc()
    matrix = (matrix + sparse.diags_array(totals, format='csc')).tocsc()
    solution = splu(matrix).solve(right)
    known.update({unit: solution[position] for unit, position in positions.items()})


def _simulated(units: _Labelling, flows: Array, tracers: _Tracers) -> dict[str, Array]:
    """Return the distribution of every fragment at directed fluxes in one experiment."""
    known = _source_units(units, tracers)
    for size in units.sizes:
        _solve_size(units, size, flows, known)
    return {_fragment_label(item): known[(item[0], tuple(sorted(item[1])))] for item in units.fragments}


def _directed_given(units: _Labelling, fluxes: Mapping[str, float | tuple[float, float]] | None) -> Array:
    """Return the directed fluxes that the `fluxes` setting gives."""
    count = len(units.reactions)
    flows = np.zeros(2 * count)
    for reaction, value in (fluxes or {}).items():
        position = units.reactions.index(reaction)
        forward, backward = value if isinstance(value, tuple) else (value, 0.0)
        flows[position], flows[position + count] = forward, backward
    return flows


def _balances(units: _Labelling) -> Array:
    """Return the matrix of the balances of the network over its net fluxes."""
    network = units.network
    metabolites = list(dict.fromkeys(name for coefficients, *_ in network.reactions.values() for name in coefficients))
    matrix = np.zeros((len(metabolites), len(units.reactions)))
    for column, (coefficients, *_) in enumerate(network.reactions.values()):
        for name, value in coefficients.items():
            matrix[metabolites.index(name), column] = value
    return matrix


def _parametrization(
    units: _Labelling,
    measurements: Sequence[_Measurement],
    measured_fluxes: Mapping[str, tuple[float, float]],
) -> _Fit:
    """Return the parametrization of the net fluxes.

    It is a particular solution, the null space basis of the net fluxes, and the exchanges.
    """
    balances = _balances(units)
    reactions = units.reactions
    network = units.network
    fixed = {name: value for name, (value, deviation) in measured_fluxes.items() if deviation == 0}
    rows = np.zeros((len(fixed), len(reactions)))
    for row, name in enumerate(fixed):
        rows[row, reactions.index(name)] = 1.0
    system = np.vstack([balances, rows])
    right = np.concatenate([np.zeros(balances.shape[0]), np.fromiter(fixed.values(), dtype=float)])
    exchanges = [name for name in reactions if _reversible(network, name)]
    return _Fit(
        units,
        measurements,
        measured_fluxes,
        linalg.lstsq(system, right)[0],
        linalg.null_space(system),
        exchanges,
        np.asarray([_bounds_of(network, name)[0] for name in reactions], dtype=float),
        np.asarray([_bounds_of(network, name)[1] for name in reactions], dtype=float),
        np.asarray([_bounds_of(network, name)[1] for name in exchanges], dtype=float),
    )


def _drawn_vertices(fit: _Fit, rng: np.random.Generator) -> Array:
    """Return a feasible net flux.

    It is a random combination of vertices that the core solve finds.
    """
    network = fit.units.network
    reactions = fit.units.reactions
    fixed = {name: value for name, (value, deviation) in fit.measured_fluxes.items() if deviation == 0}
    identifiers = {
        **{f'lower_{network._get_identifier(name)}': value for name, value in fixed.items()},
        **{f'upper_{network._get_identifier(name)}': value for name, value in fixed.items()},
    }
    cell = MetabolicCellElement(network.cell, values=network.get_values() | identifiers)
    vertices = []
    for _ in range(VERTEX_DRAWS):
        weights = {name: float(value) for name, value in zip(reactions, rng.normal(size=len(reactions)), strict=True)}
        drawn = clone(network).set_params(objective=weights)
        problem = System(elements=[cell], interactions=[drawn]).prepare().simulate(horizon=0.0).problem
        if not isinstance(problem, Problem):
            error_msg = f'The network compiles to a {type(problem).__name__}, not a linear program.'
            raise AnalysisError(error_msg)
        state = RunState(0.0, problem.initial_state, problem.initial_parameters)
        solved = problem.programs[0].apply(state).values_
        vertices.append(
            [
                float(np.real(np.ravel(problem.states.read(solved, f'{cell.label}.{drawn.get_flux_name(name)}'))[0]))
                for name in reactions
            ],
        )
    shares = rng.dirichlet(np.ones(VERTEX_DRAWS))
    return shares @ np.asarray(vertices, dtype=float)


def _start(fit: _Fit, rng: np.random.Generator) -> Array:
    """Return a feasible start.

    It holds the coordinates of a drawn flux and random exchanges.
    """
    net = _drawn_vertices(fit, rng)
    coordinates = fit.basis.T @ (net - fit.particular)
    return np.concatenate([coordinates, rng.uniform(0.0, fit.exchange_limit / 2.0)])


def _net_of(fit: _Fit, parameters: Array) -> Array:
    """Return the net fluxes of parameters."""
    return fit.particular + fit.basis @ parameters[: fit.basis.shape[1]]


def _flows_of(fit: _Fit, parameters: Array) -> Array:
    """Return the directed fluxes of parameters.

    The exchanges are added in both directions.
    """
    net = _net_of(fit, parameters)
    reactions = fit.units.reactions
    count = len(reactions)
    flows = np.concatenate([np.maximum(net, 0.0), np.maximum(-net, 0.0)])
    exchanges = parameters[fit.basis.shape[1] :]
    for name, exchange in zip(fit.exchanges, exchanges, strict=True):
        position = reactions.index(name)
        flows[position] += exchange
        flows[position + count] += exchange
    return flows


def _residuals(fit: _Fit, parameters: Array) -> Array:
    """Return the weighted residuals of the fit.

    They are the residuals of the measurements and the measured fluxes, and the penalties of bounds.
    """
    flows = _flows_of(fit, parameters)
    units = fit.units
    simulated = {experiment: _simulated(units, flows, tracers) for experiment, tracers in units.tracers.items()}
    terms = [
        (simulated[experiment][fragment] - np.asarray(values, dtype=float)) / deviation
        for experiment, fragment, values, deviation in fit.measurements
    ]
    net = _net_of(fit, parameters)
    measured = [
        (net[units.reactions.index(name)] - value) / deviation
        for name, (value, deviation) in fit.measured_fluxes.items()
        if deviation > 0
    ]
    penalties = PENALTY * np.concatenate([np.minimum(net - fit.lower, 0.0), np.maximum(net - fit.upper, 0.0)])
    return np.concatenate([*terms, np.asarray(measured, dtype=float), penalties])


def _estimate_of(fit: _Fit, parameters: Array) -> Array:
    """Return the net fluxes and the exchanges of parameters."""
    return np.concatenate([_net_of(fit, parameters), parameters[fit.basis.shape[1] :]])


def _fit(fit: _Fit, start: Array, extra: tuple[int, float] | None = None) -> tuple[Array, float]:
    """Return the parameters that minimise the residuals from a start.

    It also returns the sum of squares of the residuals.
    """
    count = fit.basis.shape[1]
    lower = np.concatenate([np.full(count, -np.inf), np.zeros(len(fit.exchanges))])
    upper = np.concatenate([np.full(count, np.inf), fit.exchange_limit])

    def residuals(parameters: Array) -> Array:
        found = _residuals(fit, parameters)
        if extra is None:
            return found
        target = _estimate_of(fit, parameters)[extra[0]]
        return np.concatenate([found, [PROFILE_WEIGHT * (target - extra[1])]])

    tolerance = FIT_TOLERANCE if extra is None else PROFILE_TOLERANCE
    result = least_squares(
        residuals,
        np.clip(start, lower, upper),
        bounds=(lower, upper),
        xtol=tolerance,
        ftol=tolerance,
        gtol=tolerance,
        max_nfev=MAXIMUM_EVALUATIONS,
    )
    return result.x, float(np.sum(_residuals(fit, result.x) ** 2))


def _estimate_names(fit: _Fit) -> list[str]:
    """Return the names of the net fluxes and the exchanges."""
    return [*fit.units.reactions, *(f'{name}.exchange' for name in fit.exchanges)]


def _bounds_of_estimate(fit: _Fit) -> tuple[Array, Array]:
    """Return the bounds of the net fluxes and the exchanges."""
    count = len(fit.exchanges)
    return np.concatenate([fit.lower, np.zeros(count)]), np.concatenate([fit.upper, fit.exchange_limit])


def _linear_intervals(fit: _Fit, parameters: Array) -> tuple[Array, Array]:
    """Return the intervals of the linearised fit."""
    steps = 1e-6 * np.maximum(1.0, np.abs(parameters))
    center = _residuals(fit, parameters)
    jacobian = np.zeros((center.size, parameters.size))
    for column, step in enumerate(steps):
        shifted = parameters.copy()
        shifted[column] += step
        jacobian[:, column] = (_residuals(fit, shifted) - center) / step
    covariance = np.linalg.pinv(jacobian.T @ jacobian)
    mapping = np.zeros((len(_estimate_names(fit)), parameters.size))
    count = fit.basis.shape[1]
    mapping[: fit.basis.shape[0], :count] = fit.basis
    mapping[fit.basis.shape[0] :, count:] = np.eye(parameters.size - count)
    deviations = np.sqrt(np.maximum(np.diag(mapping @ covariance @ mapping.T), 0.0))
    estimate = _estimate_of(fit, parameters)
    lower, upper = _bounds_of_estimate(fit)
    return (
        np.maximum(estimate - NORMAL_QUANTILE * deviations, lower),
        np.minimum(estimate + NORMAL_QUANTILE * deviations, upper),
    )


def _profile_side(fit: _Fit, parameters: Array, position: int, best: float, limit: float) -> float:
    """Return where the sum of squares rises by the threshold.

    It searches on the way from the optimum to a bound.
    """
    estimate = float(_estimate_of(fit, parameters)[position])
    step = max(PROFILE_RELATIVE_STEP * abs(estimate), 1.0)
    direction = 1.0 if limit > estimate else -1.0
    inner, inner_start = estimate, parameters
    outer = estimate
    while True:
        outer = min(outer + step, limit) if direction > 0 else max(outer - step, limit)
        fitted, value = _fit(fit, inner_start, (position, outer))
        if value - best >= INTERVAL_THRESHOLD:
            break
        inner, inner_start = outer, fitted
        if outer == limit:
            return limit
        step *= 2.0
    for _ in range(PROFILE_ITERATIONS):
        middle = 0.5 * (inner + outer)
        fitted, value = _fit(fit, inner_start, (position, middle))
        if value - best >= INTERVAL_THRESHOLD:
            outer = middle
        else:
            inner, inner_start = middle, fitted
        if abs(outer - inner) <= PROFILE_WIDTH * max(1.0, abs(inner)):
            break
    return inner


def _profile_intervals(fit: _Fit, parameters: Array, best: float) -> tuple[Array, Array]:
    """Return the intervals where the sum of squares stays near its optimum.

    It stays within the threshold of the optimum.
    """
    lower, upper = _bounds_of_estimate(fit)
    low = np.empty_like(lower)
    high = np.empty_like(upper)
    for position in range(low.size):
        low[position] = _profile_side(fit, parameters, position, best, float(lower[position]))
        high[position] = _profile_side(fit, parameters, position, best, float(upper[position]))
    return low, high


def _estimates(fit: _Fit, parameters: Array, best: float, intervals: str) -> LabellingResult:
    """Return the estimates, their intervals, and the test of the fit.

    It also returns the distributions at the optimum.
    """
    names = _estimate_names(fit)
    low, high = (
        _profile_intervals(fit, parameters, best) if intervals == 'profile' else _linear_intervals(fit, parameters)
    )
    estimate = _estimate_of(fit, parameters)
    lower, upper = _bounds_of_estimate(fit)
    identifiable = {
        name: bool(a > bottom + BOUND_TOLERANCE and b < top - BOUND_TOLERANCE) or bottom == top
        for name, a, b, bottom, top in zip(names, low, high, lower, upper, strict=True)
    }
    size = sum(np.asarray(values, dtype=float).size for _, _, values, _ in fit.measurements)
    size += sum(1 for _, deviation in fit.measured_fluxes.values() if deviation > 0)
    freedom = max(size - parameters.size, 1)
    accepted_range = (float(chi2.ppf(0.025, freedom)), float(chi2.ppf(0.975, freedom)))
    flows = _flows_of(fit, parameters)
    units = fit.units
    return LabellingResult(
        units.network,
        {experiment: _simulated(units, flows, tracers) for experiment, tracers in units.tracers.items()},
        fluxes=dict(zip(names, estimate.tolist(), strict=True)),
        intervals={name: (float(a), float(b)) for name, a, b in zip(names, low, high, strict=True)},
        identifiable=identifiable,
        residual=best,
        chi2=accepted_range,
        accepted=bool(accepted_range[0] <= best <= accepted_range[1]),
    )


def labelling(
    source: DataSource,
    *,
    kind: str = 'simulation',
    atoms: Sequence[_AtomMap] = (),
    tracers: Mapping[str, _Tracers] | None = None,
    fragments: Sequence[_Fragment] = (),
    measurements: Sequence[_Measurement] = (),
    fluxes: Mapping[str, float | tuple[float, float]] | None = None,
    measured_fluxes: Mapping[str, tuple[float, float]] | None = None,
    symmetric: Sequence[str] = (),
    starts: int = 5,
    intervals: str = 'linear',
    random_state: int | np.random.Generator | None = None,
) -> LabellingResult:
    """Return the isotope labelling of a metabolic network, of one kind.

    The network is at metabolic and isotopic steady state.

    The function takes a system that holds a metabolic network. It walks the atom maps backward from the fragments to
    collect the elementary metabolite units (Antoniewicz et al. 2007), and solves per unit size one sparse linear system
    with `scipy.sparse.linalg.splu`.

    - `'simulation'`: the mass isotopomer distributions of the fragments for given fluxes.
    - `'estimation'`: the fluxes by weighted least squares over measured distributions and measured fluxes, from seeded
      feasible starts that the core solve draws. The net fluxes run over a null space basis of the balances, with one
      exchange flux per reversible reaction, so every balance holds exactly. A 95% interval of every flux and a
      chi-square test of the fit follow.

    Args:
        source:
            The system that holds the metabolic network.

        kind:
            `'simulation'` or `'estimation'`.

        atoms:
            The atom map of every reaction that moves traced atoms, tuples `(reaction, reactants, products)` of the
            name of the reaction and every occurrence of a reactant and of a product with its atom letters, as pairs of
            a metabolite and a string, such as `('v1', [('AcCoA', 'ab'), ('OAC', 'cdef')], [('Cit', 'fedbac')])`.

        tracers:
            The labelled substrates of every parallel experiment, by the name of the experiment, each a dict of the
            fractions of every isotopomer of a metabolite by the metabolite, such as `{'AcCoA': {'00': 0.5, '11':
            0.5}}`. An isotopomer is a bit string with atom 1 first and `1` for a labelled atom, and the fractions of
            a metabolite sum to 1.

        fragments:
            The fragments to simulate or that measurements name, tuples `(metabolite, atoms, name)` of the metabolite,
            its atoms counted from 1, and the name of the fragment, or the empty string for the name of the metabolite.

        measurements:
            The measured distributions, for `'estimation'`, tuples `(experiment, fragment, values, deviation)` of the
            name of the tracer experiment, the name of the fragment, the measured distribution, and the positive
            standard deviation of every value.

        fluxes:
            The flux of every reaction for `'simulation'`, a number, or a pair of a forward and a backward flux for a
            reversible reaction.

        measured_fluxes:
            The value and the standard deviation of every measured flux for `'estimation'`, by reaction. A deviation of
            zero fixes the flux.

        symmetric:
            The metabolites whose atoms a producing reaction scrambles, half in each direction.

        starts:
            The number of feasible starts of the fit.

        intervals:
            `'linear'` for intervals of the linearised fit, or `'profile'` for profiled ones (Antoniewicz et al. 2006).

        random_state:
            The seed or generator of the starts.

    Returns:
        result:
            The distributions, and for `'estimation'` the fluxes, their intervals, and the test of the fit.

    Raises:
        AnalysisError:
            A setting is unknown, the source is not a system with a metabolic network, or a metabolite has no source of
            labels.

        ValidationError:
            An atom map, a tracer, a fragment, or a measurement is not valid, or two maps give one metabolite different
            numbers of atoms.
    """
    _check_choice('kind', kind, KINDS)
    _check_choice('intervals', intervals, INTERVALS)
    _check_records(tracers or {}, fragments, measurements)
    atom_counts = _atom_counts(atoms)
    if isinstance(source, BaseSystem) and not isinstance(source, System):
        source = source.prepare().system_
    if not isinstance(source, System):
        error_msg = f'labelling reads a system, not a {type(source).__name__}.'
        raise AnalysisError(error_msg)
    units = _collect_units(
        _network_of(source),
        atoms,
        tracers=tracers or {},
        fragments=fragments,
        symmetric=symmetric,
        atom_counts=atom_counts,
    )
    if kind == 'simulation':
        flows = _directed_given(units, fluxes)
        distributions = {experiment: _simulated(units, flows, found) for experiment, found in units.tracers.items()}
        return LabellingResult(units.network, distributions)
    fit = _parametrization(units, measurements, measured_fluxes or {})
    rng = check_random_state(random_state)
    fits = [_fit(fit, _start(fit, rng)) for _ in range(int(starts))]
    parameters, best = min(fits, key=lambda item: item[1])
    return _estimates(fit, parameters, best, intervals)


class Carbon13MFASystem(BaseSystem):
    """A metabolic network that `labelling` fits to labelling data.

    The network is the TCA example by default.

    Labelled atoms of a tracer spread through the network along its atom transitions, so the measured mass isotopomer
    distributions of its products carry the fluxes (Raman 2021, Section 9.7). `tca_labelling_analysis` gives the
    labelling of the TCA example of Antoniewicz et al. (2007) with data simulated from its known fluxes.

    Args:
        network:
            The flux balance of the metabolic network, or `None` for the TCA example.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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

    References:
        - Raman 2021
        - Antoniewicz et al. 2007
        - Antoniewicz et al. 2006
    """

    _topics = ('carbon-13 flux analysis', 'isotope labelling', 'elementary metabolite units', 'metabolism', 'static')

    def __init__(
        self,
        *,
        network: FluxBalanceInteraction | None = None,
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
        self.network = network

    def _build_system(self) -> System:
        """Return the system of a metabolic network that `labelling` fits to labelling data."""
        network = TcaFluxBalanceInteraction('fba') if self.network is None else self.network
        cell = MetabolicCellElement(network.cell, values=network.get_values())
        return System(self.label, elements=[cell], interactions=[network])


def tca_labelling_analysis(
    kind: str = 'estimation',
    *,
    noise: float = DEVIATION,
    random_state: int | np.random.Generator | None = 0,
    starts: int = 5,
    intervals: str = 'linear',
) -> partial[LabellingResult]:
    """Return the labelling of the TCA example bound to its settings.

    The data are simulated from its known fluxes.

    The data of the estimation are simulated from the known fluxes plus seeded noise.

    Args:
        kind:
            `'simulation'` for the published tracer at the true fluxes, or `'estimation'` for a fit to two parallel
            tracer experiments, 50% [1-13C] and 50% [1,2-13C] acetyl-CoA, with `v1` fixed at 100.

        noise:
            The standard deviation of the noise of the data.

        random_state:
            The seed or the generator of the noise and of the starts.

        starts:
            The number of feasible starts of the fit.

        intervals:
            `'linear'` or `'profile'`.

    Returns:
        analysis:
            The function `labelling` bound to the settings, which takes the system.
    """
    if kind == 'simulation':
        return partial(
            labelling,
            kind='simulation',
            atoms=TCA_ATOMS,
            tracers={'published': PUBLISHED_TRACERS},
            fragments=(GLUTAMATE,),
            fluxes=TCA_TRUE_FLUXES,
            symmetric=TCA_SYMMETRIC,
        )
    simulated = labelling(
        Carbon13MFASystem(),
        kind='simulation',
        atoms=TCA_ATOMS,
        tracers=PARALLEL_TRACERS,
        fragments=(GLUTAMATE,),
        fluxes=TCA_TRUE_FLUXES,
        symmetric=TCA_SYMMETRIC,
    ).distributions
    rng = check_random_state(random_state)
    measurements = []
    for experiment, values in simulated.items():
        clean = values[_fragment_label(GLUTAMATE)]
        noisy = clean + rng.normal(0.0, noise, clean.size) if noise else clean
        measurements.append((experiment, _fragment_label(GLUTAMATE), noisy, DEVIATION))
    return partial(
        labelling,
        kind='estimation',
        atoms=TCA_ATOMS,
        tracers=PARALLEL_TRACERS,
        fragments=(GLUTAMATE,),
        measurements=measurements,
        measured_fluxes={'v1': (100.0, 0.0)},
        symmetric=TCA_SYMMETRIC,
        starts=starts,
        intervals=intervals,
        random_state=random_state,
    )


SYSTEM = 'carbon13_mfa'
TRUE = {'v1': 100.0, 'v2': 100.0, 'v3': 50.0, 'v4': 50.0, 'v5': 50.0, 'v6': 50.0, 'v8': 50.0, 'v9': 50.0}

system = Carbon13MFASystem().prepare().system_
analysis = tca_labelling_analysis(noise=0.002, random_state=0)
result = analysis(system)
network, cell = system.interactions[0], system.elements[0]
fixed = {f'{bound}_{name}': result.fluxes[name] for name in TRUE for bound in ('lower', 'upper')}
estimated = System(elements=[type(cell)(cell.label, values=network.get_values() | fixed)], interactions=[network])
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='tca/graph')
estimated.prepare().simulate(observers=[observer], horizon=0.0)

# %%
# Estimated fluxes against the true ones
# --------------------------------------
# The fit should recover every net flux, with a 95% interval that holds its true value, and the chi-square test should
# accept it at the 5% level.

names = list(TRUE)
values = np.array([result.fluxes[name] for name in names])
lower = np.array([result.intervals[name][0] for name in names])
upper = np.array([result.intervals[name][1] for name in names])
truth = np.array([TRUE[name] for name in names])
fig, ax = plt.subplots(figsize=(9, 4))
positions = np.arange(len(names))
ax.errorbar(
    positions,
    values,
    yerr=[values - lower, upper - values],
    fmt='o',
    capsize=4,
    label='estimate, 95% interval',
)
ax.plot(positions, truth, 'x', color='tab:red', label='true flux')
ax.set_xticks(positions, names)
ax.set_ylabel('net flux')
ax.legend()
verdict = 'accepts' if result.accepted else 'rejects'
ax.set_title(f'v3 {result.fluxes["v3"]:.1f} and v4 {result.fluxes["v4"]:.1f}; the test {verdict} the fit')
fig.tight_layout()
plt.show()

# %%
# Measured and simulated glutamate
# --------------------------------
# The simulated distributions of glutamate at the estimate should lie on the measured ones in both experiments.

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
measured = {experiment: distribution for experiment, _, distribution, _ in analysis.keywords['measurements']}
for ax, (experiment, labels) in zip(axes, result.distributions.items(), strict=True):
    atoms = np.arange(labels['Glu'].size)
    ax.bar(atoms - 0.2, measured[experiment], width=0.4, label='measured')
    ax.bar(atoms + 0.2, labels['Glu'], width=0.4, label='simulated')
    ax.set_xlabel('labelled atoms')
    ax.set_title(f'experiment {experiment}')
axes[0].set_ylabel('fraction of glutamate')
axes[0].legend()
gap = max(np.max(np.abs(measured[name] - labels['Glu'])) for name, labels in result.distributions.items())
fig.suptitle(f'The largest gap between measured and simulated fractions is {gap:.4f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the labelling matches the published distributions and
# recovers the fluxes.

TRUE = {'v1': 100.0, 'v2': 100.0, 'v3': 50.0, 'v4': 50.0, 'v5': 50.0, 'v6': 50.0, 'v8': 50.0, 'v9': 50.0}


PUBLISHED = [0.3464, 0.2695, 0.2708, 0.0807, 0.0286, 0.0039]


ATOMS = (
    ('v1', [('AcCoA', 'ab'), ('OAC', 'cdef')], [('Cit', 'fedbac')]),
    ('v2', [('Cit', 'abcdef')], [('AKG', 'abcde')]),
    ('v3', [('AKG', 'abcde')], [('Glu', 'abcde')]),
    ('v4', [('AKG', 'abcde')], [('Suc', 'bcde')]),
    ('v5', [('Suc', 'abcd')], [('Fum', 'abcd')]),
    ('v6', [('Fum', 'abcd')], [('OAC', 'abcd')]),
    ('v8', [('Asp', 'abcd')], [('OAC', 'abcd')]),
)


REACTIONS = {
    'v1': ({'OAC': -1.0, 'Cit': 1.0}, 0.0, BOUND, ''),
    'v2': ({'Cit': -1.0, 'AKG': 1.0}, 0.0, BOUND, ''),
    'v3': ({'AKG': -1.0, 'Glu': 1.0}, 0.0, BOUND, ''),
    'v4': ({'AKG': -1.0, 'Suc': 1.0}, 0.0, BOUND, ''),
    'v5': ({'Suc': -1.0, 'Fum': 1.0}, 0.0, BOUND, ''),
    'v6': ({'Fum': -1.0, 'OAC': 1.0}, -BOUND, BOUND, ''),
    'v8': ({'OAC': 1.0}, 0.0, BOUND, ''),
    'v9': ({'Glu': -1.0}, 0.0, BOUND, ''),
}


TRUE_FLUXES = {
    'v1': 100.0,
    'v2': 100.0,
    'v3': 50.0,
    'v4': 50.0,
    'v5': 50.0,
    'v6': (125.0, 75.0),
    'v8': 50.0,
    'v9': 50.0,
}


PUBLISHED_TRACER = {'AcCoA': {'00': 0.5, '01': 0.25, '11': 0.25}, 'Asp': ASPARTATE}


FIRST_TRACER = {'AcCoA': {'00': 0.5, '10': 0.5}, 'Asp': ASPARTATE}


SECOND_TRACER = {'AcCoA': {'00': 0.5, '11': 0.5}, 'Asp': ASPARTATE}


def _get_system(reactions):
    """Return the system of a network of some reactions whose cell is `net`."""
    network = FluxBalanceInteraction('fba', cell='net', reactions=reactions)
    return System(elements=[Element('net', values=network.get_values())], interactions=[network])


def _system():
    """Return the system of the TCA example of Antoniewicz et al.

    (2007).
    """
    return _get_system(REACTIONS)


def _glutamate_of(tracers):
    """Return the distributions of glutamate of the true fluxes under some tracers."""
    return labelling(
        _system(),
        atoms=ATOMS,
        tracers=tracers,
        fragments=[GLUTAMATE],
        fluxes=TRUE_FLUXES,
        symmetric=('Suc', 'Fum'),
    ).distributions


def _measurements(noise=0.0, seed=0):
    """Return the measurements of glutamate in two parallel experiments."""
    tracers = {'first': FIRST_TRACER, 'second': SECOND_TRACER}
    rng = np.random.default_rng(seed)
    found = []
    for experiment, values in _glutamate_of(tracers).items():
        drawn = values['Glu'] + (rng.normal(0.0, noise, 6) if noise else 0.0)
        found.append((experiment, 'Glu', drawn, 0.002))
    return tracers, found


def _estimated(measurements, tracers, *, measured=None, intervals='linear', random_state=0):
    """Return the estimation of the TCA example."""
    return labelling(
        _system(),
        kind='estimation',
        atoms=ATOMS,
        tracers=tracers,
        fragments=[GLUTAMATE],
        measurements=measurements,
        measured_fluxes=measured or {'v1': (100.0, 0.0)},
        symmetric=('Suc', 'Fum'),
        intervals=intervals,
        random_state=random_state,
    )


def _profiled():
    """Return the estimation of noisy data with profile intervals."""
    tracers, measurements = _measurements(noise=0.002)
    return _estimated(measurements, tracers, intervals='profile')


check_system(Carbon13MFASystem())

# Test the estimated split, that every interval holds its true value, and that the test accepts the fit.
analysis = tca_labelling_analysis(noise=0.002, random_state=0)(Carbon13MFASystem().prepare().system_)
assert np.allclose(analysis.fluxes['v3'], 50, rtol=0, atol=2)
assert np.allclose(analysis.fluxes['v4'], 50, rtol=0, atol=2)
assert analysis.accepted
for name, value in TRUE.items():
    low, high = analysis.intervals[name]
    assert low - 1e-6 <= value <= high + 1e-6, name

# Test the glutamate of the true fluxes and the tracer of Antoniewicz et al.
analysis = tca_labelling_analysis('simulation')(Carbon13MFASystem().prepare().system_)
found = analysis.distributions['published']['Glu']
np.testing.assert_allclose(found, [0.3464, 0.2695, 0.2708, 0.0807, 0.0286, 0.0039], atol=5e-5)

# A product atom takes the label of the reactant atom of its letter.
reactions = {'in': ({'B': 1.0}, 0.0, 1000.0, ''), 'out': ({'B': -1.0}, 0.0, 1000.0, '')}
found = labelling(
    _get_system(reactions),
    atoms=[('in', [('A', 'ab')], [('B', 'ba')])],
    tracers={'first': {'A': {'10': 1.0}}},
    fragments=[('B', (2,), 'second'), ('B', (1,), 'first')],
    fluxes={'in': 1.0, 'out': 1.0},
).distributions['first']
assert found['second'].tolist() == [0.0, 1.0]
assert found['first'].tolist() == [1.0, 0.0]

# An invalid atom map, tracer, fragment, or measurement raises an error naming the setting.
for arguments, match in [
    ({'atoms': [('in', [('A', 'ab')], [('B', 'az')])]}, r"atom map of the reaction 'in' in the atoms of .*'z'"),
    ({'atoms': [('in', [('A', 'aa')], [('B', 'a')])]}, r"atom map of the reaction 'in' .* repeats .*'a'"),
    ({'atoms': [('in', [('A', 'ab')])]}, r'atoms of labelling is no tuple \(reaction, reactants, products\)'),
    ({'tracers': {'one': {'A': {'00': 0.5}}}}, r"tracer 'A' of the experiment 'one' in the tracers .* sum to 0.5"),
    ({'tracers': {'one': {'A': {'0': 0.5, '11': 0.5}}}}, r"tracer 'A' of the experiment 'one' .* differ in length"),
    ({'fragments': [('B', (1,))]}, r'fragments of labelling is no tuple \(metabolite, atoms, name\)'),
    ({'measurements': [('one', 'B', (1.0,), 0.0)]}, r"'B' in the experiment 'one' in the measurements .* positive"),
]:
    reactions = {'in': ({'B': 1.0}, 0.0, 1000.0, ''), 'out': ({'B': -1.0}, 0.0, 1000.0, '')}
    with expect_error(ValidationError, match):
        labelling(_get_system(reactions), **arguments)

# Two reactions with different atom counts of glutamate raise an error that names all three.
atoms = [
    ('v1', [('A', 'abcde')], [('Glu', 'abcde')]),
    ('v2', [('B', 'abcd')], [('Glu', 'abcd')]),
]
with expect_error(ValidationError, r'v1 gives Glu 5 atoms.*v2'):
    labelling(_system(), atoms=atoms)

# Test the distribution of glutamate of the TCA example against the published one.
found = _glutamate_of({'published': PUBLISHED_TRACER})['published']['Glu']
np.testing.assert_allclose(found, PUBLISHED, atol=5e-5)
assert np.all(found >= 0)
assert np.allclose(found.sum(), 1, rtol=1e-6, atol=1e-12)

# The distribution of glutamate matches mfapy within 1e-10, where mfapy is installed.
if importlib.util.find_spec('mfapy') is not None:
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        mfapy = importlib.import_module('mfapy')
        system = tmp_path / 'system.txt'
        system.write_text(
            '//Reactions\n'
            'v1\tAcCoA + OAC --> Cit\tAcCoA + OAC --> Cit\tAB + CDEF --> FEDBAC\t(kegg:R00351)\t0.0\t300\n'
            'v2\tCit --> AKG + CO2ex\tCit --> AKG + CO2ex\tABCDEF --> ABCDE + F\t(kegg:R00709)\t0.0\t300\n'
            'v3\tAKG --> Glu\tAKG --> Glu\tABCDE --> ABCDE \t(kegg:R00243)\t0.0\t300\n'
            'v4\tAKG --> Suc + CO2ex\tAKG --> Suc + CO2ex\tABCDE --> BCDE + A\t(kegg:R01197)\t0.0\t300\n'
            'v5\tSuc --> Fum\tSuc --> Fum\tABCD --> ABCD\t(kegg:R02164)\t0.0\t300\n'
            'v6\tFum --> OAC\tFum --> OAC\tABCD --> ABCD\t(kegg:R01082)\t0.0\t300\n'
            'v7\tOAC --> Fum\tOAC --> Fum\tABCD --> ABCD\t(kegg:R01082)\t0.0\t300\n'
            'v8\tAsp --> OAC\tAsp --> OAC\tABCD --> ABCD\t(kegg:R00355)\t0.0\t300\n'
            'v9\tGlu --> Gluex\tnd\tnd\t(kegg:R00243)\t0.0\t300\n'
            '//Metabolites\n'
            'CO2ex\t1\tno\tno\texcreted\t(kegg:C00011)\t0\t300\n'
            'AcCoA\t2\tno\tcarbonsource\tno\t(kegg:C00024)\t0\t300\n'
            'OAC\t4\tno\tno\tno\t(kegg:C00036)\t0\t300\n'
            'Cit\t6\tno\tno\tno\t(kegg:C00158)\t0\t300\n'
            'AKG\t5\tno\tno\tno\t(kegg:C00026)\t0\t300\n'
            'Suc\t4\tsymmetry\tno\tno\t(kegg:C00042)\t0\t300\n'
            'Fum\t4\tsymmetry\tno\tno\t(kegg:C00122)\t0\t300\n'
            'Glu\t5\tno\tno\tno\t(kegg:C00025)\t0\t300\n'
            'Gluex\t5\tno\tno\texcreted\t(kegg:C00025)\t0\t300\n'
            'Asp\t4\tno\tcarbonsource\tno\t(kegg:C00049)\t0\t300\n'
            '//Reversible_reactions\n'
            'FUM\tv6\tv7\t(kegg:R01082)\t-300\t300\n'
            '//Target_fragments\n'
            'Glue\tgcms\tGlu_1:2:3:4:5\tuse\tC5H10N2O3\n'
            '//End\n',
        )
        reactions, reversible, metabolites, fragments = mfapy.mfapyio.load_metabolic_model(str(system), format='text')
        metabolic = mfapy.metabolicmodel.MetabolicModel(reactions, reversible, metabolites, fragments)
        metabolic.set_configuration(callbacklevel=0)
        metabolic.set_constraint('reaction', 'v1', 'fixed', 100.0, 1)
        metabolic.update()
        status = tmp_path / 'status.csv'
        status.write_text(
            'State,Id,type,value,stdev,lb,ub\n'
            + ''.join(
                f'reaction,{name},free,{value},1,0,300\n'
                for name, value in (
                    ('v1', 100),
                    ('v2', 100),
                    ('v3', 50),
                    ('v4', 50),
                    ('v5', 50),
                    ('v6', 125),
                    ('v7', 75),
                    ('v8', 50),
                    ('v9', 50),
                )
            )
            + 'reversible,FUM,free,50,1,0,300\n',
        )
        flux = metabolic.load_states(str(status), format='csv')
        source = metabolic.generate_carbon_source_templete()
        source.set_all_isotopomers('AcCoA', [0.5, 0.0, 0.25, 0.25])
        source.set_each_isotopomer('Asp', {'#0000': 1.0}, correction='no')
        reference = metabolic.generate_mdv(flux, source).get_fragment_mdv('Glue')
        found = _glutamate_of({'published': PUBLISHED_TRACER})['published']['Glu']
        np.testing.assert_allclose(found, reference, atol=1e-10)

# Unlabelled tracers give a distribution with all its mass at zero labels.
tracers = {'none': {'AcCoA': {'00': 1.0}, 'Asp': ASPARTATE}}
np.testing.assert_allclose(_glutamate_of(tracers)['none']['Glu'], [1, 0, 0, 0, 0, 0], atol=1e-12)

# A label at atom 1 of a symmetric succinate reaches atoms 1 and 4 of fumarate by halves.
reactions = {
    'in': ({'Suc': 1.0}, 0.0, 1000.0, ''),
    'on': ({'Suc': -1.0, 'Fum': 1.0}, 0.0, 1000.0, ''),
    'out': ({'Fum': -1.0}, 0.0, 1000.0, ''),
}
atoms = [
    ('in', [('Sub', 'abcd')], [('Suc', 'abcd')]),
    ('on', [('Suc', 'abcd')], [('Fum', 'abcd')]),
]
fragments = [('Fum', (atom,), f'atom{atom}') for atom in (1, 2, 3, 4)]
system = _get_system(reactions)
found = labelling(
    system,
    atoms=atoms,
    tracers={'first': {'Sub': {'1000': 1.0}}},
    fragments=fragments,
    fluxes={'in': 1.0, 'on': 1.0, 'out': 1.0},
    symmetric=('Suc',),
).distributions['first']
assert np.allclose(found['atom1'][1], 0.5, rtol=1e-6, atol=1e-12)
assert np.allclose(found['atom4'][1], 0.5, rtol=1e-6, atol=1e-12)
assert np.allclose(found['atom2'][1], 0.0, rtol=1e-6, atol=1e-12)

# Every net flux is recovered within 1e-4 relative error, with a residual below 1e-10.
tracers, measurements = _measurements()
analysis = _estimated(measurements, tracers)
assert analysis.residual < 1e-10
for name in ('v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v8', 'v9'):
    expected = 50.0 if name == 'v6' else TRUE_FLUXES[name]
    assert np.allclose(analysis.fluxes[name], expected, rtol=1e-4, atol=0)

# Two runs with one seed give the same estimates and the same residual.
tracers, measurements = _measurements(noise=0.002)
first = _estimated(measurements, tracers)
second = _estimated(measurements, tracers)
assert first.fluxes == second.fluxes
assert first.residual == second.residual

# A measured flux against the balances puts the residual above the acceptance range.
tracers, measurements = _measurements(noise=0.002)
analysis = _estimated(measurements, tracers, measured={'v1': (100.0, 0.0), 'v2': (150.0, 1.0)})
assert analysis.residual > analysis.chi2[1]
assert not analysis.accepted

# Every profile interval of a net flux holds its true value, and that the test accepts the fit.
profiled = _profiled()
assert profiled.accepted
for name in ('v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v8', 'v9'):
    low, high = profiled.intervals[name]
    expected = 50.0 if name == 'v6' else TRUE_FLUXES[name]
    assert low - 1e-3 <= expected <= high + 1e-3

# The fumarase exchange, which the data do not fix, reaches a bound and is not identifiable.
low, high = profiled.intervals['v6.exchange']
assert np.allclose(low, 0.0, rtol=0, atol=1e-3) or np.allclose(high, BOUND, rtol=1e-6, atol=1e-12)
assert not profiled.identifiable['v6.exchange']
