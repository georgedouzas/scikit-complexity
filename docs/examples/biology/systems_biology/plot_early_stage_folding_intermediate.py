"""
# Early-stage folding intermediate

In the early stage of folding, the structure of a chain depends on its backbone alone, and the dihedral angles of each
residue lie on an ellipse path of the Ramachandran map (Konieczny et al. 2023 §3.7.1). The path links the areas of the
secondary structures, and it is the limited conformational space of the early stage.
"""

# %%
# The residues of BPTI sample the cells of the path by heat bath. The default blueprint shows one row of colors, with
# the cell of every residue at the current frame.

import sys
from collections.abc import Mapping, Sequence
from functools import lru_cache, partial
from typing import Annotated
from unittest import mock

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from scipy.optimize import minimize_scalar

from shared.biology.sequences import SequenceSamplingInteraction
from shared.biology.systems_biology_structures import BUNDLED, BackboneGeometry, Structure, read_structure
from shared.checks import check_system, expect_error
from skcomplex.core.base import BaseConfig
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import MissingExtraError, ValidationError
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable

LONG_DIAGONAL = np.radians(83.0)


SHORT_DIAGONAL = np.radians(58.0)


GRID_POINTS = 3600


TURN = 2 * np.pi


PAIR_DIMENSIONS = 2


AMINO_ACIDS = (
    'ALA',
    'ARG',
    'ASN',
    'ASP',
    'CYS',
    'GLN',
    'GLU',
    'GLY',
    'HIS',
    'ILE',
    'LEU',
    'LYS',
    'MET',
    'PHE',
    'PRO',
    'SER',
    'THR',
    'TRP',
    'TYR',
    'VAL',
)


ENTRY = '5PTI'


CELLS = 72


class PathCellElement(Element):
    """Residue of a protein chain with dihedral angles in one cell of an ellipse path.

    Its drawing gives the last of the `cells` of the sampling that binds it the brightest colour.

    Args:
        label:
            The label of the element.

        cell:
            The cell of the path.

        amino:
            The index of the amino acid of the residue.

        space:
            The space whose sites hold one member each, or `None` for one member.
    """

    _visual = ('image', {'states': ('cell',), 'low': 0.0, 'high': 'cells - 1'})

    def __init__(
        self,
        label: str,
        cell: float | Array = 0.0,
        amino: float | Array = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.cell = cell
        self.amino = amino


class EllipsePath(BaseConfig[None, Array]):
    """Ellipse path on the Ramachandran map.

    It projects dihedral angles on it by the shortest periodic distance.

    The path is `phi = A cos(t) - B sin(t)`, `psi = -A cos(t) - B sin(t)`, a centred ellipse whose long diagonal runs
    from the upper left to the lower right of the map, with `t = 0` in the lower right and `t` growing clockwise.
    Konieczny et al. (2023 §3.7.1, Fig. 3.43d and e) draw this path and print no equation or number for it. The
    defaults, 83° and 58°, are readings of a figure and not published numbers: a fit to panel e of that figure gives
    84.5° and 56.3° with the centre at the origin, which agrees within the 2.7° of one of its pixels. The origin
    and the direction of `t` are a convention of this class, since the book states neither. The equation and the
    parameters of Brylinski et al. (2004, Bioinformatics 20:199) have not been read.

    Args:
        long_diagonal:
            The value `A` in radians.

        short_diagonal:
            The value `B` in radians.

        cells:
            The number of equal cells of the parameter `t`.

    Attributes:
        parameters_:
            The parameter `t` of the projection of every pair of the last run, in `[0, 2 pi)`.

        angles_:
            The projected `phi` and `psi` of the last run in radians, pairs by 2.

        cells_:
            The cell of the path of every pair of the last run.

    Raises:
        ValidationError:
            A diagonal or the number of cells is not positive, or the angles are not pairs.
    """

    def __init__(
        self,
        long_diagonal: float = LONG_DIAGONAL,
        short_diagonal: float = SHORT_DIAGONAL,
        cells: int = 72,
    ) -> None:
        self.long_diagonal = long_diagonal
        self.short_diagonal = short_diagonal
        self.cells = cells

    def _prepare(self, context: None = None) -> None:
        """Set the grid of the path that starts the search of a projection.

        It first raises an error for a diagonal or a number of cells that is not positive.
        """
        if self.long_diagonal <= 0 or self.short_diagonal <= 0 or self.cells < 1:
            error_msg = (
                'The diagonals and the cells of an ellipse path must be positive, but they are '
                f'{self.long_diagonal}, {self.short_diagonal}, and {self.cells}.'
            )
            raise ValidationError(error_msg)
        self.grid_ = np.linspace(0.0, TURN, GRID_POINTS, endpoint=False)
        self.grid_points_ = self.read_points(self.grid_)

    def read_points(self, parameters: Array) -> Array:
        """Return the points of the path at some values of its parameter.

        Args:
            parameters:
                The values of `t`.

        Returns:
            points:
                The `phi` and `psi` in radians, values by 2.
        """
        along, across = self.long_diagonal * np.cos(parameters), self.short_diagonal * np.sin(parameters)
        return np.column_stack([along - across, -along - across])

    def _read_distance(self, parameter: float, pair: Array) -> float:
        """Return the shortest periodic distance between a pair of angles and the path.

        The distance is to a point of the path.
        """
        point = self.read_points(np.array([parameter]))[0]
        difference = (pair - point + np.pi) % TURN - np.pi
        return float(np.hypot(*difference))

    def _project(self, pair: Array) -> float:
        """Return the parameter of the point of the path closest to a pair.

        It refines the best points of the grid.
        """
        differences = (pair - self.grid_points_ + np.pi) % TURN - np.pi
        distances = np.hypot(differences[:, 0], differences[:, 1])
        best = float(self.grid_[np.argmin(distances)])
        step = TURN / GRID_POINTS
        refined = minimize_scalar(
            self._read_distance,
            bounds=(best - step, best + step),
            args=(pair,),
            method='bounded',
            options={'xatol': 1e-10},
        )
        return float(refined.x if refined.fun <= distances.min() else best) % TURN

    def _apply(self, inputs: Array | None) -> None:
        """Set the projection of pairs of `phi` and `psi` in radians."""
        pairs = np.asarray(inputs, dtype=float)
        if pairs.ndim != PAIR_DIMENSIONS or pairs.shape[1] != PAIR_DIMENSIONS:
            error_msg = f'An ellipse path projects pairs of phi and psi, not the shape {pairs.shape}.'
            raise ValidationError(error_msg)
        self.parameters_ = np.array([self._project(pair) for pair in pairs])
        self.angles_ = self.read_points(self.parameters_)
        self.cells_ = np.minimum((self.parameters_ / TURN * self.cells).astype(int), self.cells - 1)


def read_native_pairs(structure: Structure) -> tuple[list[str], Array]:
    """Return the residues with both a `phi` and a `psi`, and these angles.

    The residues are those of the first system of a structure.

    Args:
        structure:
            The structure, of one chain.

    Returns:
        pairs:
            The names of the residues, and their `phi` and `psi` in radians, residues by 2.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.
    """
    angles = BackboneGeometry(structure).prepare().angles_
    split = angles.size // 2
    names = [residue for _, _, residue in structure.residues][1:-1]
    pairs = np.column_stack([angles[: split - 1], angles[split + 1 :]])
    return names, np.radians(pairs)


@lru_cache(maxsize=4)
def read_cell_probabilities(cells: int = CELLS) -> Array:
    """Return the probability of every cell of the ellipse path per amino acid.

    It reads the native bundled structures.

    The projected native angles of the bundled entries are counted per amino acid and cell, with one added to every
    count. The bundled entries and the added one are choices of this function, since Konieczny et al. (2023 §3.7.1)
    print entropies of such probabilities (Table 3.3) and not the probabilities or how they are estimated.

    Args:
        cells:
            The number of cells of the path.

    Returns:
        probabilities:
            One row per amino acid, in the order of `AMINO_ACIDS`, and one column per cell.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.
    """
    counts = np.ones((len(AMINO_ACIDS), cells))
    path = EllipsePath(cells=cells).prepare()
    for entry in BUNDLED:
        names, pairs = read_native_pairs(read_structure(entry))
        for name, cell in zip(names, path.apply(pairs).cells_, strict=True):
            counts[AMINO_ACIDS.index(name), cell] += 1
    return counts / counts.sum(axis=1, keepdims=True)


class EarlyStageFoldingIntermediateSystem(BaseSystem):
    """The residues of a protein sampling the cells of an ellipse path by heat bath.

    The path lies on the Ramachandran map.

    Each residue takes a cell of `EllipsePath`, the limited conformational space of the early stage after Konieczny et
    al. (2023 §3.7.1), with the local energy `-log p(cell | amino acid)` of the probabilities of
    `read_cell_probabilities`. The heat bath and the 72 cells of equal `t` are choices of this system: the 72 of the
    book counts 5° steps of one angle of the whole map (p. 147). Each unit of time makes as many draws as the chain has
    residues, each drawing the cell of one random residue from `p(cell | amino acid)` raised to one over the
    temperature, renormalised, so at temperature 1 the cells follow the probabilities. The local energies enter through
    a row score, their sum over the chain, since the change of the score with the cell of one residue is the change of
    its local energy. The system has the lattice `residues` of the state `cell`.

    Args:
        entry:
            The bundled entry whose sequence the system samples.

        cells:
            The number of cells of the path.

        temperature:
            The temperature, in the units of the local energy.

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

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.

        ValidationError:
            The temperature is not positive.

    References:
        - Konieczny et al. 2023
        - Brylinski et al. 2004
        - Brylinski et al. 2005
    """

    _topics = ('protein', 'ramachandran', 'early stage', 'heat bath', 'monte carlo')
    _extras = ('biology-structures',)

    def __init__(
        self,
        *,
        entry: str = ENTRY,
        cells: int = CELLS,
        temperature: float = 1.0,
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
        self.entry = entry
        self.cells = cells
        self.temperature = temperature

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.temperature <= 0:
            error_msg = (
                f'EarlyStageFoldingIntermediateSystem {self.label!r}: the temperature of the system must be '
                f'positive, but it is {self.temperature}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _score_cells(energies: Array, row: Array, amino: Array) -> float:
        """Return the sum of the local energies of the cells of the residues of a chain."""
        return float(energies[amino.astype(int), row.astype(int)].sum())

    def _build_system(self) -> System:
        """Return the residues of a protein sampling the cells of an ellipse path by heat bath."""
        load_extra('Bio.PDB', 'biology-structures', 'The system early_stage_folding_intermediate')
        names = [residue for _, _, residue in read_structure(self.entry).residues]
        amino = np.array([AMINO_ACIDS.index(name) for name in names], dtype=float)
        energies = -np.log(read_cell_probabilities(self.cells))
        return System(
            self.label,
            elements=[
                PathCellElement(
                    'residues',
                    amino=amino[None],
                    space=LatticeSpace((1, len(names)), boundary='fixed'),
                ),
            ],
            interactions=[
                SequenceSamplingInteraction(
                    'sampling',
                    target='residues',
                    state='cell',
                    objective=partial(self._score_cells, energies),
                    proposals=len(names),
                    move='random-value',
                    intensity=1 / self.temperature,
                    rule='heat-bath',
                    values=tuple(float(cell) for cell in range(self.cells)),
                    params={'cells': float(self.cells)},
                ),
            ],
        )


SYSTEM = 'early_stage_folding_intermediate'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    EarlyStageFoldingIntermediateSystem()
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=299)
)

# %%
# Projection and sampled cells
# ----------------------------
# The first panel moves the native angles of BPTI to the closest point of the path by the shortest periodic distance.
# The second compares, for glycine, the probability of each cell with the frequency of the cell over the last 200
# frames of the first glycine of the chain.

structure = read_structure('5PTI')
names, native = read_native_pairs(structure)
path = EllipsePath().prepare()
projected = path.apply(native).angles_
curve = path.read_points(np.linspace(0, 2 * np.pi, 400))
probabilities = read_cell_probabilities()
residues = [residue for _, _, residue in structure.residues]
site = residues.index('GLY')
cells = trajectory.get_lattice('residues.cell').astype(int)[-200:, 0, site]
frequencies = np.bincount(cells, minlength=72) / 200

fig, (ramachandran, sampled) = plt.subplots(1, 2, figsize=(11, 4.5))
ramachandran.plot(*np.degrees(curve).T, color='0.5', label='ellipse path')
ramachandran.scatter(*np.degrees(native).T, s=14, label='native')
ramachandran.scatter(*np.degrees(projected).T, s=14, label='projected')
ramachandran.set_xlabel('phi (degrees)')
ramachandran.set_ylabel('psi (degrees)')
ramachandran.legend()
sampled.bar(np.arange(72), frequencies, color='C1', label='frequency')
sampled.plot(np.arange(72), probabilities[AMINO_ACIDS.index('GLY')], color='C0', label='probability')
sampled.set_xlabel('cell of the path')
sampled.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the ellipse path and the sampled cells hold, and the shared
# sequence sampling holds.

INFINITE = float('inf')


LETTERS = 'ACGU'


class BitElement(Element):
    """Binary sites with a weight each."""

    def __init__(
        self,
        label,
        *,
        s: Annotated[float, FiniteEnumeratedSet([0, 1])] = 1,
        weight: float = 1.0,
        space: BaseSpace | None = None,
    ):
        super().__init__(label, space=space)
        self.s = s
        self.weight = weight


class LetterElement(Element):
    """Sites of a sequence of letters."""

    def __init__(
        self,
        label,
        *,
        letter: Annotated[str, FiniteEnumeratedSet(list(LETTERS))] = 'A',
        space: BaseSpace | None = None,
    ):
        super().__init__(label, space=space)
        self.letter = letter


def _flip_site(row, random):
    """Return a binary row with one random site flipped."""
    site = random.integers(row.size)
    row[site] = 1 - row[site]
    return row


def _mutate(row, random):
    """Return a row of letter indices with the value at one random site replaced by one of the other three."""
    site = random.integers(row.size)
    row[site] = (row[site] + random.integers(1, 4)) % 4
    return row


def _bits(shape=(1, 20), objective=None, intensity=INFINITE, **settings):
    """Return a binary lattice sampled by the number of its ones."""
    objective = np.sum if objective is None else objective
    bits = BitElement('bits', space=LatticeSpace(shape))
    sampling = SequenceSamplingInteraction(
        'walk',
        target='bits',
        state='s',
        objective=objective,
        move=settings.pop('move', _flip_site),
        intensity=intensity,
        **settings,
    )
    return System(elements=[bits], interactions=[sampling])


check_system(EarlyStageFoldingIntermediateSystem())

# Each projected pair of BPTI lies on the path, and no point of 3600 samples is closer to the native.
_, native = read_native_pairs(read_structure('5PTI'))
path = EllipsePath().prepare()
path.apply(native)
samples = path.read_points(np.linspace(0, 2 * np.pi, 3600, endpoint=False))
on_path = path.read_points(path.parameters_)
assert np.abs(on_path - path.angles_).max() < 1e-9
for pair, projected in zip(native, path.angles_, strict=True):
    wrapped = (pair - samples + np.pi) % (2 * np.pi) - np.pi
    nearest = np.hypot(*wrapped.T).min()
    difference = (pair - projected + np.pi) % (2 * np.pi) - np.pi
    assert np.hypot(*difference) <= nearest + 1e-12

# Test the orientation of Fig.
points = EllipsePath().prepare().read_points(np.array([0.0, np.pi / 2]))
assert points[0, 0] > 0 > points[0, 1]
assert points[1, 0] < 0
assert points[1, 1] < 0

# A diagonal of zero and angles that are not pairs raise errors.
with expect_error(ValidationError, 'positive'):
    EllipsePath(long_diagonal=0.0).prepare()
with expect_error(ValidationError, 'pairs'):
    EllipsePath().prepare().apply(np.zeros(3))

# Each residue's frequency of each cell over the last 200 frames matches the probability within 0.15.
trajectory = EarlyStageFoldingIntermediateSystem().set_params(random_state=0).prepare().simulate(horizon=300)
cells = trajectory.get_lattice('residues.cell').astype(int)[-200:, 0]
probabilities = read_cell_probabilities()
names = [residue for _, _, residue in read_structure('5PTI').residues]
for site, name in enumerate(names):
    frequencies = np.bincount(cells[:, site], minlength=72) / 200
    assert np.abs(frequencies - probabilities[AMINO_ACIDS.index(name)]).max() < 0.15

# The system takes a positive temperature.
with expect_error(ValidationError, 'temperature'):
    EarlyStageFoldingIntermediateSystem(temperature=0.0).prepare()

# The number of ones never grows and reaches 0 before time 2000 in more than 99 of 100 seeds.
reached = 0
for seed in range(100):
    trajectory = _bits().set_params(random_state=seed).prepare().simulate(horizon=500)
    scores = trajectory.get_values('walk.score')[:, 0]
    assert np.all(np.diff(scores) <= 0)
    reached += scores[-1] == 0
assert reached > 99

# The mean number of ones at intensity 1 matches `20 / (1 + e)` within 3%.
trajectory = _bits(intensity=1.0).set_params(random_state=0).prepare().simulate(horizon=20000)
assert np.allclose(trajectory.get_values('walk.score')[2000:].mean(), 20 / (1 + np.e), rtol=0.03, atol=0)

# The Glauber rule samples the same mean number of ones.
system = _bits(intensity=1.0, rule='glauber')
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=20000)
assert np.allclose(trajectory.get_values('walk.score')[2000:].mean(), 20 / (1 + np.e), rtol=0.03, atol=0)


# A score of 0 on a phenotype and 1 off it keeps every recorded row on the phenotype at intensity oo.
def score(row):
    return float(row[:3].sum() != 3)


trajectory = _bits((4, 10), score).set_params(random_state=0).prepare().simulate(horizon=200)
states = trajectory.get_lattice('bits.s').astype(float)
assert np.all(states[:, :, :3] == 1)
assert np.any(states[-1] != 1)
assert np.all(trajectory.get_values('walk.score') == 0)

# Independent rows take different walks.
trajectory = _bits((3, 20)).set_params(random_state=0).prepare().simulate(horizon=5)
states = trajectory.get_lattice('bits.s').astype(float)[-1]
assert not np.array_equal(states[0], states[1])

# A row score takes its number of proposals per unit of time.
system = _bits((1, 20), np.sum, proposals=5, intensity=1e-9)
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=1)
changed = np.abs(np.diff(trajectory.get_lattice('bits.s').astype(float), axis=0)).sum()
assert 1 <= changed <= 5
assert changed % 2 == 5 % 2

# A row score receives the parameters of the system it names, one row of a parameter per site.
seen = []


def score(row, weight):
    seen.append(np.shape(weight))
    return float(np.sum(row * weight))


bits = BitElement('bits', weight=np.ones((2, 4)), space=LatticeSpace((2, 4)))
sampling = SequenceSamplingInteraction(
    'walk',
    target='bits',
    state='s',
    objective=score,
    move=_flip_site,
)
system = System(elements=[bits], interactions=[sampling], random_state=0)
system.prepare().simulate(horizon=1)
assert set(seen) == {(4,)}

# A named move changes at most one site of a row per proposal.
for move, settings in [
    ('flip', {}),
    ('random-value', {'values': (-1.0, 1.0)}),
    ('rotate', {'width': 0.5}),
    ('gaussian', {'width': 0.5}),
]:
    spins = Element('spins', values={'s': 1.0}, space=LatticeSpace((1, 8)))
    sampling = SequenceSamplingInteraction(
        'walk',
        target='spins',
        state='s',
        objective=lambda row: 0.0,
        move=move,
        **settings,
    )
    system = System(elements=[spins], interactions=[sampling], random_state=0)
    trajectory = system.prepare().simulate(horizon=4)
    assert np.all(np.sum(np.diff(trajectory.get_lattice('spins.s'), axis=0) != 0, axis=2) <= 1)

# A cooling that grows with time heats a row score, which then accepts raising moves.
system = _bits(intensity=1e6, cooling=lambda t: 1e9 * (1 + t))
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=50)
assert np.any(np.diff(trajectory.get_values('walk.score')[:, 0]) > 0)

# A function move changes one site, drawing each other letter with frequency 1/3 within 0.01.
rng = np.random.default_rng(0)
row = rng.integers(0, 4, size=30).astype(float)
counts = np.zeros(3)
for _ in range(30000):
    proposal = _mutate(row.copy(), rng)
    changed = np.flatnonzero(proposal != row)
    assert changed.size == 1
    counts[int((proposal[changed[0]] - row[changed[0]]) % 4) - 1] += 1
assert np.allclose(counts / counts.sum(), 1 / 3, rtol=0, atol=0.01)

# A row of letters is sampled as indices and read as its labels.
letters = LetterElement('letters', space=LatticeSpace((2, 6)))
sampling = SequenceSamplingInteraction(
    'walk',
    target='letters',
    state='letter',
    objective=lambda row: 0.0,
    move=_mutate,
)
system = System(elements=[letters], interactions=[sampling], random_state=0)
trajectory = system.prepare().simulate(horizon=5)
assert set(trajectory.get_values('letters.letter').ravel()) <= set(LETTERS)

# A row score of a value raises an error, also when the compiler prepares the system on its space.
with expect_error(ValidationError, 'callable'):
    _bits(objective=1.0).interactions[0].prepare()
with expect_error(ValidationError, r'walk: .*callable'):
    PassCompiler().prepare(_bits(objective=1.0))

# A row score proposes at least one move.
with expect_error(ValidationError, "proposals of sequence sampling 'walk' are 0"):
    _bits(proposals=0).interactions[0].prepare()

# A row score takes no heat-bath rule without its values, and no cluster move.
for settings in [{'rule': 'heat-bath'}, {'move': 'cluster'}]:
    with expect_error(ValidationError, 'row score'):
        _bits(**settings).interactions[0].prepare()

# The heat-bath rule on a row samples the mean number of ones at intensity 1.
system = _bits(intensity=1.0, rule='heat-bath', move='random-value', values=(0.0, 1.0))
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=20000)
assert np.allclose(trajectory.get_values('walk.score')[2000:].mean(), 20 / (1 + np.e), rtol=0.03, atol=0)

# The heat-bath rule on a row at infinite intensity keeps only values of the lowest score.
system = _bits(rule='heat-bath', move='random-value', values=(0.0, 1.0))
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=300)
scores = trajectory.get_values('walk.score')[:, 0]
assert np.all(np.diff(scores) <= 0)
assert scores[-1] == 0

# The compiler reports a row score of a group on a network as a law-space issue.
space = NetworkSpace(nx.path_graph(4))
spins = Element('spins', values={'s': 1.0}, space=space)
sampling = SequenceSamplingInteraction(
    'walk',
    target='spins',
    state='s',
    objective=np.sum,
    move=_flip_site,
)
system = System(elements=[spins], interactions=[sampling])
report = PassCompiler().prepare(system).report_
assert 'law-space' in {issue.code for issue in report.issues}

# The domain of the intensity holds infinity but neither zero nor negative values.
for intensity in [0.0, -1.0]:
    with expect_error(ValidationError, r'walk\.intensity'):
        _bits(intensity=intensity).prepare()

# The error of a missing extra names the system, the extra, and the install command.
hidden = {
    name: None for name in [*sys.modules, 'Bio', 'RNA', 'mdtraj'] if name.split('.')[0] in ('Bio', 'RNA', 'mdtraj')
}
message = None
with mock.patch.dict(sys.modules, hidden):
    try:
        EarlyStageFoldingIntermediateSystem().prepare()
    except MissingExtraError as error:
        message = str(error)
assert message is not None, 'The system prepares without its extra.'
assert 'EarlyStageFoldingIntermediateSystem' in message
assert "'biology-structures'" in message
assert "pip install 'scikit-complexity[biology-structures]'" in message
