"""
# Fuzzy oil drop

The fuzzy oil drop system of Konieczny et al. (2023 §1.3.1) compares the hydrophobicity that the residues of a protein
observe with an idealised micelle, a three-dimensional Gaussian over the chain. The relative distance `RD` compares the
divergence of the observed distribution from the Gaussian and from a uniform distribution, and the factor `K` measures
how far the environment departs from water.
"""

# %%
# The system replays the 38 NMR systems of the Trp-cage 1L2Y, one per frame. The default blueprint shows the 20
# effective atoms of the chain, the mean atom of each residue, joined in sequence order.

import dataclasses
import importlib
import multiprocessing
import sys
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
from rerun.chunk import RrdReader
from scipy.optimize import minimize_scalar
from scipy.special import rel_entr

import shared
from shared.biology.sequences import SequenceSamplingInteraction
from shared.biology.systems_biology_structures import (
    BackboneGeometry,
    Structure,
    read_structure,
    read_trajectory,
    write_structure,
)
from shared.checks import check_system, expect_error
from skcomplex.core.analysis import chain_shape
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.problems import BaseProblem, CompiledElement, Frame
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import PointsVisual, RerunObserver
from skcomplex.core.errors import AnalysisError, MissingExtraError, ValidationError
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, Visual

CHAIN_DIMENSIONS = 3


KINDS = ('profile', 'relative-distance', 'environment-factor')


SIGMA_FRACTION = 3.0


CUTOFF = 9.0


LARGEST_FACTOR = 5.0


FRAME_DIMENSIONS = 3


ENTRY = '1L2Y'


DYNAMICS = ('replay', 'folding')


COORDINATES = 3


EXTENDED_PHI = -120.0


EXTENDED_PSI = 130.0


CLASH_DISTANCE = 3.0


NEAREST_SEPARATED_RESIDUES = 2


COORDINATE_STATE = 'chain.x'


ANGLE_STATE = 'chain.angle'


class BackboneVisual(PointsVisual):
    """Visual that logs the effective atoms of a chain as points in three dimensions.

    A line strip joins the points in order.

    A state of coordinates holds one row of three values per residue. With a structure, the state holds the angles of a
    `BackboneGeometry` instead, and the visual rebuilds the chain from them at every frame.

    Args:
        position:
            The name of the lattice state of coordinates or angles.

        structure:
            The structure whose chain the angles rebuild, or `None` for a state of coordinates.

        radius:
            The radius of the points, or `None` for a share of the extent of the positions.

        states:
            The names of the other states to log as time series.

        trail:
            The number of recent positions the trail of each point holds, or 0 for no trail.

        strip:
            Whether to join the points in member order by one line strip.

        path:
            The entity path of the group to draw, which also names it in the problem.

        recording:
            The Rerun recording to log to, or `None` for the active recording of the thread.

    Attributes:
        geometry_:
            The chain the angles rebuild, or `None` for a state of coordinates.
    """

    _numeric_options = ('radius', 'trail')

    def __init__(
        self,
        position: str,
        structure: Structure | None = None,
        radius: float | None = None,
        states: Sequence[str] | None = (),
        *,
        trail: int = 0,
        strip: bool = True,
        path: str | None = None,
        recording: rr.RecordingStream | None = None,
    ) -> None:
        super().__init__(position, radius, states=states, trail=trail, strip=strip, path=path, recording=recording)
        self.structure = structure

    def _prepare(self, context: BaseProblem | None) -> None:
        """Keep the chain that the angles rebuild, and prepare the visual."""
        self.geometry_ = None if self.structure is None else BackboneGeometry(self.structure).prepare()
        super()._prepare(context)

    def _read_points(self, element: CompiledElement, frame: Frame) -> npt.NDArray[np.float64]:
        """Return the effective atoms at a frame.

        They are rebuilt from the angles when the visual holds a structure.
        """
        values = np.asarray(frame.get_value(element.states[self.position]), dtype=float)
        if self.geometry_ is None:
            return values.reshape(-1, CHAIN_DIMENSIONS)
        return self.geometry_.apply(values.ravel()).read_effective_atoms()

    def _get_dimension(self, element: CompiledElement, problem: BaseProblem) -> tuple[int, ...]:
        """Return the three coordinates of a point."""
        return (CHAIN_DIMENSIONS,)


class ChainCoordinateElement(Element):
    """Coordinate of an effective atom of a protein chain.

    Args:
        label:
            The label of the element.

        x:
            The coordinate in ångström.

        space:
            The lattice of the atoms and their coordinates, or `None` for one coordinate.
    """

    _visual = (BackboneVisual, {'position': 'x'})

    def __init__(self, label: str, x: float | Array = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.x = x


class DihedralAngleElement(Element):
    """Backbone dihedral angle of a protein chain.

    Args:
        label:
            The label of the element.

        angle:
            The angle in degrees.

        structure:
            The structure whose chain the angles rebuild, which the element is drawn as, or `None` for an image of the
            angles.

        space:
            The lattice whose sites hold one angle each, or `None` for one angle.
    """

    _visual = ('image', {'states': ('angle',), 'low': -180.0, 'high': 180.0})

    def __init__(
        self,
        label: str,
        angle: float | Array = 0.0,
        structure: Structure | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.angle = angle
        self.structure = structure

    def _get_visual(self) -> Visual:
        """Return the backbone the angles rebuild with a structure, or else the image of the angles."""
        if self.structure is None:
            return self._visual
        return (BackboneVisual, {'position': 'angle', 'structure': self.structure})


class EnsembleReplayInteraction(Interaction):
    """Drive that sets a lattice state to one member of an ensemble per unit of time.

    It holds the last member after the end.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the lattice group.

        state:
            The name of the state.

        ensemble:
            The members, members by the lattice shape.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str,
        ensemble: Array,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.ensemble = ensemble

    def _read_member(self, values: Array, *, time: float, **kwargs: object) -> Array:
        """Return the member of the time at the end of a step."""
        return self.ensemble[min(int(time) + 1, len(self.ensemble) - 1)].reshape(values.shape)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive of the state.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: Sequence[BaseLaw] = [UpdateLaw(getattr(context.target, self.state), self._read_member, arrays=True)]


@dataclass(frozen=True)
class FuzzyOilDropMeasuresResult:
    """Distributions of hydrophobicity of a structure, with their divergences.

    It also holds the values of a kind.

    Args:
        hydrophobicity:
            The hydrophobicity of every residue.

        positions:
            The effective atoms, frames by residues by 3.

        theoretical:
            The distribution `T`, frames by residues.

        observed:
            The distribution `O`, frames by residues.

        uniform:
            The distribution `R`, one value per residue.

        divergences:
            `D_KL(O|T)` and `D_KL(O|R)` in bits, frames by 2.

        values:
            For the kind `'relative-distance'` the `RD`, and for the kind `'environment-factor'` the `K`, per frame, or
            `None` for `'profile'`.
    """

    hydrophobicity: Array
    positions: Array
    theoretical: Array
    observed: Array
    uniform: Array
    divergences: Array
    values: Array | None = None


def read_kyte_doolittle_scale() -> dict[str, float]:
    """Return the Kyte-Doolittle hydrophobicity of the twenty amino acids of Biopython.

    It is rescaled to `[0, 1]`.

    Returns:
        scale:
            The hydrophobicity by the three-letter name of a residue.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.
    """
    system = 'fuzzy_oil_drop'
    letters = load_extra('Bio.SeqUtils.ProtParamData', 'biology-structures', f'The system {system}').kd
    names = load_extra('Bio.Data.IUPACData', 'biology-structures', f'The system {system}').protein_letters_1to3
    low, high = min(letters.values()), max(letters.values())
    return {names[letter].upper(): (value - low) / (high - low) for letter, value in letters.items()}


def _read_hydrophobicity(structure: Structure, scale: Mapping[str, float] | None) -> Array:
    """Return the hydrophobicity of every residue.

    It raises an error that names a residue the scale does not cover.
    """
    chosen = read_kyte_doolittle_scale() if scale is None else scale
    name = 'Kyte-Doolittle' if scale is None else 'given'
    for chain, number, residue in structure.residues:
        if residue not in chosen:
            error_msg = (
                f'The residue {residue} at number {number} of chain {chain} is not on the {name} scale, '
                f'which covers {", ".join(sorted(chosen))}. Pass a scale that covers it.'
            )
            raise AnalysisError(error_msg)
    return np.array([chosen[residue] for _, _, residue in structure.residues], dtype=float)


def _read_positions(source: object, structure: Structure, state: str | None) -> Array:
    """Return the effective atoms of the systems.

    They come from the systems, from a lattice state of a trajectory, or from an array.
    """
    if source is None:
        return structure.effective_atoms
    if isinstance(source, TrajectoryResult):
        name = state if state is not None else source.problem.states.names[0]
        return np.asarray(source.get_lattice(name), dtype=float)
    return np.asarray(source, dtype=float)


def _read_theoretical(positions: Array) -> Array:
    """Return the Gaussian over the positions along their principal axes, normalised."""
    centred = positions - positions.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    aligned = centred @ axes.T
    sigma = np.abs(aligned).max(axis=0) / SIGMA_FRACTION
    values = np.exp(-np.sum(aligned**2 / (2 * sigma**2), axis=1))
    return values / values.sum()


def _read_observed(positions: Array, hydrophobicity: Array, cutoff: float) -> Array:
    """Return Levitt's sum over the pairs of residues within the cutoff, normalised."""
    ratio = np.linalg.norm(positions[:, None] - positions[None], axis=2) / cutoff
    weights = 1 - 0.5 * (7 * ratio**2 - 9 * ratio**4 + 5 * ratio**6 - ratio**8)
    weights[ratio > 1] = 0.0
    np.fill_diagonal(weights, 0.0)
    values = np.sum((hydrophobicity[:, None] + hydrophobicity[None]) * weights, axis=1)
    return values / values.sum()


def _read_divergence(observed: Array, reference: Array) -> float:
    """Return the divergence of a distribution from a reference in bits."""
    return float(np.sum(rel_entr(observed, reference)) / np.log(2))


def _read_environment_factor(observed: Array, theoretical: Array) -> float:
    """Return the factor `K` of the profile closest to the observed distribution."""
    complement = (theoretical.max() - theoretical) / (theoretical.max() - theoretical).sum()

    def divergence(factor: float) -> float:
        """Return the divergence of the observed distribution from the profile of a factor."""
        profile = theoretical + factor * complement
        return _read_divergence(observed, profile / profile.sum())

    return float(minimize_scalar(divergence, bounds=(0.0, LARGEST_FACTOR), method='bounded').x)


def fuzzy_oil_drop_measures(
    source: object = None,
    *,
    structure: Structure,
    kind: str = 'relative-distance',
    scale: Mapping[str, float] | None = None,
    cutoff: float = CUTOFF,
    observed: npt.ArrayLike | None = None,
    state: str | None = None,
) -> FuzzyOilDropMeasuresResult:
    """Return the distributions of hydrophobicity of a structure and their relative distance.

    They follow the fuzzy oil drop.

    The theoretical distribution `T` is a three-dimensional Gaussian over the effective atoms along the principal axes
    of the chain (Eq. 1.1). The observed distribution `O` is Levitt's sum over the pairs of residues within a cutoff
    (Eq. 1.2). The uniform distribution `R` gives every residue the same value. Then
    `RD = D_KL(O|T) / (D_KL(O|T) + D_KL(O|R))` in bits (Eqs. 1.3 to 1.6), and `K` minimises `D_KL(O|M)` for the profile
    `M = [T + K [T_max - T]_n]_n` (Eq. 1.9), where `[...]_n` normalises to a sum of one, by SciPy's bounded scalar
    minimiser. The equations follow Konieczny et al. (2023 §1.3.1), and the curves of Fig. 1.41 give back its `K = 0.5`.
    Each sigma is a third of the largest absolute coordinate along its axis, one reading of the book's Gaussian that
    reaches near zero at `3 sigma` (p. 33 and Fig. 1.41), which gives no formula for sigma. The book names no scale, no
    orientation of the axes, no fit of `K`, and no upper bound of it, for which it reports values above 3 (p. 41), so
    the Kyte-Doolittle scale, the principal axes, the minimisation, and the bound 5 are choices of this function, as is
    leaving a residue out of its own sum in Eq. 1.2, where the book speaks of interactions between residues.

    The bundled entries do not reach the `RD < 0.5` and `K` below 0.5 that the book expects of fast-folding and
    single-chain proteins (p. 40): the mean `RD` and `K` are 0.77 and 2.2 for 1L2Y, 0.70 and 0.98 for 1UBQ, and 0.77 and
    2.2 for 5PTI. The gap comes from sigma, since a wider Gaussian closes it and no other choice does.

    Args:
        source:
            A trajectory whose lattice state holds the coordinates, an array of effective atoms, frames by residues by
            3, or `None` for the systems of the structure.

        structure:
            The structure that gives the residues, and the systems when the source is `None`.

        kind:
            `'profile'`, `'relative-distance'`, or `'environment-factor'`.

        scale:
            The hydrophobicity by the three-letter name of a residue, or `None` for the Kyte-Doolittle scale rescaled to
            `[0, 1]`.

        cutoff:
            The cutoff distance of the observed distribution in ångström.

        observed:
            The observed distribution to use in place of Levitt's sum, one value per residue, or `None`.

        state:
            The dotted name of the lattice state of a trajectory that holds the coordinates, or `None` for the first
            state.

    Returns:
        result:
            The distributions, their divergences, and the values of the kind.

    Raises:
        AnalysisError:
            The kind is unknown, the cutoff is not positive, the structure holds a residue the scale does not cover, or
            the positions do not hold one row per residue.
    """
    if kind not in KINDS:
        error_msg = f'fuzzy_oil_drop_measures has kind={kind!r}. Use one of {", ".join(KINDS)}.'
        raise AnalysisError(error_msg)
    if cutoff <= 0:
        error_msg = f'The cutoff of the observed distribution must be positive, but it is {cutoff}.'
        raise AnalysisError(error_msg)
    hydrophobicity = _read_hydrophobicity(structure, scale)
    positions = _read_positions(source, structure, state)
    count = len(hydrophobicity)
    if positions.ndim != FRAME_DIMENSIONS or positions.shape[1] != count:
        error_msg = f'The positions are frames by {count} residues by 3, not the shape {positions.shape}.'
        raise AnalysisError(error_msg)
    frames = len(positions)
    theoretical = np.array([_read_theoretical(frame) for frame in positions])
    if observed is None:
        found = np.array([_read_observed(frame, hydrophobicity, cutoff) for frame in positions])
    else:
        found = np.tile(np.asarray(observed, dtype=float), (frames, 1))
    uniform = np.full(positions.shape[1], 1 / positions.shape[1])
    divergences = np.array(
        [
            [_read_divergence(row, reference), _read_divergence(row, uniform)]
            for row, reference in zip(found, theoretical, strict=True)
        ],
    )
    total = divergences.sum(axis=1)
    values = None
    if kind == 'relative-distance':
        values = np.divide(divergences[:, 0], total, out=np.zeros(frames), where=total > 0)
    if kind == 'environment-factor':
        values = np.array(
            [_read_environment_factor(row, reference) for row, reference in zip(found, theoretical, strict=True)],
        )
    return FuzzyOilDropMeasuresResult(hydrophobicity, positions, theoretical, found, uniform, divergences, values)


class FuzzyOilDropSystem(BaseSystem):
    """The fuzzy oil drop of a protein.

    It is an ensemble replayed one member per frame or a chain folded by moves.

    The default replays the systems of an entry, which sets the effective atoms of the chain, the mean atom of each
    residue, to one system per unit of time. With `dynamics='folding'`, the chain starts extended, with all `phi =
    -120°` and `psi = 130°`, and each unit of time proposes moves of its dihedral angles, accepted by the row score `RD`
    plus one for every pair of effective atoms closer than 3 Å and at least two residues apart. The observables `RD` and
    `K` follow Konieczny et al. (2023 §1.3.1) through `fuzzy_oil_drop_measures`. The book gives no folding dynamics, so
    the extended start, the clash rule, the rotation width of 60°, and the temperature are choices of this system. The
    system has the lattice `chain` of the state `x` or `angle`.

    Args:
        entry:
            The bundled entry, `'1L2Y'`, `'1UBQ'`, or `'5PTI'`.

        dynamics:
            `'replay'` or `'folding'`.

        proposals:
            The number of dihedral moves per unit of time of the folding.

        width:
            The largest rotation of a dihedral move, in degrees.

        temperature:
            The temperature of the folding, one over the intensity of its sampling, where 0 accepts only moves that do
            not raise the score.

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
            The dynamics are unknown.

    References:
        - Konieczny et al. 2023
        - Levitt 1976
    """

    _topics = ('protein', 'hydrophobicity', 'divergence entropy', 'structures', 'monte carlo')
    _extras = ('biology-structures',)

    @staticmethod
    @lru_cache(maxsize=4)
    def _read_chain(entry: str) -> tuple[Structure, BackboneGeometry]:
        """Return a bundled entry and its chain.

        The chain rebuilds from angles.
        """
        structure = read_structure(entry)
        return structure, BackboneGeometry(structure).prepare()

    @staticmethod
    def _read_value(structure: Structure, kind: str, positions: Array) -> float:
        """Return a value of the fuzzy oil drop of the effective atoms of a chain."""
        values = fuzzy_oil_drop_measures(positions[None], structure=structure, kind=kind).values
        if values is None:
            error_msg = f'The fuzzy oil drop of the kind {kind!r} has no value per frame.'
            raise AnalysisError(error_msg)
        return float(values[0])

    @staticmethod
    def _read_observed_value(kind: str, entry: str, state: str, t: float, values: Mapping[str, object]) -> float:
        """Return a value of the fuzzy oil drop of a frame.

        The frame holds the coordinates or the angles.
        """
        del t
        structure, geometry = FuzzyOilDropSystem._read_chain(entry)
        numbers = np.asarray(values[state], dtype=float).ravel()
        positions = numbers.reshape(-1, COORDINATES) if state == COORDINATE_STATE else None
        if positions is None:
            positions = geometry.apply(numbers).read_effective_atoms()
        return FuzzyOilDropSystem._read_value(structure, kind, positions)

    def __init__(
        self,
        *,
        entry: str = ENTRY,
        dynamics: str = 'replay',
        proposals: int = 1,
        width: float = 60.0,
        temperature: float = 0.0,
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
        self.dynamics = dynamics
        self.proposals = proposals
        self.width = width
        self.temperature = temperature

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.dynamics not in DYNAMICS:
            error_msg = (
                f'FuzzyOilDropSystem {self.label!r}: unknown dynamics {self.dynamics!r}. Use one of '
                f'{", ".join(DYNAMICS)}.'
            )
            raise ValidationError(error_msg)

    def _get_observables(self) -> tuple[Observable, ...]:
        """Return the relative distance and the environment factor of the chain."""
        state = ANGLE_STATE if self.dynamics == 'folding' else COORDINATE_STATE
        return (
            Observable(
                'RD',
                function=partial(FuzzyOilDropSystem._read_observed_value, 'relative-distance', self.entry, state),
            ),
            Observable(
                'K',
                function=partial(FuzzyOilDropSystem._read_observed_value, 'environment-factor', self.entry, state),
            ),
        )

    @staticmethod
    def _rotate_dihedral(width: float, row: Array, rng: np.random.Generator) -> Array:
        """Return a row of angles with one random angle rotated by up to a width.

        The rotated angle is wrapped to `[-180, 180)`.
        """
        site = rng.integers(row.size)
        row[site] = (row[site] + rng.uniform(-width, width) + 180.0) % 360.0 - 180.0
        return row

    @staticmethod
    def _read_clashes(positions: Array) -> int:
        """Return the number of clashes of effective atoms.

        A clash is a pair of atoms apart along the chain and closer than the clash distance.
        """
        rows, columns = np.triu_indices(len(positions), NEAREST_SEPARATED_RESIDUES)
        return int(np.sum(np.linalg.norm(positions[rows] - positions[columns], axis=1) < CLASH_DISTANCE))

    def _score_angles(self, entry: str, row: Array) -> float:
        """Return the relative distance of a chain rebuilt from a row of angles.

        It adds one for every clash.
        """
        structure, geometry = FuzzyOilDropSystem._read_chain(entry)
        positions = geometry.apply(row).read_effective_atoms()
        return FuzzyOilDropSystem._read_value(structure, 'relative-distance', positions) + self._read_clashes(positions)

    def _build_system(self) -> System:
        """Return the system of the fuzzy oil drop of a protein."""
        load_extra('Bio.PDB', 'biology-structures', 'The system fuzzy_oil_drop')
        structure = read_structure(self.entry)
        if self.dynamics == 'replay':
            ensemble = structure.effective_atoms
            return System(
                self.label,
                elements=[
                    ChainCoordinateElement(
                        'chain',
                        x=ensemble[0],
                        space=LatticeSpace((ensemble.shape[1], COORDINATES), boundary='fixed'),
                    ),
                ],
                interactions=[EnsembleReplayInteraction('replay', target='chain', state='x', ensemble=ensemble)],
                observables=self._get_observables(),
            )
        angles = np.full(BackboneGeometry(structure).prepare().angles_.size, EXTENDED_PHI)
        angles[angles.size // 2 :] = EXTENDED_PSI
        return System(
            self.label,
            elements=[
                DihedralAngleElement(
                    'chain',
                    angle=angles[None],
                    structure=structure,
                    space=LatticeSpace((1, angles.size), boundary='fixed'),
                ),
            ],
            interactions=[
                SequenceSamplingInteraction(
                    'folding',
                    target='chain',
                    state='angle',
                    objective=partial(self._score_angles, self.entry),
                    proposals=self.proposals,
                    move=partial(self._rotate_dihedral, self.width),
                    intensity=float('inf') if self.temperature == 0 else 1 / self.temperature,
                ),
            ],
            observables=self._get_observables(),
        )


SYSTEM = 'fuzzy_oil_drop'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = FuzzyOilDropSystem().set_params(random_state=0).prepare().simulate(horizon=37, observers=[observer])

# %%
# Distributions of one system
# --------------------------
# The first panel holds the theoretical and the observed distribution of the first system per residue, with the uniform
# distribution as the line. The second holds `RD` and `K` of every system of the ensemble, with means of 0.77 and 2.2.
# The book expects `RD` below 0.5 and `K` near 0 of a fast-folding protein. It gives no formula for the width of its
# Gaussian, and this difference comes from the width that the system chooses, so `RD` and `K` here do not compare with
# its values.

structure = read_structure('1L2Y')
profile = fuzzy_oil_drop_measures(structure=structure, kind='profile')
residues = np.arange(1, 21)
fig, (distributions, ensemble) = plt.subplots(1, 2, figsize=(11, 4))
distributions.plot(residues, profile.theoretical[0], marker='o', label='T')
distributions.plot(residues, profile.observed[0], marker='o', label='O')
distributions.plot(residues, profile.uniform, color='0.5', label='R')
distributions.set_xlabel('residue')
distributions.set_ylabel('share of hydrophobicity')
distributions.legend()
ensemble.plot(trajectory.times, trajectory.get_values('RD'), label='RD')
ensemble.plot(trajectory.times, trajectory.get_values('K'), label='K')
ensemble.set_xlabel('NMR system')
ensemble.legend()
fig.tight_layout()
plt.show()

# %%
# Folding from an extended chain
# ------------------------------
# With `dynamics='folding'`, the chain starts extended and each unit of time proposes one rotation of a dihedral angle,
# which temperature zero accepts when the score does not grow, `RD` plus one for every clash. Lowering `RD` also makes
# the chain somewhat more compact: the radius of gyration falls from 19.7 Å to 17.4 Å, far from the 7.3 Å of the first
# NMR system.

folded = FuzzyOilDropSystem(dynamics='folding').set_params(random_state=0).prepare().simulate(horizon=200)
geometry = BackboneGeometry(structure).prepare()
angles = folded.get_lattice('chain.angle').astype(float)[:, 0]
chains = np.array([geometry.apply(row).read_effective_atoms() for row in angles[::20]])
radii = chain_shape(chains).values

fig, (score, size) = plt.subplots(1, 2, figsize=(11, 4))
score.plot(folded.times, folded.get_values('folding.score')[:, 0])
score.set_xlabel('time')
score.set_ylabel('RD')
size.plot(folded.times[::20], radii, marker='o')
size.set_xlabel('time')
size.set_ylabel('radius of gyration (Å)')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the ensemble, the folding, the shared structures, and the
# measures hold.

EXTRAS = ('Bio', 'RNA', 'mdtraj')
HIDE = """
import sys
EXTRAS = ('Bio', 'RNA', 'mdtraj')
for name in EXTRAS:
    sys.modules[name] = None
"""


@contextmanager
def _without_extras():
    """Hide the libraries of the extras, as an install without them has none."""
    hidden = {name: None for name in [*sys.modules, *EXTRAS] if name.split('.')[0] in EXTRAS}
    with mock.patch.dict(sys.modules, hidden):
        yield


def _exit_code_of(code):
    """Return the exit code of a program in a fresh interpreter.

    The process starts while the main module is an empty one, since a fresh interpreter would run the main module, this
    script, again.
    """
    with mock.patch.dict(sys.modules, {'__main__': ModuleType('__main__')}):
        process = multiprocessing.get_context('spawn').Process(target=exec, args=(code,))
        process.start()
    process.join()
    return process.exitcode


def _column_of(path, entity, component):
    """Return the rows that a recording holds of a component of an entity, in the order of the log calls."""
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        chunks = RrdReader(path).stream().to_chunks()
    for chunk in chunks:
        if chunk.entity_path != entity:
            continue
        batch = chunk.to_record_batch()
        rows += [
            row
            for name in batch.schema.names
            if name.endswith(component)
            for row in batch.column(name).to_pylist()
            if row is not None
        ]
    return rows


FIGURE_THEORETICAL = np.array(
    [1, 2, 3, 4, 4, 10, 17, 30, 46, 74, 98, 129, 156, 176, 182, 176, 156, 128, 103, 72, 45, 30, 18, 10, 5, 4, 3, 2, 2],
    dtype=float,
)


FIGURE_OBSERVED = np.array(
    [
        14,
        18,
        24,
        40,
        52,
        63,
        67,
        66,
        64,
        63,
        68,
        78,
        91,
        102,
        113,
        116,
        116,
        106,
        94,
        80,
        65,
        52,
        43,
        28,
        23,
        18,
        14,
        12,
        11,
    ],
    dtype=float,
)


check_system(FuzzyOilDropSystem())

# Test 38 frames, every `RD` in `[0, 1]`, equal within 1e-12 to the `RD` of the analysis of each system.
trajectory = FuzzyOilDropSystem().prepare().simulate(horizon=37)
assert len(trajectory.times) == 38
recorded = trajectory.get_values('RD')
assert recorded.min() >= 0
assert recorded.max() <= 1
expected = fuzzy_oil_drop_measures(structure=read_structure('1L2Y')).values
assert np.allclose(recorded, expected, rtol=0, atol=1e-12)

# The recorded `K` of each frame equals the one of the analysis.
structure = read_structure('1L2Y')
recorded = FuzzyOilDropSystem().prepare().simulate(horizon=3).get_values('K')
expected = fuzzy_oil_drop_measures(structure=structure, kind='environment-factor').values[:4]
assert np.allclose(recorded, expected, rtol=0, atol=1e-12)

# The positions at frame 10 are the effective atoms of system 10.
frames = FuzzyOilDropSystem().prepare().simulate(horizon=12).get_lattice('chain.x')
assert np.allclose(frames[10], read_structure('1L2Y').effective_atoms[10], rtol=1e-6, atol=1e-12)

# The analysis reads a trajectory of the replay.
structure = read_structure('1L2Y')
trajectory = FuzzyOilDropSystem().prepare().simulate(horizon=2)
values = fuzzy_oil_drop_measures(trajectory, structure=structure, state='chain.x').values
assert np.allclose(values, trajectory.get_values('RD'), rtol=0, atol=1e-12)

# `RD` never grows at temperature zero, and that the radius of gyration falls from an extended start.
system = FuzzyOilDropSystem(dynamics='folding').prepare().system_
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=100)
relative_distance = trajectory.get_values('folding.score')[:, 0]
assert np.all(np.diff(relative_distance) <= 1e-12)
assert relative_distance[-1] < relative_distance[0]
structure = read_structure('1L2Y')
geometry = BackboneGeometry(structure).prepare()
angles = trajectory.get_lattice('chain.angle').astype(float)[[0, -1], 0]
chains = np.array([geometry.apply(row).read_effective_atoms() for row in angles])
radii = chain_shape(chains).values
assert radii[1] < radii[0]

# The folding at a positive temperature records the `RD` of its angles.
trajectory = (
    FuzzyOilDropSystem(dynamics='folding', temperature=0.1, proposals=2)
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=2)
)
assert np.allclose(trajectory.get_values('RD'), trajectory.get_values('folding.score')[:, 0], rtol=0, atol=1e-9)

# Unknown dynamics raise an error.
with expect_error(ValidationError, 'dynamics'):
    FuzzyOilDropSystem(dynamics='melting').prepare()

# The recording holds 20 three-dimensional points and one line strip at every frame.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    path = tmp_path / 'run.rrd'
    system = FuzzyOilDropSystem().prepare().system_
    system.set_params(random_state=0).prepare().simulate(
        observers=[RerunObserver('fuzzy_oil_drop', save_path=path)],
        horizon=4,
    )
    points = _column_of(path, '/chain', ':positions')
    strips = _column_of(path, '/chain/strip', ':strips')
    assert len(points) == 5
    assert len(strips) == 5
    for frame, strip in zip(points, strips, strict=True):
        assert np.shape(frame) == (20, 3)
        assert len(strip) == 1
        assert np.shape(strip[0]) == (20, 3)

# The folding draws 20 points of the chain rebuilt from its angles.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    path = tmp_path / 'run.rrd'
    system = FuzzyOilDropSystem(dynamics='folding').prepare().system_
    system.set_params(random_state=0).prepare().simulate(
        observers=[RerunObserver('fuzzy_oil_drop', save_path=path)],
        horizon=2,
    )
    points = _column_of(path, '/chain', ':positions')
    assert len(points) == 3
    assert np.shape(points[0]) == (20, 3)

# The error of a missing extra names the system, the extra, and the install command.
message = None
with _without_extras():
    try:
        FuzzyOilDropSystem().prepare()
    except MissingExtraError as error:
        message = str(error)
assert message is not None, 'The system prepares without its extra.'
assert 'FuzzyOilDropSystem' in message
assert "'biology-structures'" in message
assert "pip install 'scikit-complexity[biology-structures]'" in message

# Importing the shared modules of the protein systems without the extras imports none of the extras.
code = HIDE + f"""
sys.path.insert(0, {str(Path(shared.__file__).parent.parent)!r})
import skcomplex.core.analysis, skcomplex.core.components, skcomplex.core.engine
import shared.biology.sequences, shared.biology.systems_biology_structures
loaded = [name for name in sys.modules if name.split('.')[0] in EXTRAS and sys.modules[name] is not None]
assert loaded == [], loaded
"""
assert _exit_code_of(code) == 0

# Test the systems, residues, and atoms of the bundled entries.
for entry, systems, residues, atoms in [('1L2Y', 38, 20, 304), ('1UBQ', 1, 76, 602), ('5PTI', 1, 58, None)]:
    structure = read_structure(entry)
    assert structure.coordinates.shape[0] == systems
    assert len(structure.residues) == residues
    if atoms is not None:
        assert structure.coordinates.shape[1] == atoms

# A written copy has the same residues, atom names, and coordinates within 0.001 angstrom.
for suffix in ['.cif', '.pdb']:
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        structure = read_structure('1L2Y')
        path = tmp_path / f'copy{suffix}'
        write_structure(structure, path)
        copy = read_structure(path)
        assert copy.residues == structure.residues
        assert copy.atom_names == structure.atom_names
        assert np.abs(copy.coordinates - structure.coordinates).max() < 0.001

# A path of another suffix raises an error.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    with expect_error(ValidationError, 'suffix'):
        write_structure(read_structure('1UBQ'), tmp_path / 'copy.txt')

# A name that is no entry and no file raises an error.
with expect_error(ValidationError, 'bundled'):
    read_structure('9XYZ')

# Coordinates of another shape, and names of another length, raise errors.
with expect_error(ValidationError, 'systems by atoms'):
    Structure(np.zeros((2, 3)), (), (), (), ())._check()
with expect_error(ValidationError, 'one entry'):
    Structure(np.zeros((1, 2, 3)), ('N',), ('GLY',), (1,), ('A',))._check()

# A DCD file written by MDTraj reads back in angstrom as the systems of a structure.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    mdtraj = importlib.import_module('mdtraj')
    topology = mdtraj.Topology()
    residue = topology.add_residue('GLY', topology.add_chain(), resSeq=1)
    topology.add_atom('N', mdtraj.element.nitrogen, residue)
    topology.add_atom('CA', mdtraj.element.carbon, residue)
    coordinates = np.array([[[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]], [[0.1, 0.0, 0.0], [0.25, 0.0, 0.0]]])
    trajectory = mdtraj.Trajectory(coordinates, topology)
    trajectory[0].save_pdb(str(tmp_path / 'top.pdb'))
    trajectory.save_dcd(str(tmp_path / 'run.dcd'))
    frames = read_trajectory(tmp_path / 'run.dcd', tmp_path / 'top.pdb')
    assert np.allclose(frames.coordinates, coordinates * 10.0, rtol=0, atol=0.01)
    assert frames.atom_names == ('N', 'CA')
    assert frames.residue_names == ('GLY', 'GLY')

# A chain rebuilt from its own angles matches the read one within 0.01 angstrom after superposition.
structure = read_structure('1UBQ')
geometry = BackboneGeometry(structure).prepare()
positions = geometry.apply(geometry.angles_).positions_
deviation = chain_shape(positions[None], kind='rmsd', kind_params={'reference': structure.coordinates[0]}).values
assert deviation[0] < 0.01

# Angles of another length raise an error.
geometry = BackboneGeometry(read_structure('1L2Y')).prepare()
with expect_error(ValidationError, '38 angles'):
    geometry.apply(np.zeros(4))

# A structure of two chains raises an error.
structure = Structure(np.zeros((1, 2, 3)), ('N', 'N'), ('GLY', 'GLY'), (1, 1), ('A', 'B'))
with expect_error(ValidationError, 'one chain'):
    BackboneGeometry(structure).prepare()

# A rebuild shows no warning of Biopython's vectors, and that another warning stays visible.
geometry = BackboneGeometry(read_structure('1L2Y')).prepare()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    geometry.apply(geometry.angles_)
    warnings.warn("'where' used elsewhere", UserWarning, stacklevel=1)
assert [str(item.message) for item in caught] == ["'where' used elsewhere"]

# The scale runs from 0 at arginine to 1 at isoleucine over twenty amino acids.
scale = read_kyte_doolittle_scale()
assert len(scale) == 20
assert min(scale.values()) == scale['ARG'] == 0.0
assert max(scale.values()) == scale['ILE'] == 1.0

# `RD` is 0 for an observed distribution equal to the theoretical one, and 1 for a uniform one.
structure = read_structure('1L2Y')
result = fuzzy_oil_drop_measures(structure=structure)
ideal = fuzzy_oil_drop_measures(structure.effective_atoms[:1], structure=structure, observed=result.theoretical[0])
assert np.allclose(ideal.values[0], 0.0, rtol=0, atol=1e-12)
uniform = fuzzy_oil_drop_measures(structure.effective_atoms[:1], structure=structure, observed=result.uniform)
assert np.allclose(uniform.values[0], 1.0, rtol=0, atol=1e-12)

# The profile sets the three distributions, each with a sum of one.
result = fuzzy_oil_drop_measures(structure=read_structure('1L2Y'), kind='profile')
assert result.values is None
assert np.allclose(result.theoretical.sum(axis=1), 1.0, rtol=1e-6, atol=1e-12)
assert np.allclose(result.observed.sum(axis=1), 1.0, rtol=1e-6, atol=1e-12)
assert np.allclose(result.uniform.sum(), 1.0, rtol=1e-6, atol=1e-12)

# A distribution built by Eq.
structure = read_structure('1L2Y')
theoretical = fuzzy_oil_drop_measures(structure=structure).theoretical[0]
complement = (theoretical.max() - theoretical) / (theoretical.max() - theoretical).sum()
profile = theoretical + 0.5 * complement
factor = fuzzy_oil_drop_measures(
    structure.effective_atoms[:1],
    structure=structure,
    kind='environment-factor',
    observed=profile / profile.sum(),
).values[0]
assert np.allclose(factor, 0.5, rtol=0, atol=1e-3)

# The curves of Fig. 1.41 give its `K = 0.5` and, within reading error, the `RD = 0.7` of Fig. 1.40.
figure = {'_read_theoretical': lambda positions: FIGURE_THEORETICAL / FIGURE_THEORETICAL.sum()}
with mock.patch.dict(globals(), figure):
    count = len(FIGURE_THEORETICAL)
    numbers = tuple(range(count))
    structure = Structure(np.zeros((1, count, 3)), ('CA',) * count, ('GLY',) * count, numbers, ('A',) * count)
    observed = FIGURE_OBSERVED / FIGURE_OBSERVED.sum()
    factor = fuzzy_oil_drop_measures(structure=structure, kind='environment-factor', observed=observed).values[0]
    assert np.allclose(factor, 0.5, rtol=0, atol=0.02)
    distance = fuzzy_oil_drop_measures(structure=structure, observed=observed).values[0]
    assert np.allclose(distance, 0.7, rtol=0, atol=0.1)

# The native `RD` of ubiquitin is lower than that of its chain with all phi -120 and psi 130.
structure = read_structure('1UBQ')
geometry = BackboneGeometry(structure).prepare()
native = fuzzy_oil_drop_measures(structure=structure).values[0]
angles = np.full(geometry.angles_.size, -120.0)
angles[angles.size // 2 :] = 130.0
positions = geometry.apply(angles).read_effective_atoms()
extended = fuzzy_oil_drop_measures(positions[None], structure=structure).values[0]
assert native < extended

# A residue outside the scale raises an error with its name, its chain and number, and the scale.
structure = read_structure('1L2Y')
names = tuple(
    'SEP' if number == 5 else name
    for name, number in zip(structure.residue_names, structure.residue_numbers, strict=True)
)
changed = dataclasses.replace(structure, residue_names=names)
with expect_error(AnalysisError, r'SEP at number 5 of chain A is not on the Kyte-Doolittle scale'):
    fuzzy_oil_drop_measures(structure=changed)

# An unknown kind, a cutoff of zero, and positions of another shape raise errors.
structure = read_structure('1L2Y')
with expect_error(AnalysisError, 'waist'):
    fuzzy_oil_drop_measures(structure=structure, kind='waist')
with expect_error(AnalysisError, 'cutoff'):
    fuzzy_oil_drop_measures(structure=structure, cutoff=0.0)
with expect_error(AnalysisError, 'residues'):
    fuzzy_oil_drop_measures(np.zeros((1, 3, 3)), structure=structure)
