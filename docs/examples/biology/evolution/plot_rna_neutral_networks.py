"""
# RNA neutral networks

Each RNA sequence folds into a secondary structure, and point mutations connect sequences. A neutral network is a set of
sequences of one structure that point mutations join. A walker that accepts only mutations that keep the structure
drifts far through sequence space while its phenotype stays fixed, as Raman (2021 §13.2) describes for genotype spaces.
"""

# %%
# Eight walkers of length 30 start on one sequence, and each proposes one point mutation per unit of time. The default
# blueprint shows one row per walker and one column per site, with one color per base. The rows start identical and
# come apart as the walkers drift.

import itertools
import sys
import tempfile
import warnings
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from rerun.chunk import RrdReader
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from scipy.stats import spearmanr

from shared.biology.sequences import SequenceSamplingInteraction
from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError, MissingExtraError, ValidationError
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import IntArray, Observable, check_random_state

EXTRA = 'biology-rna'


FOLD_CACHE = 2**18


BASES = 'ACGU'


LAST_BASE = len(BASES) - 1


START = 'GGGGAAACCCCAUCGAUAGCGGGAAACCGC'


TARGET = '((((...)))).......((((....))))'


REGIMES = ('neutral', 'adaptive')


class NucleotideElement(Element):
    """Site of an RNA sequence that holds one base.

    Args:
        label:
            The label of the element.

        base:
            The base of the site.

        space:
            The lattice whose sites hold one base each, or `None` for one site.
    """

    _visual = ('image', {'low': 0.0, 'high': float(LAST_BASE)})

    def __init__(
        self,
        label: str,
        base: Annotated[str | IntArray, FiniteEnumeratedSet(list(BASES))] = 'A',
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.base = base


@lru_cache(maxsize=FOLD_CACHE)
def fold_sequence(sequence: str) -> tuple[str, float]:
    """Return the minimum free energy secondary structure of an RNA sequence.

    It also returns its energy, at 37 °C, memoised.

    Args:
        sequence:
            The sequence over the letters `ACGU`.

    Returns:
        fold:
            The structure in dot-bracket notation and its free energy in kcal/mol.

    Raises:
        MissingExtraError:
            The extra `biology-rna` is not installed.
    """
    structure, energy = load_extra('RNA', EXTRA, f'The system {SYSTEM}').fold_compound(sequence).mfe()
    return str(structure), float(energy)


def read_base_pair_distance(first: str, second: str) -> int:
    """Return the number of base pairs that only one of two secondary structures holds.

    The structures have one length.

    Args:
        first:
            The first structure in dot-bracket notation.

        second:
            The second structure in dot-bracket notation.

    Returns:
        distance:
            The base-pair distance.

    Raises:
        MissingExtraError:
            The extra `biology-rna` is not installed.
    """
    return int(load_extra('RNA', EXTRA, f'The system {SYSTEM}').bp_distance(first, second))


def read_plane_layout(structure: str) -> npt.NDArray[np.float64]:
    """Return the positions in a plane of the bases of a secondary structure.

    The positions follow the simple layout of ViennaRNA.

    Args:
        structure:
            The structure in dot-bracket notation.

    Returns:
        positions:
            One row of two coordinates per base.

    Raises:
        MissingExtraError:
            The extra `biology-rna` is not installed.
    """
    layout = load_extra('RNA', EXTRA, f'The system {SYSTEM}').simple_xy_coordinates(structure)
    return np.array([[point.X, point.Y] for point in layout[: len(structure)]], dtype=float)


def read_sequence(row: np.ndarray) -> str:
    """Return the sequence of a row of indices of bases.

    Args:
        row:
            The indices of the bases.

    Returns:
        sequence:
            The sequence over the letters `ACGU`.
    """
    return ''.join(BASES[int(value)] for value in row)


def mutate_point(row: np.ndarray, random: np.random.Generator) -> np.ndarray:
    """Return a row of indices of bases with one random site mutated.

    The base at the site is replaced by one of the other three.

    Args:
        row:
            The indices of the bases, which the function changes.

        random:
            The random generator.

    Returns:
        row:
            The row after the mutation.
    """
    site = random.integers(row.size)
    row[site] = (row[site] + random.integers(1, len(BASES))) % len(BASES)
    return row


class RNANeutralNetworksSystem(BaseSystem):
    """Walkers of RNA sequences at temperature zero.

    They take one proposed point mutation per unit of time.

    In the `'neutral'` regime a mutation is accepted when the minimum free energy fold of the sequence stays on the
    target. In the `'adaptive'` regime a mutation is accepted when the base-pair distance between the fold and the
    target does not grow. The neighbours of the visited sequences give the robustness and evolvability of Raman (2021
    §13.3) through `neutral_network`. The folds come from ViennaRNA at 37 °C with its default energy parameters. Every
    walker records its score as `walk.score`. The system has the lattice `walkers` of the state `base`.

    Args:
        walkers:
            The number of walkers, the rows of the lattice.

        length:
            The length of the sequences, the columns of the lattice.

        start:
            The sequence every walker starts on, or `None` for random sequences.

        target:
            The target structure in dot-bracket notation, of the length of the sequences.

        regime:
            `'neutral'` or `'adaptive'`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random starting sequences.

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
            The extra `biology-rna` is not installed.

        ValidationError:
            The regime is unknown, or the start or the target does not have the length of the sequences.

    References:
        - Raman 2021
        - Wagner 2008
        - Lorenz et al. 2011
    """

    _topics = ('rna', 'genotype networks', 'neutral networks', 'robustness', 'evolvability', 'monte carlo')
    _extras = ('biology-rna',)

    def __init__(
        self,
        *,
        walkers: int = 8,
        length: int = 30,
        start: str | None = START,
        target: str = TARGET,
        regime: str = 'neutral',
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
        self.walkers = walkers
        self.length = length
        self.start = start
        self.target = target
        self.regime = regime

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.regime not in REGIMES:
            error_msg = (
                f'RNANeutralNetworksSystem {self.label!r}: unknown regime {self.regime!r}. Use one of '
                f'{", ".join(REGIMES)}.'
            )
            raise ValidationError(error_msg)
        if len(self.target) != self.length or (self.start is not None and len(self.start) != self.length):
            error_msg = (
                f'RNANeutralNetworksSystem {self.label!r}: the start {self.start!r} and the target {self.target!r} '
                f'must have the length {self.length} of the '
                'sequences.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _score_row(target: str, regime: str, row: np.ndarray) -> float:
        """Return the score of a sequence.

        The score is off the target in the neutral regime and the distance in the adaptive one.
        """
        fold = fold_sequence(read_sequence(row))[0]
        return float(fold != target) if regime == 'neutral' else float(read_base_pair_distance(fold, target))

    def _build_system(self) -> System:
        """Return the system of walkers of RNA sequences."""
        load_extra('RNA', 'biology-rna', f'The system {'rna_neutral_networks'}')
        if self.start is None:
            bases = check_random_state(self.random_state).integers(0, len(BASES), size=(self.walkers, self.length))
        else:
            bases = np.tile([BASES.index(letter) for letter in self.start], (self.walkers, 1))
        return System(
            self.label,
            elements=[
                NucleotideElement(
                    'walkers',
                    base=bases,
                    space=LatticeSpace((self.walkers, self.length), boundary='fixed'),
                ),
            ],
            interactions=[
                SequenceSamplingInteraction(
                    'walk',
                    target='walkers',
                    state='base',
                    objective=partial(self._score_row, self.target, self.regime),
                    move=mutate_point,
                    intensity=float('inf'),
                ),
            ],
        )


KINDS = (
    'network',
    'genotype-robustness',
    'genotype-evolvability',
    'phenotype-robustness',
    'phenotype-evolvability',
)


@dataclass(frozen=True)
class NeutralNetworkResult:
    """Neutral networks, robustness, or evolvability of the sequences of a source.

    Args:
        genotypes:
            The sequences of the source, in an array of their shape without the letters.

        values:
            For a genotype kind, one value per sequence of the source. For a phenotype kind, the value of every
            phenotype of the source, by key. `None` for `'network'`.

        networks:
            For the kind `'network'`, the graph per phenotype of the sequences of the source that one point mutation
            joins, or `None` for the other kinds.
    """

    genotypes: np.ndarray
    values: np.ndarray | dict[Hashable, float] | None = None
    networks: dict[Hashable, nx.Graph] | None = None


def neutral_network(
    source: object,
    *,
    phenotype_of: Callable[[str], Hashable],
    kind: str = 'network',
    alphabet: Sequence[str] = 'ACGU',
    state: str | None = None,
) -> NeutralNetworkResult:
    """Return the neutral networks of a map from sequences to phenotypes.

    It returns their robustness and evolvability instead on request.

    The neighbours of a genotype are the sequences one point mutation away. Its robustness is the number of its
    neighbours of the same phenotype, and its evolvability the number of different phenotypes among its neighbours. The
    robustness of a phenotype is the mean robustness of its genotypes, and its evolvability the number of different
    phenotypes among the neighbours of all its genotypes. The definitions follow Wagner (2008), as Raman (2021, §13.3)
    states them, so the phenotype of a genotype itself counts when a neighbour has it.

    Args:
        source:
            A trajectory whose lattice state holds one sequence per row, an array of strings, or an array of letters
            on its last axis.

        phenotype_of:
            The function from a sequence to a phenotype key.

        kind:
            `'network'`, `'genotype-robustness'`, `'genotype-evolvability'`, `'phenotype-robustness'`, or
            `'phenotype-evolvability'`.

        alphabet:
            The letters of the sequences.

        state:
            The dotted name of the lattice state of a trajectory that holds one sequence per row, or `None` for the
            first state.

    Returns:
        result:
            The sequences, and the networks or the values of the kind.

    Raises:
        AnalysisError:
            The kind is unknown, the mapping is not callable, or a sequence holds a letter outside the alphabet.
    """
    if kind not in KINDS:
        error_msg = f'neutral_network has kind={kind!r}. Use one of {", ".join(KINDS)}.'
        raise AnalysisError(error_msg)
    if not callable(phenotype_of):
        error_msg = f'neutral_network reads a function from sequences, not {phenotype_of!r}.'
        raise AnalysisError(error_msg)
    genotypes = _read_sequences(source, state)
    foreign = {letter for sequence in genotypes.flat for letter in sequence} - set(alphabet)
    if foreign:
        error_msg = f'The sequences hold the letters {sorted(foreign)}, which the alphabet {alphabet} lacks.'
        raise AnalysisError(error_msg)
    if kind == 'network':
        networks = {key: _network(items, alphabet) for key, items in _by_phenotype(genotypes, phenotype_of).items()}
        return NeutralNetworkResult(genotypes, networks=networks)
    values: np.ndarray | dict[Hashable, float]
    if kind == 'genotype-robustness':
        values = np.vectorize(lambda item: _robustness(item, phenotype_of, alphabet), otypes=[float])(genotypes)
    elif kind == 'genotype-evolvability':
        values = np.vectorize(
            lambda item: float(len(_neighbouring_phenotypes(item, phenotype_of, alphabet))),
            otypes=[float],
        )(genotypes)
    elif kind == 'phenotype-robustness':
        values = {
            key: float(np.mean([_robustness(item, phenotype_of, alphabet) for item in items]))
            for key, items in _by_phenotype(genotypes, phenotype_of).items()
        }
    else:
        values = {
            key: float(
                len(set().union(*(_neighbouring_phenotypes(item, phenotype_of, alphabet) for item in items))),
            )
            for key, items in _by_phenotype(genotypes, phenotype_of).items()
        }
    return NeutralNetworkResult(genotypes, values=values)


def _read_sequences(source: object, state: str | None) -> np.ndarray:
    """Return the sequences of a trajectory or an array.

    The array holds strings, or letters on its last axis.
    """
    if isinstance(source, TrajectoryResult):
        name = state if state is not None else source.problem.states.names[0]
        source = source.get_lattice(name)
    array = np.asarray(source)
    if array.dtype.kind in 'USO' and len(array.flat[0]) > 1:
        return array.astype(object)
    return np.apply_along_axis(lambda row: ''.join(map(str, row)), -1, array).astype(object)


def _neighbours(sequence: str, alphabet: Sequence[str]) -> Iterator[str]:
    """Yield the sequences one point mutation away from a sequence."""
    for site, letter in itertools.product(range(len(sequence)), alphabet):
        if sequence[site] != letter:
            yield f'{sequence[:site]}{letter}{sequence[site + 1 :]}'


def _robustness(sequence: str, phenotype_of: Callable[[str], Hashable], alphabet: Sequence[str]) -> float:
    """Return the number of neighbours of a sequence of the same phenotype."""
    own = phenotype_of(sequence)
    return float(sum(phenotype_of(item) == own for item in _neighbours(sequence, alphabet)))


def _neighbouring_phenotypes(
    sequence: str,
    phenotype_of: Callable[[str], Hashable],
    alphabet: Sequence[str],
) -> set[Hashable]:
    """Return the different phenotypes among the neighbours of a sequence."""
    return {phenotype_of(item) for item in _neighbours(sequence, alphabet)}


def _by_phenotype(genotypes: np.ndarray, phenotype_of: Callable[[str], Hashable]) -> dict[Hashable, list[str]]:
    """Return the different sequences of the source by their phenotype."""
    groups: dict[Hashable, list[str]] = {}
    for sequence in dict.fromkeys(genotypes.flat):
        groups.setdefault(phenotype_of(sequence), []).append(sequence)
    return groups


def _network(genotypes: list[str], alphabet: Sequence[str]) -> nx.Graph:
    """Return the graph of some sequences that one point mutation joins."""
    graph = nx.Graph()
    graph.add_nodes_from(genotypes)
    present = set(genotypes)
    graph.add_edges_from(
        (item, other) for item in genotypes for other in _neighbours(item, alphabet) if other in present
    )
    return graph


SYSTEM = 'rna_neutral_networks'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = RNANeutralNetworksSystem(random_state=0).prepare().simulate(observers=[observer], horizon=299)

# %%
# Drift, robustness, and evolvability
# -----------------------------------
# The Hamming distance from the start grows while every sequence keeps the target fold. Wagner's genotype robustness is
# the number of neighbours of a sequence with the same fold, and its evolvability the number of other folds among its
# neighbours. Pooled over the walkers and every tenth frame, the two correlate negatively, as Wagner found.


def fold_of(sequence):
    """Return the structure of a sequence."""
    return fold_sequence(sequence)[0]


letters = trajectory.get_lattice('walkers.base')
sequences = np.array([[''.join(row) for row in frame] for frame in letters], dtype=object)
distances = (letters != letters[0]).sum(axis=2)
samples = sequences[::10]
robustness = neutral_network(samples, phenotype_of=fold_of, kind='genotype-robustness').values.ravel()
evolvability = neutral_network(samples, phenotype_of=fold_of, kind='genotype-evolvability').values.ravel()
correlation = spearmanr(robustness, evolvability).statistic

fig, (drift, trade) = plt.subplots(1, 2, figsize=(11, 4))
drift.plot(trajectory.times, distances, color='0.7', linewidth=0.8)
drift.plot(trajectory.times, distances.mean(axis=1), color='C0', label='mean of the walkers')
drift.set_xlabel('time')
drift.set_ylabel('Hamming distance from the start')
drift.set_title('The walkers drift on one fold')
drift.legend()
trade.scatter(robustness, evolvability, s=8, alpha=0.5)
trade.set_xlabel('genotype robustness')
trade.set_ylabel('genotype evolvability')
trade.set_title(f'Spearman correlation {correlation:.2f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; a neutral walk keeps the fold while an adaptive one approaches
# it, robustness and evolvability correlate negatively, the analysis gives the known values of a toy map, and a missing
# extra is named.


def _sequences(trajectory):
    """Return the sequence of every walker at every frame."""
    return [[''.join(row) for row in frame] for frame in trajectory.get_lattice('walkers.base')]


def _run(until=300, **arguments):
    """Return a trajectory of the system."""
    return RNANeutralNetworksSystem(**arguments, random_state=0).prepare().simulate(horizon=until)


def _toy(kind):
    """Return the neutral network result of the binary sequences of length 4 mapped to their first letter."""
    genotypes = [''.join(letters) for letters in itertools.product('01', repeat=4)]
    return neutral_network(genotypes, phenotype_of=lambda sequence: sequence[0], kind=kind, alphabet='01')


check_system(RNANeutralNetworksSystem(random_state=0))
structure, energy = fold_sequence('GGGGAAACCCC')
assert structure == '((((...))))'
assert energy < 0
fold_sequence.cache_clear()
fold_sequence('GGGGAAACCCC')
fold_sequence('GGGGAAACCCC')
assert fold_sequence.cache_info().hits == 1
assert read_base_pair_distance('((((...))))', '((((...))))') == 0
assert read_base_pair_distance('((((...))))', '...........') == 4
positions = read_plane_layout('((((...))))')
assert positions.shape == (11, 2)
assert len(np.unique(positions, axis=0)) == 11

rng = np.random.default_rng(0)
row = rng.integers(0, 4, size=30).astype(float)
counts = np.zeros(3)
for _ in range(30000):
    proposal = mutate_point(row.copy(), rng)
    changed = np.flatnonzero(proposal != row)
    assert changed.size == 1
    counts[int((proposal[changed[0]] - row[changed[0]]) % 4) - 1] += 1
assert np.abs(counts / counts.sum() - 1 / 3).max() <= 0.01
assert read_sequence(np.array([0.0, 1.0, 2.0, 3.0])) == 'ACGU'

frames = _sequences(_run())
assert {fold_of(sequence) for frame in frames for sequence in frame} == {TARGET}
assert np.mean([sum(a != b for a, b in zip(sequence, START, strict=True)) for sequence in frames[-1]]) > 8
assert np.all(_run(until=50).get_values('walk.score') == 0)

run = _run(start=None, regime='adaptive')
scores = run.get_values('walk.score')
assert np.all(np.diff(scores, axis=0) <= 0)
assert scores[-1].mean() < scores[0].mean()
assert scores[-1].tolist() == [read_base_pair_distance(fold_of(sequence), TARGET) for sequence in _sequences(run)[-1]]

frames = np.array(frames, dtype=object)[::10]
robustness = neutral_network(frames, phenotype_of=fold_of, kind='genotype-robustness').values
evolvability = neutral_network(frames, phenotype_of=fold_of, kind='genotype-evolvability').values
assert spearmanr(robustness.ravel(), evolvability.ravel()).statistic < -0.4

analysis = neutral_network(_run(until=3, walkers=2), phenotype_of=fold_of, kind='network', state='walkers.base')
assert list(analysis.networks) == [TARGET]
assert START in analysis.networks[TARGET]

networks = _toy('network').networks
assert set(networks) == {'0', '1'}
for graph in networks.values():
    assert graph.number_of_nodes() == 8
    assert nx.number_connected_components(graph) == 1
assert set(_toy('genotype-robustness').values.tolist()) == {3.0}
assert set(_toy('genotype-evolvability').values.tolist()) == {2.0}
assert _toy('phenotype-robustness').values == {'0': 3.0, '1': 3.0}
assert _toy('phenotype-evolvability').values == {'0': 2.0, '1': 2.0}
result = neutral_network(
    np.array([['0', '1'], ['1', '1']]),
    phenotype_of=lambda sequence: sequence[0],
    kind='genotype-robustness',
    alphabet='01',
)
assert result.values.tolist() == [1.0, 1.0]
with expect_error(AnalysisError, 'X'):
    neutral_network(['AXGU'], phenotype_of=fold_of)
with expect_error(AnalysisError, 'waist'):
    neutral_network(['ACGU'], phenotype_of=fold_of, kind='waist')
with expect_error(AnalysisError, 'function'):
    neutral_network(['ACGU'], phenotype_of='fold')

with expect_error(ValidationError, 'regime'):
    RNANeutralNetworksSystem(regime='random', random_state=0).prepare()
with expect_error(ValidationError, 'length'):
    RNANeutralNetworksSystem(start='GGG', random_state=0).prepare()

hidden = sys.modules.get('RNA')
sys.modules['RNA'] = None
try:
    with expect_error(MissingExtraError, r"RNANeutralNetworksSystem.*pip install 'scikit-complexity\[biology-rna\]'"):
        RNANeutralNetworksSystem(random_state=0).prepare()
finally:
    sys.modules['RNA'] = hidden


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


def _streamed_frames():
    """Return the frames of the walker image that 8 walkers of length 30 stream over 40 steps."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'run.rrd'
        system = RNANeutralNetworksSystem(start='GGGGAAACCCCAUCGAUAGCGGGAAACCGC', random_state=0).prepare().system_
        system.set_params(random_state=0).prepare().simulate(
            observers=[RerunObserver('rna_neutral_networks', save_path=path)],
            horizon=40,
        )
        return _column_of(path, '/walkers/base', ':buffer')


streamed = _streamed_frames()
assert len(streamed) == 41
colors = set()
for frame in streamed:
    pixels = np.asarray(frame[0], dtype=np.uint8)
    assert pixels.size == 8 * 30 * 3
    colors |= {tuple(pixel) for pixel in pixels.reshape(-1, 3).tolist()}
assert len(colors) == 4
