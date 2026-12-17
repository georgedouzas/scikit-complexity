"""Measure the entropy of series, symbols, and fields."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import special, stats

from .._tags import AnalysisTags, Tags, carry_tags
from ..enums import TieKind
from ..errors import AnalysisError
from ..types import Array, check_random_state
from ._base import SNAPSHOT_DIMENSIONS, _check_choice, _get_kind_params, _read_fields, _read_series, _validate_source
from ._utils import load_module
from .types import DataSource

MEASURES = ('shannon', 'renyi', 'tsallis')
BLOCK_MEASURES = ('shannon', 'renyi')
KINDS: dict[str, dict[str, object]] = {
    'shannon': {'base': 2.0, 'probabilities': False},
    'renyi': {'order': 2.0, 'base': 2.0, 'probabilities': False},
    'tsallis': {'order': 2.0, 'probabilities': False},
    'cd': {'c': 1.0, 'd': 1.0, 'probabilities': False},
    'block': {'dimension': 3, 'base': 2.0, 'measure': 'shannon', 'order': 2.0},
    'rate': {'dimension': 3, 'base': 2.0, 'measure': 'shannon', 'order': 2.0},
    'excess': {'dimension': 3, 'base': 2.0, 'measure': 'shannon', 'order': 2.0},
    'lempel-ziv': {'normalize': True},
    'permutation': {'dimension': 3, 'delay': 1, 'normalize': True, 'measure': 'shannon', 'order': 2.0, 'ties': 'first'},
    'sample': {'dimension': 3, 'tolerance': 0.2},
    'approximate': {'dimension': 3, 'tolerance': 0.2},
    'multiscale': {'dimension': 3, 'tolerance': 0.2, 'scales': tuple(range(1, 11))},
    'spectral': {'dt': 1.0, 'normalize': True},
    'ensemble': {'reference': None},
}


@dataclass(frozen=True)
class EntropyResult:
    """A result of `entropy`, the entropy of series or of the frames of a field.

    It holds one entropy per series or frame, with the divergence from a reference law for an ensemble, such as 1 bit
    for a series that takes two values equally often. It reports the disorder of a heart rate, a written text, and the
    configurations of a lattice.

    Read more in the user guide, under Analyse.

    Args:
        labels:
            The label of every series, or of the field.

        entropy:
            One entropy per series or frame, with one column per block length for `'block'` and per scale for
            `'multiscale'`.

        divergence:
            The divergence in bits of the outcomes of every frame of an ensemble from the reference law, or `None`
            for kinds other than `'ensemble'`.

        error:
            The expected divergence of a sample of the reference law of the ensemble's size, `(k - 1) / (2 n ln 2)`
            for `k` outcomes and `n` runs, below which a divergence is sampling noise, or `None` for kinds other than
            `'ensemble'`.

    See Also:
        entropy: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import entropy
        >>> entropy([0, 0, 1, 1] * 100, kind='excess', kind_params={'dimension': 4}).entropy.round(3).tolist()
        [2.0]
    """

    labels: list[str]
    entropy: Array
    divergence: Array | None = None
    error: float | None = None


@carry_tags(
    Tags(
        'analysis',
        analysis_tags=AnalysisTags('series', kinds={'ensemble': 'ensemble'}),
        extras=frozenset({'analysis'}),
    ),
)
def entropy(
    source: DataSource,
    *,
    kind: str = 'shannon',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    random_state: int | np.random.Generator | None = None,
) -> EntropyResult:
    """Return the entropy of every series of a source, or of every frame of a field.

    Entropy measures how unpredictable values are, in bits, such as 1 bit for a series that takes two values equally
    often and 0 for a constant one. The kinds read symbols, patterns, or real values. It measures the disorder of a
    heart rate, a written text, and the configurations of a lattice.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, an array with one row per time and one column per series, the frames of a field, or the
            outcomes of an ensemble.

        kind:
            What to return. `'shannon'`, `'renyi'`, and `'tsallis'` give the entropy of the distribution of the
            symbols. `'cd'` gives the `(c, d)`-entropy of Hanel and Thurner in nats,
            `(e r / c) Σ Γ(1 + d, 1 - c ln p_i) - r` with `r = 1 / (1 - c + c d)` and the upper incomplete gamma
            function `Γ`, eq. 6.59 of Thurner, Hanel, and Klimek (2018). It is `1 + H` for the Shannon entropy `H` in
            nats at `(1, 1)`, eq. 6.61, and `(S_q + 1) / q` for the Tsallis entropy `S_q` at `(q, 0)`, eq. 6.62. Its
            exponents lie in `0 < c <= 1`, as Theorem 1 of the book proves, while the box of eq. 6.57 misprints
            `0 <= c < 1`. `'block'`, `'rate'`, and `'excess'` give the block entropies `S_0` to `S_m`, the entropy
            rate, and the excess entropy of the blocks of up to `dimension` symbols, or of square patches of a field,
            in their Shannon or Rényi `measure`. The rate is `S_m - S_{m-1}` at `m = dimension`, and the excess
            entropy `S_m - m` times the rate. The Rényi rate of order 0 counts every word seen, so it needs every
            allowed word of length `dimension` to appear, and the rate of order `inf` reads one word frequency, so it
            is noisy.
            `'lempel-ziv'` gives the number of new phrases of the LZ76 parsing. `'permutation'` gives the entropy of the
            ordinal patterns of length `dimension`, or of the windows `(columns, rows)` of a field. `'sample'` and
            `'approximate'` give the regularity of patterns of length `dimension`, close within `tolerance` standard
            deviations. `'multiscale'` gives the sample entropy of the means of windows that do not overlap, of every
            scale of `scales`. `'spectral'` gives the Shannon entropy of the normalized periodogram. `'ensemble'` gives
            the Shannon entropy in bits of the outcomes of an ensemble at every frame, and their Kullback-Leibler
            divergence from the `reference` law, as in the H theorem. The ensemble has one row per run and one column
            per frame of integer outcomes, such as a scorer of `ensemble` gives.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `order` is the
            Rényi order or the Tsallis index, `c` and `d` the exponents of the `(c, d)`-entropy, with `0 < c <= 1`,
            `d > -1`, and `1 - c + c d > 0`, `base` the base of the logarithm, and `probabilities` whether every
            series is already a probability vector. `dimension` is the length of patterns, the largest block length,
            or the window `(columns, rows)` of a field, and `delay` the steps between the values of an ordinal
            pattern. `measure` is the entropy of the ordinal patterns, `'shannon'`, `'renyi'`, or `'tsallis'`, or of
            the blocks, `'shannon'` or `'renyi'`, with `order` the Rényi order of 0 or more or `inf`, and
            `ties` is `'first'` to rank equal values by position or `'random'` to rank them at random. `tolerance` is
            the largest distance of close patterns as a fraction of the standard deviation, `scales` the window lengths
            of the multiscale entropy, `normalize` whether to divide by the largest value, `dt` the time between
            samples of the spectral entropy, and `reference` the probability of every outcome under the reference law
            of an ensemble, such as the stationary law.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series, or the first field for a field.

        random_state:
            The seed or the generator of the random ranks of equal values.

    Returns:
        result:
            The entropy of every series or frame, and the divergence of an ensemble.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, a setting is out of range, or the outcomes
            of an ensemble lie outside the reference law.

    See Also:
        information: Gives the information among series.
        complexity: Places series on the complexity and entropy plane of Rosso.

    Examples:
        >>> from skcomplex.core.analysis import entropy
        >>> entropy([0.5, 0.25, 0.125, 0.125], kind='cd', kind_params={'probabilities': True}).entropy.round(3).tolist()
        [2.213]
        >>> entropy([0, 1] * 500, kind='rate', kind_params={'measure': 'renyi', 'order': 2}).entropy.round(3).tolist()
        [0.0]
    """
    _validate_source(entropy, source)
    params = _get_kind_params('entropy', kind, kind_params, KINDS)
    if kind == 'cd':
        _check_cd_exponents(params['c'], params['d'])
    if kind == 'permutation':
        _check_choice('entropy', 'measure', params['measure'], MEASURES)
        _check_choice('entropy', 'ties', params['ties'], TieKind)
    if kind in {'block', 'rate', 'excess'}:
        _check_block_measure(params['measure'], params['order'])
    dimension = params.get('dimension', 1)
    if isinstance(dimension, tuple) and kind != 'permutation':
        error_msg = (
            f'entropy has the window dimension={dimension!r}, which only the permutation kind reads. Use one length.'
        )
        raise AnalysisError(error_msg)
    sizes = dimension if isinstance(dimension, tuple) else (dimension,)
    if any(int(size) < 1 for size in sizes) or params.get('delay', 1) < 1:
        error_msg = f'entropy has dimension={dimension!r} and delay={params.get("delay", 1)!r}. Use 1 or more.'
        raise AnalysisError(error_msg)
    if kind == 'ensemble' and params['reference'] is None:
        error_msg = "entropy of kind ensemble needs the reference law. Set kind_params={'reference': ...}."
        raise AnalysisError(error_msg)
    if any(params.get(name, 1.0) <= 0 for name in ('tolerance', 'base', 'dt')):
        error_msg = f'entropy has the settings {params!r}. Use a positive tolerance, base, and dt.'
        raise AnalysisError(error_msg)
    if kind == 'ensemble':
        return _ensemble_entropy(source, np.asarray(params['reference'], dtype=float))
    if isinstance(dimension, tuple):
        name = variables[0] if variables else None
        frames = _read_fields(source, name)
        values = frames[None] if frames.ndim == SNAPSHOT_DIMENSIONS else frames
        labels = [name or 'field']
        items = list(values)
    else:
        series = _read_series(source, variables)
        labels = series.labels
        items = list(series.values.T)
    result = np.asarray([_compute(item, kind, params, random_state) for item in items], dtype=float)
    return EntropyResult(labels, result)


def _ensemble_entropy(source: DataSource, law: Array) -> EntropyResult:
    """Return the entropy of every frame of an ensemble.

    Its divergence from the reference law is returned too.
    """
    values = np.asarray(source, dtype=np.int64)
    if values.min() < 0 or values.max() >= law.size:
        error_msg = f'Outcomes must lie between 0 and {law.size - 1}, the outcomes of the reference law.'
        raise AnalysisError(error_msg)
    histograms = [np.bincount(frame, minlength=law.size) / frame.size for frame in values.T]
    return EntropyResult(
        ['ensemble'],
        np.asarray([_shannon(histogram, probabilities=True) for histogram in histograms]),
        np.asarray([stats.entropy(histogram, law, base=2) for histogram in histograms]),
        float((np.count_nonzero(law) - 1) / (2 * values.shape[0] * np.log(2))),
    )


def _compute(
    values: npt.NDArray[np.generic],
    kind: str,
    params: dict[str, Any],
    random_state: int | np.random.Generator | None,
) -> float | Array:
    """Return the entropy of one series or one frame."""
    if kind in {*MEASURES, 'cd'}:
        return _compute_distribution(values, kind, params)
    if kind in {'block', 'rate', 'excess'}:
        return _compute_blocks(values, kind, params)
    if kind == 'lempel-ziv':
        _, codes = np.unique(np.asarray(values).ravel(), return_inverse=True)
        antropy = load_module('antropy', 'entropy')
        return float(antropy.lziv_complexity(codes.astype(np.int64), normalize=params['normalize']))
    if kind == 'permutation':
        return _compute_permutation(values, params, random_state)
    return _compute_regularity(np.ascontiguousarray(values, dtype=float), kind, params)


def _compute_distribution(values: npt.NDArray[np.generic], kind: str, params: dict[str, Any]) -> float:
    """Return the Shannon, Rényi, Tsallis, or (c, d) entropy of symbols.

    The symbols may be a probability vector.
    """
    if kind == 'cd':
        return _cd_entropy(values, params['c'], params['d'], probabilities=params['probabilities'])
    if kind == 'renyi':
        return _renyi(values, params['order'], base=params['base'], probabilities=params['probabilities'])
    if kind == 'tsallis':
        return _tsallis(values, params['order'], probabilities=params['probabilities'])
    return _shannon(values, base=params['base'], probabilities=params['probabilities'])


def _compute_blocks(symbols: npt.NDArray[np.generic], kind: str, params: dict[str, Any]) -> float | Array:
    """Return the block entropies, the entropy rate, or the excess entropy of symbols."""
    max_m = int(params['dimension'])
    measure = (params['measure'], params['order'])
    if kind == 'block':
        return _block_entropies(symbols, max_m, measure, base=params['base'])
    if kind == 'rate':
        return _entropy_rate(symbols, max_m, measure, base=params['base'])
    return _excess_entropy(symbols, max_m, measure, base=params['base'])


def _compute_permutation(
    values: npt.NDArray[np.generic],
    params: dict[str, Any],
    random_state: int | np.random.Generator | None,
) -> float:
    """Return the entropy of the ordinal patterns of a series or of a field's windows."""
    dimension, delay = params['dimension'], params['delay']
    dx, dy = (dimension, 1) if isinstance(dimension, int) else dimension
    array = _break_ties(values, params['ties'], random_state)
    ordpy = load_module('ordpy', 'entropy')
    _, probabilities = ordpy.ordinal_distribution(array, dx=dx, dy=dy, taux=delay, tauy=delay)
    value = _measure_of(probabilities, params['measure'], params['order'])
    if params['normalize']:
        value /= _largest_measure(math.factorial(dx * dy), params['measure'], params['order'])
    return float(abs(value))


def _compute_regularity(array: Array, kind: str, params: dict[str, Any]) -> float | Array:
    """Return the sample, approximate, multiscale, or spectral entropy of a series.

    The series is real.
    """
    antropy = load_module('antropy', 'entropy')
    if kind == 'spectral':
        return float(antropy.spectral_entropy(array, sf=1 / params['dt'], method='fft', normalize=params['normalize']))
    dimension = int(params['dimension'])
    if kind == 'sample':
        return _sample(array, dimension, params['tolerance'])
    radius = _tolerance(array, params['tolerance'])
    if kind == 'approximate':
        return float(antropy.app_entropy(array, order=dimension, tolerance=radius))
    entropies = []
    for scale in params['scales']:
        count = array.size // scale
        coarse = np.ascontiguousarray(array[: count * scale].reshape(count, scale).mean(axis=1))
        entropies.append(antropy.sample_entropy(coarse, order=dimension, tolerance=radius))
    return np.asarray(entropies, dtype=float)


def _probabilities(items: Sequence[Hashable]) -> Array:
    """Return the empirical probabilities of distinct items."""
    counts = np.asarray(list(Counter(items).values()), dtype=float)
    return counts / counts.sum()


def _distribution(values: npt.ArrayLike, *, probabilities: bool) -> Array:
    """Return the nonzero probabilities of symbols, or of a probability vector."""
    p = np.asarray(values, dtype=float) if probabilities else _probabilities(list(np.asarray(values).ravel()))
    return p[p > 0]


def _shannon(values: npt.ArrayLike, *, base: float = 2.0, probabilities: bool = False) -> float:
    """Return the Shannon entropy of symbols, or of a probability vector."""
    return float(stats.entropy(_distribution(values, probabilities=probabilities), base=base))


def _renyi(values: npt.ArrayLike, order: float, *, base: float = 2.0, probabilities: bool = False) -> float:
    """Return the Rényi entropy `log(Σ p^a) / (1 - a)`.

    It is the Shannon entropy at order 1 and `-log max p` at `inf`.
    """
    p = _distribution(values, probabilities=probabilities)
    if order == 1:
        return _shannon(p, base=base, probabilities=True)
    if math.isinf(order):
        return float(-np.log(p.max()) / np.log(base))
    return float(np.log(np.sum(p**order)) / (1 - order) / np.log(base))


def _tsallis(values: npt.ArrayLike, index: float, *, probabilities: bool = False) -> float:
    """Return the Tsallis entropy `(1 - Σ p^q) / (q - 1)`.

    It is the Shannon entropy in nats at index 1.
    """
    p = _distribution(values, probabilities=probabilities)
    if index == 1:
        return _shannon(p, base=math.e, probabilities=True)
    return float((1 - np.sum(p**index)) / (index - 1))


def _check_cd_exponents(c: float, d: float) -> None:
    """Raise an error for exponents outside the range of the (c, d) classes."""
    if 0 < c <= 1 and d > -1 and 1 - c + c * d > 0:
        return
    error_msg = (
        f'entropy of kind cd has c={c!r} and d={d!r}. Use exponents with 0 < c <= 1, d > -1, and 1 - c + c d > 0.'
    )
    raise AnalysisError(error_msg)


def _check_block_measure(measure: str, order: float) -> None:
    """Raise an error for a block measure or a Rényi order the block kinds do not read."""
    if measure not in BLOCK_MEASURES:
        error_msg = (
            f'entropy of the block kinds has measure={measure!r}. Use one of {", ".join(BLOCK_MEASURES)}, since the '
            'Tsallis entropy has no rate of this form.'
        )
        raise AnalysisError(error_msg)
    if order < 0:
        error_msg = f'entropy of the block kinds has order={order!r}. Use a Rényi order of 0 or more, or inf.'
        raise AnalysisError(error_msg)


def _cd_entropy(values: npt.ArrayLike, c: float, d: float, *, probabilities: bool = False) -> float:
    """Return the (c, d)-entropy of symbols or of probabilities in nats.

    It is `(e r / c) Σ Γ(1 + d, 1 - c ln p) - r` with `r = 1 / (1 - c + c d)`.
    """
    p = _distribution(values, probabilities=probabilities)
    r = 1 / (1 - c + c * d)
    upper = special.gamma(1 + d) * special.gammaincc(1 + d, 1 - c * np.log(p))
    return float(math.e * r / c * np.sum(upper) - r)


def _block_entropy(symbols: npt.ArrayLike, m: int, measure: tuple[str, float], *, base: float = 2.0) -> float:
    """Return the Shannon or Rényi entropy of the blocks of `m` consecutive symbols.

    For lattices, the blocks are square patches of side `m`.
    """
    array = np.asarray(symbols)
    if m == 0:
        return 0.0
    windows = np.lib.stride_tricks.sliding_window_view(array, (m,) * array.ndim)
    blocks = windows.reshape(-1, m**array.ndim)
    return _measure_of(_probabilities([block.tobytes() for block in blocks]), *measure) / math.log2(base)


def _block_entropies(
    symbols: npt.ArrayLike,
    max_m: int,
    measure: tuple[str, float] = ('shannon', 1.0),
    *,
    base: float = 2.0,
) -> Array:
    """Return the block entropies `S_0` to `S_max_m` of a measure and its order."""
    return np.asarray([_block_entropy(symbols, m, measure, base=base) for m in range(max_m + 1)])


def _entropy_rate(
    symbols: npt.ArrayLike,
    max_m: int,
    measure: tuple[str, float] = ('shannon', 1.0),
    *,
    base: float = 2.0,
) -> float:
    """Return the entropy rate, the limit of `S_m - S_{m-1}`.

    It is estimated at the largest block length.
    """
    entropies = _block_entropies(symbols, max_m, measure, base=base)
    return float(max(entropies[-1] - entropies[-2], 0.0))


def _excess_entropy(
    symbols: npt.ArrayLike,
    max_m: int,
    measure: tuple[str, float] = ('shannon', 1.0),
    *,
    base: float = 2.0,
) -> float:
    """Return the excess entropy `S_m - m s` at the largest block length."""
    entropies = _block_entropies(symbols, max_m, measure, base=base)
    return float(entropies[-1] - max_m * max(entropies[-1] - entropies[-2], 0.0))


def _break_ties(values: npt.ArrayLike, ties: str, random_state: int | np.random.Generator | None) -> Array:
    """Return values with ties kept in order, or broken by random offsets.

    The offsets stay below a quarter of the smallest gap.
    """
    array = np.asarray(values, dtype=float)
    if ties == 'first':
        return array
    gaps = np.diff(np.unique(array))
    scale = gaps.min() / 4 if gaps.size else 1.0
    return array + check_random_state(random_state).uniform(0, scale, array.shape)


def _measure_of(probabilities: Array, measure: str, order: float) -> float:
    """Return the Shannon or Rényi entropy in bits, or the Tsallis entropy.

    The entropies are those of probabilities.
    """
    if measure == 'renyi':
        return _renyi(probabilities, order, probabilities=True)
    if measure == 'tsallis':
        return _tsallis(probabilities, order, probabilities=True)
    return _shannon(probabilities, probabilities=True)


def _largest_measure(outcomes: int, measure: str, order: float) -> float:
    """Return the entropy of the uniform law on a number of outcomes."""
    if measure == 'tsallis':
        return _tsallis(np.full(outcomes, 1 / outcomes), order, probabilities=True)
    return math.log2(outcomes)


def _tolerance(array: Array, tolerance: float) -> float:
    """Return the tolerance as a fraction of the standard deviation of a series."""
    return float(tolerance * array.std())


def _sample(values: npt.ArrayLike, dimension: int, tolerance: float) -> float:
    """Return the sample entropy `-ln(A / B)` of a series.

    The tolerance is a fraction of its deviation.
    """
    array = np.ascontiguousarray(values, dtype=float)
    radius = _tolerance(array, tolerance)
    return float(load_module('antropy', 'entropy').sample_entropy(array, order=dimension, tolerance=radius)) + 0.0
