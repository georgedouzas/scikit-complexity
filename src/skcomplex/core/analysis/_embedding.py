"""Embed series in delay coordinates."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..extras import load_extra
from ..types import Array, check_random_state
from ._base import _get_kind_params, _read_series, _validate_source
from ._information import _delayed_information, _symbolize
from .types import DataSource

KINDS: dict[str, dict[str, object]] = {
    'delay': {'dimension': None, 'threshold': 0.01},
    'false-nearest-neighbors': {'ratio': 10.0, 'escape': 2.0},
    'prediction': {'dimension': None, 'threshold': 0.01, 'horizons': 10, 'test': 0.5},
    'cross-mapping': {'dimension': None, 'threshold': 0.01, 'library_sizes': None, 'n_libraries': 20},
}
KEDM_PLATFORMS = 'Linux on x86_64 and macOS on arm64'
MIN_MAPPED_SERIES = 2


@dataclass(frozen=True)
class EmbeddingResult:
    """A result of `embedding`, the delayed copies of a series.

    It holds the delay, the dimension, the points made of delayed copies of a series, and the measures that chose
    them, the auto mutual information and the share of false neighbours. For prediction it holds the skill and the
    error at every horizon, and for cross mapping the skill of every ordered pair of series at every library size. It
    reports the rebuilt orbit of a heart beat, of a river flow, or of a price, how far ahead it can be predicted, and
    which of two coupled series drives the other.

    Read more in the user guide, under Analyse.

    Args:
        labels:
            The label of every series.

        delay:
            The delay in steps.

        dimension:
            The dimension, or `None` for `'false-nearest-neighbors'`.

        points:
            One row per delay vector of `'delay'`, or `None` for the other kinds.

        mutual_information:
            The auto mutual information at every delay from 0, or `None` when the delay is given or for
            `'cross-mapping'`.

        false_neighbors:
            The fraction of false nearest neighbours in every dimension from 1, or `None` when the dimension is given
            to a kind that reads it or for `'cross-mapping'`.

        horizons:
            The horizons of `'prediction'` in steps, from 1, or `None` for the other kinds.

        library_sizes:
            The library sizes of `'cross-mapping'` in time steps, or `None` for the other kinds.

        skill:
            The Pearson correlation of the predicted and the observed values at every horizon of `'prediction'`, or
            the array of `'cross-mapping'` whose entry `[i, j, k]` is the mean skill of estimating series `i` from the
            embedding of series `j` with the `k`-th library size, NaN for `i == j`, or `None` for the other kinds. A
            skill is NaN when a prediction is constant.

        error:
            The root mean squared error of the prediction at every horizon of `'prediction'`, or `None` for the other
            kinds.

    See Also:
        embedding: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import embedding
        >>> pair = np.sin(np.arange(1000)[:, None] / [5, 7])
        >>> embedding(pair, kind='cross-mapping', delay=1, kind_params={'dimension': 2}).library_sizes.tolist()
        [5, 9, 16, 29, 53, 95, 171, 308, 555, 1000]
    """

    labels: list[str]
    delay: int
    dimension: int | None = None
    points: Array | None = None
    mutual_information: Array | None = None
    false_neighbors: Array | None = None
    horizons: Array | None = None
    library_sizes: Array | None = None
    skill: Array | None = None
    error: Array | None = None


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series'), extras=frozenset({'analysis'})))
def embedding(
    source: DataSource,
    *,
    kind: str = 'delay',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    delay: int | None = None,
    max_delay: int = 100,
    max_dimension: int = 10,
    n_bins: int = 16,
    random_state: int | np.random.Generator | None = None,
) -> EmbeddingResult:
    """Return the points made of delayed copies of series, or what they predict.

    It builds the points `(x_t, x_{t+delay}, ..., x_{t+(dimension-1) delay})`, which rebuild the shape of the orbit of a
    system from one measured series, such as `[[0, 2], [1, 3], [2, 4]]` for `0, 1, 2, 3, 4` with delay 2. Without a
    delay it takes the first minimum of the auto mutual information, and without a dimension the first one whose share
    of false neighbours lies below `threshold`. A delay point is labelled by the time of its last coordinate. It
    rebuilds the orbit of a heart rate, of a river flow, and of a stock price, tells how far ahead such a series can be
    predicted, and which of two coupled series drives the other.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array that holds one series, or two or more for `'cross-mapping'`.

        kind:
            `'delay'` gives the delayed points. `'false-nearest-neighbors'` gives the share of false neighbours of
            Kennel for dimensions 1 to `max_dimension`, a neighbour in dimension `d` being false when the next
            coordinate moves it away by more than `ratio` times their distance or `escape` times the spread of the
            series. `'prediction'` splits the series into a library and a later test share and predicts every test
            point `h` steps ahead by the simplex projection of Sugihara and May (1990), the mean of the futures of its
            `dimension + 1` nearest library points weighted by `exp(-d / d_1)`, with `d_1` the nearest distance.
            `'cross-mapping'` gives the convergent cross mapping of Sugihara et al. (2012), which estimates every
            series from the neighbours in the embedding of every other series, over random libraries of growing
            size. All series share one delay and one dimension, the largest chosen for any of them. A skill of
            estimating series `i` from the embedding of series `j` that grows with the library size and saturates high
            reads as `i` driving `j`, since the response carries the drive in its orbit. Strong coupling synchronises
            the series, and then both directions cross map well. A point is never its own neighbour, and no wider
            window of close neighbours in time is left out, so a delay past the autocorrelation time keeps them apart.
            Both kinds are computed by kEDM, which publishes wheels for Linux on x86_64 and macOS on arm64. Cross
            mapping holds the distances of all points of a pair in single precision, `4 n^2` bytes for `n` steps, for
            each of the `m (m - 1)` ordered pairs of `m` series. kEDM hangs in a process forked after it ran, so
            `multiprocessing` workers start with `spawn`.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `dimension` is
            the dimension, or `None` for the first one with a fraction of false nearest neighbours below `threshold`.
            `ratio` is the threshold on the relative growth of the distance of a false neighbour, and `escape` the
            threshold on its distance in the next dimension, in standard deviations. `horizons` is the largest horizon
            of `'prediction'`, and `test` the share of the series at its end that is predicted. `library_sizes` are
            the library sizes of `'cross-mapping'` in time steps, or `None` for ten sizes spaced geometrically from
            `(dimension - 1) delay + dimension + 2` to the length of the series, and `n_libraries` the number of
            random libraries of every size.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series.

        delay:
            The delay in steps, or `None` for the first minimum of the auto mutual information.

        max_delay:
            The largest delay tried.

        max_dimension:
            The largest dimension tried.

        n_bins:
            The number of equally populated bins of the auto mutual information.

        random_state:
            The seed or the generator of the random libraries of `'cross-mapping'`.

    Returns:
        result:
            The delay, and the embedding, the fraction of false neighbours, or the skill of prediction or of cross
            mapping.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, a size, a horizon, or the number of
            libraries is below 1, the test share lies outside `(0, 1)`, the source holds several series for a kind
            that reads one or one for `'cross-mapping'`, no dimension has few enough false neighbours, the series is
            too short, or kEDM is not installed.

    See Also:
        recurrence: Finds when an orbit returns near itself.
        lyapunov: Measures how fast nearby runs drift apart.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import embedding
        >>> sine = np.sin(np.arange(1000) / 5)
        >>> skill = embedding(sine, kind='prediction', delay=1, kind_params={'dimension': 2, 'horizons': 3}).skill
        >>> bool(skill[0] > 0.99)
        True
    """
    _validate_source(embedding, source)
    params = _get_kind_params('embedding', kind, kind_params, KINDS)
    dimension = params.get('dimension')
    sizes = [size for size in (delay, dimension) if size is not None]
    if any(size < 1 for size in [*sizes, max_delay, max_dimension, n_bins]):
        error_msg = (
            f'embedding has delay={delay!r}, dimension={dimension!r}, max_delay={max_delay!r}, '
            f'max_dimension={max_dimension!r}, and n_bins={n_bins!r}. Use 1 or more.'
        )
        raise AnalysisError(error_msg)
    _check_forecast_settings(params)
    series = _read_series(source, variables)
    choice = (max_delay, max_dimension, n_bins)
    if kind == 'cross-mapping':
        return _cross_map(
            series.values,
            series.labels,
            delay,
            params,
            choice=choice,
            rng=check_random_state(random_state),
        )
    if series.values.shape[1] != 1:
        error_msg = (
            f'embedding embeds one series, but the source has {series.values.shape[1]}: {", ".join(series.labels)}. '
            'Pick one with `variables`.'
        )
        raise AnalysisError(error_msg)
    array = series.values[:, 0]
    if kind == 'false-nearest-neighbors':
        return _count_false_neighbors(array, series.labels, delay, params, choice)
    delay, dimension, mutual_information, false_neighbors = _choose_delay_and_dimension(array, delay, params, choice)
    if kind == 'prediction':
        horizons, skill, error = _predict(array, delay, dimension, params)
        return EmbeddingResult(
            series.labels,
            delay,
            dimension,
            mutual_information=mutual_information,
            false_neighbors=false_neighbors,
            horizons=horizons,
            skill=skill,
            error=error,
        )
    return EmbeddingResult(
        series.labels,
        delay,
        dimension,
        _delay_embedding(array, dimension, delay),
        mutual_information,
        false_neighbors,
    )


def _first_minimum(values: Array) -> int:
    """Return the index of the first local minimum.

    Without one, the index of the global minimum is returned.
    """
    falls = np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] < values[2:]))
    return int(falls[0] + 1) if falls.size else int(values.argmin())


def _delay_embedding(values: npt.ArrayLike, dimension: int, delay: int = 1) -> Array:
    """Return the delay vectors of a series, one per row.

    The vectors are `(x_t, x_{t+delay}, ..., x_{t+(dimension-1) delay})`.
    """
    array = np.asarray(values, dtype=float)
    size = array.size - (dimension - 1) * delay
    if size < 1:
        error_msg = (
            f'A series of {array.size} values has no delay vector of dimension {dimension} and delay {delay}. '
            'Use a longer series, or a smaller dimension or delay.'
        )
        raise AnalysisError(error_msg)
    return np.column_stack([array[index * delay : index * delay + size] for index in range(dimension)])


def _false_nearest_neighbors(
    values: npt.ArrayLike,
    delay: int = 1,
    max_dimension: int = 10,
    *,
    ratio: float = 10.0,
    escape: float = 2.0,
) -> Array:
    """Return Kennel's share of false nearest neighbours of the delay embeddings.

    The dimensions run from 1 to the largest.
    """
    array = np.asarray(values, dtype=float)
    spread = array.std()
    fractions = []
    for dimension in range(1, max_dimension + 1):
        points = _delay_embedding(array, dimension, delay)
        size = array.size - dimension * delay
        distances, neighbours = cKDTree(points[:size]).query(points[:size], k=2)
        distance, neighbour = np.maximum(distances[:, 1], 1e-300), neighbours[:, 1]
        step = np.abs(array[np.arange(size) + dimension * delay] - array[neighbour + dimension * delay])
        false = (step / distance > ratio) | (np.sqrt(distance**2 + step**2) / spread > escape)
        fractions.append(false.mean())
    return np.asarray(fractions)


def _auto_mutual_information(values: npt.ArrayLike, max_delay: int = 100, bins: int = 16) -> Array:
    """Return the mutual information in bits of a series with itself delayed.

    The series is binned in `bins` equally populated bins.
    """
    symbols = _symbolize(values, 'quantiles', {'n_bins': bins})
    return _delayed_information(symbols, max_delay, base=2.0)


def _choose_delay_and_dimension(
    array: Array,
    delay: int | None,
    params: Mapping[str, Any],
    choice: tuple[int, int, int],
) -> tuple[int, int, Array | None, Array | None]:
    """Return the delay and the dimension of a series, and what chose them."""
    max_delay, max_dimension, n_bins = choice
    mutual_information = None
    if delay is None:
        mutual_information = _auto_mutual_information(array, max_delay, n_bins)
        delay = _first_minimum(mutual_information)
    dimension = params.get('dimension')
    false_neighbors = None
    if dimension is None:
        false_neighbors = _false_nearest_neighbors(array, delay, max_dimension)
        below = np.flatnonzero(false_neighbors < params['threshold'])
        if not below.size:
            error_msg = (
                f'No dimension up to {max_dimension} has fewer than {params["threshold"]} false neighbours. Raise '
                'max_dimension or the threshold.'
            )
            raise AnalysisError(error_msg)
        dimension = int(below[0] + 1)
    return delay, dimension, mutual_information, false_neighbors


def _count_false_neighbors(
    array: Array,
    labels: list[str],
    delay: int | None,
    params: Mapping[str, Any],
    choice: tuple[int, int, int],
) -> EmbeddingResult:
    """Return the share of false nearest neighbours of a series in every dimension."""
    max_delay, max_dimension, n_bins = choice
    mutual_information = None
    if delay is None:
        mutual_information = _auto_mutual_information(array, max_delay, n_bins)
        delay = _first_minimum(mutual_information)
    false_neighbors = _false_nearest_neighbors(
        array,
        delay,
        max_dimension,
        ratio=params['ratio'],
        escape=params['escape'],
    )
    return EmbeddingResult(labels, delay, mutual_information=mutual_information, false_neighbors=false_neighbors)


def _check_forecast_settings(params: Mapping[str, Any]) -> None:
    """Raise an error for a horizon, a test share, or a library count out of range."""
    horizons, test, n_libraries = params.get('horizons', 1), params.get('test', 0.5), params.get('n_libraries', 1)
    if isinstance(horizons, bool) or not isinstance(horizons, int) or horizons < 1:
        error_msg = f'embedding has horizons={horizons!r} in kind_params. Use a largest horizon of 1 or more.'
        raise AnalysisError(error_msg)
    if not 0 < test < 1:
        error_msg = f'embedding has test={test!r} in kind_params. Use a test share in (0, 1).'
        raise AnalysisError(error_msg)
    if isinstance(n_libraries, bool) or not isinstance(n_libraries, int) or n_libraries < 1:
        error_msg = f'embedding has n_libraries={n_libraries!r} in kind_params. Use 1 or more libraries.'
        raise AnalysisError(error_msg)


def _load_kedm() -> ModuleType:
    """Return the kEDM module, or raise an error naming the platforms with its wheels.

    Without the extra `analysis`, it raises an error naming the extra.
    """
    try:
        return load_extra('kedm', 'analysis', 'embedding')
    except ImportError as error:
        error_msg = (
            f'The kinds prediction and cross-mapping of embedding need kEDM, which is not installed on '
            f'{platform.system()} on {platform.machine()}. kEDM publishes wheels for {KEDM_PLATFORMS} only.'
        )
        raise AnalysisError(error_msg) from error


def _as_single(values: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Return a contiguous copy of a series in single precision, as kEDM reads it."""
    return np.ascontiguousarray(values, dtype=np.float32)


def _pearson(first: Array, second: Array) -> float:
    """Return the Pearson correlation of two series, or NaN when one is constant."""
    first, second = first - first.mean(), second - second.mean()
    norm = float(np.sqrt(np.sum(first**2) * np.sum(second**2)))
    return float(first @ second / norm) if norm > 0 else float('nan')


def _predict(array: Array, delay: int, dimension: int, params: Mapping[str, Any]) -> tuple[Array, Array, Array]:
    """Return the horizons, and the skill and the error of the simplex prediction."""
    kedm = _load_kedm()
    split = round((1 - params['test']) * array.size)
    library, test = _as_single(array[:split]), _as_single(array[split:])
    span = (dimension - 1) * delay
    largest = params['horizons']
    if min(library.size, test.size) <= span + largest + 1:
        error_msg = (
            f'A library of {library.size} and a test share of {test.size} values are too short for dimension '
            f'{dimension}, delay {delay}, and horizon {largest}. Use a longer series or another test share.'
        )
        raise AnalysisError(error_msg)
    horizons = np.arange(1, largest + 1)
    skill, error = np.empty(largest), np.empty(largest)
    for index, horizon in enumerate(horizons):
        observed = np.asarray(test[span + horizon :], dtype=float)
        predicted = np.asarray(kedm.simplex(library, test, E=dimension, tau=delay, Tp=int(horizon)), dtype=float)
        predicted = predicted[: observed.size]
        skill[index] = _pearson(predicted, observed)
        error[index] = np.sqrt(np.mean((predicted - observed) ** 2))
    return horizons, skill, error


def _get_library_sizes(params: Mapping[str, Any], delay: int, dimension: int, size: int) -> Array:
    """Return the library sizes of cross mapping, given or spaced geometrically."""
    given = params['library_sizes']
    if given is None:
        smallest = (dimension - 1) * delay + dimension + 2
        if smallest > size:
            error_msg = (
                f'A series of {size} values is too short for libraries of dimension {dimension} and delay {delay}. '
                'Use a longer series, or a smaller dimension or delay.'
            )
            raise AnalysisError(error_msg)
        return np.unique(np.round(np.geomspace(smallest, size, 10)).astype(int))
    sizes = np.asarray(given, dtype=int)
    if sizes.ndim != 1 or not sizes.size or sizes.min() < 1 or sizes.max() > size:
        error_msg = f'embedding has library_sizes={given!r}. Use sizes from 1 to {size}.'
        raise AnalysisError(error_msg)
    return sizes


def _cross_map(
    values: Array,
    labels: list[str],
    delay: int | None,
    params: Mapping[str, Any],
    *,
    choice: tuple[int, int, int],
    rng: np.random.Generator,
) -> EmbeddingResult:
    """Return the skill of cross mapping every ordered pair of series."""
    count = values.shape[1]
    if count < MIN_MAPPED_SERIES:
        error_msg = f'Cross mapping reads two or more series, but the source has {count}. Give two or more series.'
        raise AnalysisError(error_msg)
    kedm = _load_kedm()
    if delay is None:
        delay = max(_choose_delay_and_dimension(column, None, {'dimension': 1}, choice)[0] for column in values.T)
    dimension = max(_choose_delay_and_dimension(column, delay, params, choice)[1] for column in values.T)
    library_sizes = _get_library_sizes(params, delay, dimension, values.shape[0])
    series = [_as_single(column) for column in values.T]
    skill = np.full((count, count, library_sizes.size), np.nan)
    for target, library in itertools.permutations(range(count), 2):
        skill[target, library] = kedm.ccm(
            series[library],
            series[target],
            lib_sizes=library_sizes.tolist(),
            sample=params['n_libraries'],
            E=dimension,
            tau=delay,
            seed=int(rng.integers(1, 2**31 - 1)),
        )
    return EmbeddingResult(labels, delay, dimension, library_sizes=library_sizes, skill=skill)
