"""Measure scaling."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree
from scipy.stats import bootstrap, linregress

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..errors import AnalysisError
from ..types import Array, check_random_state
from ._base import _check_choice, _get_kind_params, _read_fields, _read_real, _read_series, _validate_source
from ._utils import load_module
from .types import DataSource

MIN_LINE_POINTS = 2
MIN_CLASS_SIZES = 3
AGAINST = ('mean', 'size')
KINDS: dict[str, dict[str, object]] = {
    'detrended-fluctuation': {'scales': None, 'order': 1},
    'rescaled-range': {'scales': None},
    'box-counting': {'scales': None, 'as_points': None},
    'correlation-dimension': {'scales': None, 'fit_sums': (1e-4, 1e-2)},
    'variance-mean': {'scales': None, 'against': 'mean'},
    'power': {'control_values': None, 'critical': None, 'above': False},
    'allometric': {'confidence_level': 0.95, 'n_resamples': 1000},
    'entropy-class': {'sizes': None, 'fit_sizes': None},
}
MIN_FLUCTUATION_VALUES = 100
RADII = 30
PAIR_SAMPLE = 200_000
MIN_POINTS = 2
FRAME_DIMENSIONS = 3
PAIR_COLUMNS = 2
POINT_DIMENSIONS = 2
SMALLEST_DEFAULT_SIDE = 8


@dataclass(frozen=True)
class ScalingResult:
    """A result of `scaling`, a scaling exponent, a fractal dimension, or a law.

    It holds the exponent of every series or the dimension of a set of cells or points, and the curves it is fitted
    on, such as the dimension 2 of a filled square. It reports the long memory of river flows, the fractal dimension of
    a coastline, and the critical exponents of a magnet.

    Read more in the user guide, under Analyse.

    Args:
        labels:
            The label of every series, of the field, or of every size.

        exponent:
            The exponent of every series for the fluctuation kinds and `'power'`, the slope of the variance-mean law,
            the exponent of the allometric law, the exponents `(c, d)` of every series, one row each, for
            `'entropy-class'`, and the dimension for the other kinds.

        scales:
            The window sizes, the box sides, the radii, or the sizes, or `None` for `'power'`.

        ratios:
            The ratio `W / (N W')` of every series at every size, for `'entropy-class'`.

        fluctuations:
            The fluctuation, or the rescaled range, of every series at every window size, for the fluctuation kinds.

        counts:
            The number of occupied boxes of every side, for `'box-counting'`.

        sums:
            The share of pairs of points closer than every radius, for `'correlation-dimension'`.

        means:
            The mean of the quantity at every scale, for `'variance-mean'`.

        deviations:
            The standard deviation of the quantity at every scale, for `'variance-mean'`.

        fit_range:
            The smallest and largest radii of the fit of the correlation dimension, for `'correlation-dimension'`.

        interval:
            The lower and upper ends of the confidence interval of the allometric exponent, for `'allometric'`.

    See Also:
        scaling: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import scaling
        >>> sizes = np.arange(10, 1001)
        >>> scaling(sizes * np.log(2), kind='entropy-class', kind_params={'sizes': sizes}).exponent.round(2).tolist()
        [[1.0, 0.99]]
    """

    labels: list[str]
    exponent: float | Array
    scales: Array | None = None
    ratios: Array | None = None
    fluctuations: Array | None = None
    counts: Array | None = None
    sums: Array | None = None
    means: Array | None = None
    deviations: Array | None = None
    fit_range: tuple[float, float] | None = None
    interval: tuple[float, float] | None = None


@carry_tags(
    Tags(
        'analysis',
        analysis_tags=AnalysisTags(
            'series',
            kinds={'box-counting': 'field', 'variance-mean': 'field', 'power': 'ensemble'},
        ),
        extras=frozenset({'analysis'}),
    ),
)
def scaling(
    source: DataSource | Mapping[float, npt.ArrayLike],
    *,
    kind: str = 'detrended-fluctuation',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    random_state: int | np.random.Generator | None = None,
) -> ScalingResult:
    """Return the scaling exponent of series, fractal dimension of points, or a law.

    A scaling law says how a measure grows with the size of a window, a box, a radius, or a system, `y ~ s^b`, and the
    exponent `b` is the slope of `log y` against `log s`, such as 1.5 for the fluctuations of a random walk. The kinds
    read series, fields, points, or samples at several sizes. It measures the long memory of river flows, the fractal
    dimension of a coastline, and the critical exponents of a magnet.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, the series, the field, the points, or a mapping from size to samples.

        kind:
            What to return. `'detrended-fluctuation'` gives the slope of the log fluctuation of the integrated series,
            detrended in windows by a polynomial of degree `order`, against the log window size, 0.5 for white noise,
            the Hurst exponent `H` for fractional Gaussian noise, and `H + 1` for its integral. `'rescaled-range'`
            gives the Hurst exponent by the rescaled range, 0.5 for uncorrelated noise, above 0.5 for persistent and
            below 0.5 for anti-persistent noise. `'box-counting'` gives the box counting dimension of the occupied
            cells of a field, the slope of the log box count against the log box size, read from the last frame of a
            trajectory. For points, one row per point, it counts the distinct boxes `floor((x - min) / side)` at every
            box side. `'correlation-dimension'` gives the correlation dimension of Grassberger and Procaccia of a
            point set, one row per point, such as the columns of an embedded series, from tree counts of close pairs.
            `'variance-mean'` gives the mean and the standard deviation of a quantity at every scale, and the slope of
            `log deviation` against `log mean` with `against` set to `'mean'`, or of `log (deviation / mean)` against
            `log size` with `against` set to `'size'`. It reads the counts of a density field in square boxes of
            growing side over every frame, where the slope against the mean is 1/2 for independent particles and above
            for giant fluctuations, or a mapping from size to samples, where the slope against the size is -1/2 for
            the sums of independent parts. `'power'` gives the exponent `b` of the power law `y ~ |p - p_c|^b` of
            every series against the distance of the `control_values` to the `critical` value, fitted on the side above
            or below it where `y` is positive, such as the exponent `beta` of an order parameter. `'allometric'` gives
            the slope of the logarithm of every sample of a quantity against the logarithm of its size, the exponent
            `b` of `y ~ N^b` across a set of runs, with a bootstrap confidence interval over the pairs. It reads a
            mapping from size to samples, or two columns of sizes and samples. `'entropy-class'` gives the exponents
            `(c, d)` of the entropy class of a phase space whose volume `W` grows with the size `N`, from series of
            `ln W`, one row per size. Thurner's limits `c = 1 - lim W / (N W')` and `d = lim ln W (W / (N W') + c - 1)`
            make the ratio `W / (N W')` tend to `(1 - c) + d / ln W`, so the kind fits that line against `1 / ln W` by
            least squares, with the intercept `1 - c` and the slope `d`. It is exact for exponential, algebraic, and
            stretched exponential growth, which give `(1, 1)`, `(1 - 1 / b, 0)` for `W = N^b`, and `(1, 1 / gamma)`
            for `W = exp(lambda N^gamma)`. It reads the leading terms of `ln W`, so a slow correction, such as a
            power of `ln N`, needs the fit over the largest sizes.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `scales` holds
            the window sizes, the box sides in cells or in the units of the points, or the radii, or `None` for windows
            spaced logarithmically up to a tenth of the series, powers of 2 up to an eighth of the smallest side, or a
            quarter of it for `'variance-mean'`, the widest extent of the points over powers of 2 from 2 until there
            are about as many boxes as points, or 30 radii spaced logarithmically over the range of pair distances.
            `order` is the order of the detrending polynomial. `as_points` is whether `'box-counting'` reads an array
            of shape `(N, d)` as points rather than as a grid, or `None` to read it as points when `N > d > 1` and its
            values are not all 0 and 1. `fit_sums` holds the smallest and largest correlation sums of the scaling
            region the slope is fitted in. `against` is what the variance-mean law is fitted against, `'mean'` or
            `'size'`. `control_values` holds the value of the control parameter of every row of the series of
            `'power'`, `critical` the value the distance is measured to, and `above` whether the fit uses the values
            above it, as for couplings, rather than below it, as for temperatures. `confidence_level` is the level of
            the interval of `'allometric'`, and `n_resamples` the number of its bootstrap resamples. `sizes` holds
            the size `N` of every row of `'entropy-class'`, and `fit_sizes` the smallest and largest size of its fit,
            either `None` for no bound, or `None` for every size.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series, or the first field for a field.

        random_state:
            The seed or the generator of the sample of pairs that sets the default radii, or of the bootstrap.

    Returns:
        result:
            The exponent and the curves it is fitted on.

    Raises:
        AnalysisError:
            The kind or a setting does not fit, a grid of `'box-counting'` has a side shorter than its largest box,
            or `'allometric'` reads a sample or a size that is not positive, or
            fewer than two sizes, or `'entropy-class'` has no sizes, fewer than three, sizes that do not grow, or a
            series that does not grow.

    See Also:
        fit_law: Fits a power law to the tail of a sample.
        embedding: Gives the points made of delayed copies of one series.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import scaling
        >>> walk = np.cumsum(np.random.default_rng(0).standard_normal(5000))
        >>> scaling(walk).exponent.round(1).tolist()
        [1.5]
    """
    _validate_source(scaling, source)
    params = _get_kind_params('scaling', kind, kind_params, KINDS)
    _check(kind, params)
    values, samples, labels = _read(source, kind, variables)
    if kind in {'allometric', 'entropy-class'}:
        return _fit_size_law(values, labels, kind, params, random_state)
    scales = params.get('scales')
    if kind == 'box-counting':
        as_points = _is_points(source, values) if params['as_points'] is None else params['as_points']
        sides, counts, dimension = _count_point_boxes(values, scales) if as_points else _box_counting(values, scales)
        return ScalingResult(labels, dimension, scales=sides, counts=counts)
    if kind == 'variance-mean':
        moments = _size_moments(samples) if samples is not None else _box_moments(values, scales)
        exponent = _variance_mean_exponent(*moments, params['against'])
        return ScalingResult(
            labels,
            exponent,
            scales=moments[0],
            means=moments[1],
            deviations=moments[2],
        )
    if kind == 'power':
        exponents = np.asarray(
            [
                _power_exponent(column, params['control_values'], float(params['critical']), above=params['above'])
                for column in values.T
            ],
        )
        return ScalingResult(labels, exponents)
    if kind == 'correlation-dimension':
        radii, sums, dimension, fit_range = _correlation_dimension(
            values,
            scales,
            fit_sums=params['fit_sums'],
            random_state=random_state,
        )
        return ScalingResult(labels, dimension, scales=radii, sums=sums, fit_range=fit_range)
    method = 'rs' if kind == 'rescaled-range' else 'dfa'
    curves = [_fluctuation(column, scales, params.get('order', 1), method=method) for column in values.T]
    return ScalingResult(
        labels,
        np.asarray([exponent for _, _, exponent in curves]),
        scales=curves[0][0],
        fluctuations=np.asarray([fluctuations for _, fluctuations, _ in curves]),
    )


def _check(kind: str, params: dict[str, Any]) -> None:
    """Raise an error for settings of the kind that are out of range.

    The settings checked are the order, the control values, the confidence level, and the resamples.
    """
    _check_choice('scaling', 'against', params.get('against', 'mean'), AGAINST)
    if params.get('order', 0) < 0:
        error_msg = f'scaling has order={params["order"]!r}. Use 0 or more.'
        raise AnalysisError(error_msg)
    if kind == 'power' and (params['control_values'] is None or params['critical'] is None):
        error_msg = (
            'scaling of kind power needs the control values and the critical value. Set '
            "kind_params={'control_values': ..., 'critical': ...}."
        )
        raise AnalysisError(error_msg)
    if kind == 'entropy-class':
        _check_sizes(params['sizes'])
    if not 0 < params.get('confidence_level', 0.5) < 1:
        error_msg = f'scaling has confidence_level={params["confidence_level"]!r}. Use a level between 0 and 1.'
        raise AnalysisError(error_msg)
    if params.get('n_resamples', 1) < 1:
        error_msg = f'scaling has n_resamples={params["n_resamples"]!r}. Use 1 or more.'
        raise AnalysisError(error_msg)


def _check_sizes(sizes: npt.ArrayLike | None) -> None:
    """Raise an error for missing, too few, or not growing sizes of the entropy class."""
    if sizes is None:
        error_msg = "scaling of kind entropy-class needs the size of every row. Set kind_params={'sizes': ...}."
        raise AnalysisError(error_msg)
    array = np.asarray(sizes, dtype=float)
    if array.size < MIN_CLASS_SIZES:
        error_msg = f'scaling of kind entropy-class has {array.size} sizes. Use three sizes or more.'
        raise AnalysisError(error_msg)
    if np.any(array <= 0) or np.any(np.diff(array) <= 0):
        error_msg = 'scaling of kind entropy-class reads positive sizes that grow. Sort the sizes and the rows.'
        raise AnalysisError(error_msg)


def _read(
    source: DataSource | Mapping[float, npt.ArrayLike],
    kind: str,
    variables: Sequence[str] | None,
) -> tuple[Array, dict[float, Array] | None, list[str]]:
    """Return the series, points, field frames, or samples by size that a kind reads.

    The series or the points come as columns, and the field as its last frame or every frame.
    """
    if kind == 'allometric':
        return _read_pairs(source), None, ['size', 'samples']
    name = variables[0] if variables else None
    if kind == 'variance-mean':
        if isinstance(source, Mapping):
            samples = {float(size): np.asarray(values, dtype=np.float64) for size, values in source.items()}
            return np.zeros(0), samples, [f'{size:g}' for size in samples]
        frames = _read_fields(source, name)
        return (frames if frames.ndim == FRAME_DIMENSIONS else frames[None]), None, [name or 'field']
    if kind == 'box-counting':
        field = _read_fields(source, name)
        return (field[-1] if isinstance(source, TrajectoryResult) else field), None, [name or 'field']
    series = _read_series(source, variables)
    return series.values, None, series.labels


def _read_pairs(source: object) -> Array:
    """Return the pairs of sizes and samples.

    They come from a mapping from size to samples or from two columns.
    """
    if isinstance(source, Mapping):
        rows = [
            (float(size), float(sample))
            for size, samples in source.items()
            for sample in np.ravel(np.asarray(samples, dtype=np.float64))
        ]
        pairs = np.asarray(rows, dtype=np.float64).reshape(-1, PAIR_COLUMNS)
    else:
        pairs = np.asarray(source, dtype=np.float64)
    if pairs.ndim != PAIR_COLUMNS or pairs.shape[1] != PAIR_COLUMNS:
        error_msg = 'An allometric fit reads a mapping from size to samples, or two columns of sizes and samples.'
        raise AnalysisError(error_msg)
    if np.any(pairs <= 0):
        error_msg = 'An allometric fit takes logarithms, so its sizes and samples must be positive. Drop the others.'
        raise AnalysisError(error_msg)
    if np.unique(pairs[:, 0]).size < MIN_LINE_POINTS:
        error_msg = f'An allometric fit needs at least {MIN_LINE_POINTS} sizes. Give more sizes.'
        raise AnalysisError(error_msg)
    return pairs


def _entropy_class(
    sizes: Array,
    log_volumes: Array,
    fit_sizes: tuple[float | None, float | None] | None,
) -> tuple[Array, Array]:
    """Return the ratios `W / (N W')` and the exponents `(c, d)` of series of `ln W`.

    The exponents come from the line of the ratios of every series against `1 / ln W`.
    """
    if log_volumes.shape[0] != sizes.size:
        error_msg = f'scaling of kind entropy-class reads {sizes.size} sizes and {log_volumes.shape[0]} rows of ln W.'
        raise AnalysisError(error_msg)
    growth = np.gradient(log_volumes, np.log(sizes), axis=0)
    if np.any(growth <= 0) or np.any(log_volumes <= 0):
        error_msg = 'scaling of kind entropy-class reads a positive ln W that grows with the size. Check the series.'
        raise AnalysisError(error_msg)
    ratios = (1 / growth).T
    low, high = fit_sizes or (None, None)
    fitted = (sizes >= (sizes[0] if low is None else low)) & (sizes <= (sizes[-1] if high is None else high))
    if np.count_nonzero(fitted) < MIN_CLASS_SIZES:
        error_msg = f'scaling of kind entropy-class has fit_sizes={fit_sizes!r}, which keep fewer than three sizes.'
        raise AnalysisError(error_msg)
    lines = [
        np.polyfit(1 / column[fitted], ratio[fitted], 1) for column, ratio in zip(log_volumes.T, ratios, strict=True)
    ]
    return ratios, np.asarray([(1 - intercept, slope) for slope, intercept in lines])


def _fit_size_law(
    values: Array,
    labels: list[str],
    kind: str,
    params: dict[str, Any],
    random_state: int | np.random.Generator | None,
) -> ScalingResult:
    """Return the allometric exponent, or the entropy class of series of `ln W`.

    The allometric exponent is read from pairs of sizes and samples.
    """
    if kind == 'entropy-class':
        sizes = np.asarray(params['sizes'], dtype=float)
        ratios, exponents = _entropy_class(sizes, values, params['fit_sizes'])
        return ScalingResult(labels, exponents, scales=sizes, ratios=ratios)
    x, y = np.log(values).T
    result = bootstrap(
        (x, y),
        _slope,
        paired=True,
        vectorized=True,
        n_resamples=params['n_resamples'],
        confidence_level=params['confidence_level'],
        rng=random_state,
    )
    return ScalingResult(
        labels,
        float(linregress(x, y).slope),
        scales=np.unique(values[:, 0]),
        interval=(float(result.confidence_interval.low), float(result.confidence_interval.high)),
    )


def _slope(x: Array, y: Array, axis: int = -1) -> Array:
    """Return the slope of the regression of `y` on `x` along an axis."""
    x_centered = x - x.mean(axis=axis, keepdims=True)
    y_centered = y - y.mean(axis=axis, keepdims=True)
    return np.sum(x_centered * y_centered, axis=axis) / np.sum(x_centered**2, axis=axis)


def _fluctuation(
    values: npt.ArrayLike,
    scales: npt.ArrayLike | None = None,
    order: int = 1,
    *,
    method: str = 'dfa',
) -> tuple[Array, Array, float]:
    """Return the window sizes, the fluctuations, and the exponent of a series.

    They come from DFA or from the rescaled range.
    """
    array = _read_real(values, 'values')
    if array.size < MIN_FLUCTUATION_VALUES:
        error_msg = (
            f'A fluctuation analysis needs at least {MIN_FLUCTUATION_VALUES} values, not {array.size}. '
            'Pass a longer series.'
        )
        raise AnalysisError(error_msg)
    sizes = None if scales is None else np.asarray(scales, dtype=int)
    nolds = load_module('nolds', 'scaling')
    if method == 'rs':
        exponent, (log_scales, log_values, _) = nolds.hurst_rs(array, nvals=sizes, fit='poly', debug_data=True)
    else:
        exponent, (log_scales, log_values, _) = nolds.dfa(
            array,
            nvals=sizes,
            order=order,
            fit_exp='poly',
            debug_data=True,
        )
    return np.exp(log_scales), np.exp(log_values), float(exponent)


def _box_moments(grids: Array, boxes: npt.ArrayLike | None) -> tuple[Array, Array, Array]:
    """Return the box sides and the mean and deviation of the counts in square boxes.

    There is one mean and deviation for every side.
    """
    smallest = min(grids.shape[1:])
    sides = 2 ** np.arange(int(np.log2(max(smallest // 4, 1))) + 1) if boxes is None else np.asarray(boxes, dtype=int)
    means, deviations = [], []
    for side in sides:
        rows, columns = grids.shape[1] // side, grids.shape[2] // side
        trimmed = grids[:, : rows * side, : columns * side]
        counts = trimmed.reshape(grids.shape[0], rows, side, columns, side).sum(axis=(2, 4)).ravel()
        means.append(counts.mean())
        deviations.append(counts.std())
    return np.asarray(sides, dtype=float), np.asarray(means), np.asarray(deviations)


def _size_moments(samples: Mapping[float, Array]) -> tuple[Array, Array, Array]:
    """Return the sizes in increasing order and the mean and deviation at every size.

    The mean and the deviation are those of the samples.
    """
    sizes = np.asarray(sorted(samples), dtype=np.float64)
    means = np.asarray([samples[size].mean() for size in sorted(samples)], dtype=np.float64)
    deviations = np.asarray([samples[size].std() for size in sorted(samples)], dtype=np.float64)
    return sizes, means, deviations


def _variance_mean_exponent(scales: Array, means: Array, deviations: Array, against: str) -> float:
    """Return the slope of the log deviation against the log mean.

    With ratios, it is the slope of the log ratio against the log size.
    """
    if against == 'mean':
        return float(np.polyfit(np.log(means), np.log(deviations), 1)[0])
    return float(np.polyfit(np.log(scales), np.log(deviations / means), 1)[0])


def _power_exponent(values: Array, control_values: Sequence[float] | None, critical: float, *, above: bool) -> float:
    """Return the slope of the log values against the log distance to the critical one.

    The distance is taken on the chosen side.
    """
    grid = np.asarray(control_values, dtype=float)
    distance = grid - critical if above else critical - grid
    inside = (distance > 0) & (values > 0)
    if inside.sum() < MIN_POINTS:
        error_msg = (
            f'Fewer than {MIN_POINTS} positive values lie on the chosen side of {critical}. Give values on '
            'that side, or set `above`.'
        )
        raise AnalysisError(error_msg)
    return float(np.polyfit(np.log(distance[inside]), np.log(values[inside]), 1)[0])


def _is_points(source: object, values: Array) -> bool:
    """Return whether an array of shape `(N, d)` holds points rather than a grid."""
    if isinstance(source, TrajectoryResult) or values.ndim != POINT_DIMENSIONS:
        return False
    rows, columns = values.shape
    return rows > columns > 1 and not np.isin(values, (0, 1)).all()


def _check_grid(grid: Array, largest: int) -> None:
    """Raise an error for a grid with a side shorter than its largest box."""
    for axis, size in enumerate(grid.shape):
        if size < largest:
            error_msg = (
                f'Box counting has a grid of shape {grid.shape} whose side {size} along axis {axis} is shorter than '
                f'the largest box of side {largest}. Pass smaller `scales`, or the set as a 1-D array.'
            )
            raise AnalysisError(error_msg)


def _box_counting(occupied: npt.ArrayLike, sizes: npt.ArrayLike | None = None) -> tuple[Array, Array, float]:
    """Return the box sides, the counts, and the box-counting dimension of a cell set."""
    grid = np.asarray(occupied, dtype=bool)
    if sizes is None:
        smallest = max(min(grid.shape) // SMALLEST_DEFAULT_SIDE, 1)
        sides = 2 ** np.arange(int(np.log2(smallest)) + 1)
        _check_grid(grid, SMALLEST_DEFAULT_SIDE)
    else:
        sides = np.asarray(sizes, dtype=int)
        _check_grid(grid, int(np.max(sides)))
    counts = []
    for side in sides:
        trimmed = grid[tuple(slice(0, size - size % side) for size in grid.shape)]
        shape = [item for size in trimmed.shape for item in (size // side, side)]
        boxes = trimmed.reshape(shape).any(axis=tuple(range(1, 2 * grid.ndim, 2)))
        counts.append(boxes.sum())
    dimension = float(-np.polyfit(np.log(sides), np.log(counts), 1)[0])
    return np.asarray(sides, dtype=float), np.asarray(counts, dtype=float), dimension


def _count_point_boxes(points: Array, sizes: npt.ArrayLike | None = None) -> tuple[Array, Array, float]:
    """Return the box sides, the counts, and the box-counting dimension of points."""
    if points.ndim != POINT_DIMENSIONS:
        error_msg = f'Box counting of points reads one row per point, not an array of shape {points.shape}.'
        raise AnalysisError(error_msg)
    lowest = points.min(axis=0)
    extent = float(np.max(points.max(axis=0) - lowest))
    if sizes is None:
        halvings = max(int(np.log2(points.shape[0]) / points.shape[1]), 2)
        sides = np.asarray(extent / 2.0 ** np.arange(1, halvings + 1), dtype=np.float64)
    else:
        sides = np.asarray(sizes, dtype=np.float64)
    counts = np.asarray(
        [np.unique(np.floor((points - lowest) / side).astype(np.int64), axis=0).shape[0] for side in sides],
        dtype=float,
    )
    dimension = float(-np.polyfit(np.log(sides), np.log(counts), 1)[0])
    return sides, counts, dimension


def _pair_distances(points: Array, rng: np.random.Generator) -> Array:
    """Return the distances of a random sample of pairs of distinct points."""
    first = rng.integers(0, points.shape[0], PAIR_SAMPLE)
    second = rng.integers(0, points.shape[0], PAIR_SAMPLE)
    distinct = first != second
    return np.linalg.norm(points[first[distinct]] - points[second[distinct]], axis=1)


def _correlation_dimension(
    points: npt.ArrayLike,
    radii: npt.ArrayLike | None = None,
    *,
    fit_sums: tuple[float, float] = (1e-4, 1e-2),
    random_state: int | np.random.Generator | None = 0,
) -> tuple[Array, Array, float, tuple[float, float]]:
    """Return the radii, correlation sums, dimension, and fit range of points.

    The dimension is the Grassberger-Procaccia dimension.
    """
    array = np.asarray(points, dtype=float)
    array = array.reshape(array.shape[0], -1)
    size = array.shape[0]
    if radii is None:
        distances = _pair_distances(array, check_random_state(random_state))
        low, high = np.quantile(distances, [fit_sums[0] / 10, 0.5])
        radii = np.geomspace(max(low, 1e-12), high, RADII)
    grid = np.asarray(radii, dtype=float)
    tree = cKDTree(array)
    sums = (tree.count_neighbors(tree, grid) - size) / (size * (size - 1))
    inside = np.flatnonzero((sums >= fit_sums[0]) & (sums <= fit_sums[1]))
    if inside.size < MIN_LINE_POINTS:
        error_msg = f'Fewer than 2 radii have correlation sums within {fit_sums}. Give more radii or points.'
        raise AnalysisError(error_msg)
    slope = float(np.polyfit(np.log(grid[inside]), np.log(sums[inside]), 1)[0])
    return grid, sums, slope, (float(grid[inside[0]]), float(grid[inside[-1]]))
