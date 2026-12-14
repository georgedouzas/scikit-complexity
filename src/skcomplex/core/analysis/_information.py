"""Measure information among series."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import AnyArray, Array
from ._base import _check_choice, _get_kind_params, _read_real, _read_series, _validate_source
from ._entropy import _block_entropies, _shannon
from ._utils import load_module
from .types import DataSource

KINDS: dict[str, dict[str, object]] = {
    'mutual': {'method': 'plugin', 'n_neighbors': 3},
    'auto-mutual': {'max_delay': 100},
    'transfer': {'history': 1, 'lag': 1, 'method': 'plugin', 'n_neighbors': 3, 'conditions': None},
    'active-storage': {'history': 1},
    'correlation-information': {'dimension': 8},
    'total-correlation': {'method': 'plugin', 'n_neighbors': 3},
    'dual-total-correlation': {'method': 'plugin', 'n_neighbors': 3},
    'o-information': {'method': 'plugin', 'n_neighbors': 3},
    'o-information-gradients': {'method': 'plugin', 'n_neighbors': 3},
    'kl-divergence': {},
}
SYMBOLS: dict[str, dict[str, object]] = {
    'bins': {'n_bins': 2},
    'quantiles': {'n_bins': 2},
    'ordinal': {'order': 3, 'delay': 1},
}
PAIRWISE = ('mutual', 'transfer', 'kl-divergence')
JOINT = ('total-correlation', 'dual-total-correlation', 'o-information', 'o-information-gradients')
TRANSFER_METHODS = ('plugin', 'knn')
JOINT_METHODS = ('plugin', 'gaussian', 'knn')
MIN_DIMENSION = 2


@dataclass(frozen=True)
class InformationResult:
    """A result of `information`, the information among series.

    It holds the measure of the kind, a matrix for pairs, a value per series, or one value for all series, and the
    symbols the series were turned into, such as the 1 bit a copied coin flip passes to its copy. It reports the flow
    of information between regions of the brain, between markets, and between the members of a flock.

    Read more in the user guide, under Analyse.

    Args:
        labels:
            The label of every series.

        information:
            A matrix with the measure from the series of every row to the series of every column for `'mutual'`,
            `'transfer'`, and `'kl-divergence'`, `nan` from a series to itself and from or to a condition for
            `'transfer'`. One value per series, with one column per delay or block length for `'auto-mutual'` and
            `'correlation-information'`. One value per series for `'o-information-gradients'`. A single value for the
            other kinds of all series together.

        symbols:
            The symbols the series were turned into, one column per series, or `None` when the series are read as
            symbols.

    See Also:
        information: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import information
        >>> z = np.random.default_rng(0).integers(0, 2, 20000)
        >>> settings = {'kind': 'transfer', 'kind_params': {'conditions': ['z']}, 'variables': ['x', 'y', 'z']}
        >>> information(np.column_stack([z, np.roll(z, 1), z]), **settings).information.round(1).tolist()
        [[nan, 0.0, nan], [0.0, nan, nan], [nan, nan, nan]]
    """

    labels: list[str]
    information: float | Array
    symbols: npt.NDArray[np.int64] | None = None


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series'), extras=frozenset({'analysis'})))
def information(
    source: DataSource,
    *,
    kind: str = 'mutual',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    symbols: str | None = None,
    symbols_params: Mapping[str, object] | None = None,
    base: float = 2.0,
) -> InformationResult:
    """Return the information among the series of a source, of one kind.

    Information counts in bits how much knowing one series tells about another, about its own future, or how much all
    series share, such as the 1 bit that a coin flip passes to a copy of it one step later. Every kind but
    `'kl-divergence'` reads the series as symbols, or first turns them into symbols with `symbols`. It measures the
    flow of information between regions of the brain, between markets, and between the members of a flock.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array with one row per time and one column per series.

        kind:
            What to return. `'mutual'` gives the mutual information `H(X) + H(Y) - H(X, Y)` of every pair of series,
            the entropy of a series with itself on the diagonal for `'plugin'`, and `inf` for the real methods.
            `'transfer'` gives the transfer entropy `H(Y_t | Y_past) - H(Y_t | Y_past, X_{t-lag})`
            from every series to every series, the target conditioned on `history` past values, and with
            `conditions` the conditional transfer entropy `H(Y_t | Y_past, Z_past) - H(Y_t | Y_past, Z_past,
            X_{t-lag})`, which also conditions on the `history` past values of the named series `Z`. `'kl-divergence'`
            gives the Kullback-Leibler divergence of every series, a probability vector, from every series.
            `'auto-mutual'` gives the mutual information of every series with itself delayed by 0 to `max_delay`
            steps. `'active-storage'` gives the information the past `history` values of every series hold about its
            next value. `'correlation-information'` gives the correlation information of Lindgren,
            `k_m = ΔS_{m-1} - ΔS_m`, of every series for block lengths 2 to `dimension`. `'total-correlation'` gives
            the information all series share at any order, `'dual-total-correlation'` the information two or more of
            them share, and `'o-information'` their difference, positive for redundancy and negative for synergy.
            `'o-information-gradients'` gives the O-information every series adds to the others.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `history` is
            the number of past values of the target of the transfer entropy or of the series of the storage, `lag`
            the delay of the source of the transfer entropy, `max_delay` the largest delay of the auto mutual
            information, and `dimension` the largest block length of the correlation information. `method` is
            `'plugin'` for counts of symbols, `'gaussian'` for the closed form of a fitted Gaussian, or `'knn'` for the
            Kraskov, Stögbauer, and Grassberger estimate of `n_neighbors` neighbours. The mutual information takes the
            three methods, and its real methods give the total correlation of every pair. The transfer entropy takes
            `'plugin'` or `'knn'`, and `conditions`, a list of labels of series to condition on, or `None` for none.
            Plug-in counts of the conditional transfer entropy fill `n^(2 history + n_conditions + 1)` cells of `n`
            symbols, so they are biased upward on short series with many conditions, and nearest neighbours lose
            precision with many conditioning columns. `'knn'` suits continuous values.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series.

        symbols:
            `None` to read the series as symbols, `'bins'` for bins of equal width, `'quantiles'` for equally populated
            bins, or `'ordinal'` for the rank pattern of every window of values.

        symbols_params:
            The settings of the symbols, or `None` for their defaults, which `SYMBOLS` lists: `n_bins` for bins and
            quantiles, and the length `order` and the steps `delay` between values of an ordinal pattern.

        base:
            The base of the logarithm, 2 for bits.

    Returns:
        result:
            The information among the series, and the symbols they were turned into.

    Raises:
        AnalysisError:
            A choice is unknown, a setting the kind or the symbols do not read is given, a setting is out of range,
            or a condition is no label of the series.

    See Also:
        partial_information: Splits the information of two sources into unique, shared, and synergistic parts.
        local_information: Gives the information at every time step.
        entropy: Measures how unpredictable a series is.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import information
        >>> x, noise = np.random.default_rng(0).normal(size=(2, 20000))
        >>> pair = np.column_stack([x, 0.6 * x + 0.8 * noise])
        >>> information(pair, kind='mutual', kind_params={'method': 'gaussian'}).information.round(2).tolist()
        [[inf, 0.32], [0.32, inf]]
    """
    _validate_source(information, source)
    params = _get_kind_params('information', kind, kind_params, KINDS)
    coding = _get_symbols_params(kind, symbols, symbols_params)
    if 'method' in params:
        _check_choice(
            'information',
            'method',
            params['method'],
            TRANSFER_METHODS if kind == 'transfer' else JOINT_METHODS,
        )
    counts = {name: params[name] for name in ('history', 'lag', 'n_neighbors') if name in params} | {
        name: coding[name] for name in ('n_bins', 'order', 'delay') if name in coding
    }
    small = [f'{name}={value!r}' for name, value in counts.items() if value < 1]
    if small:
        error_msg = f'information has {", ".join(small)}. Use 1 or more.'
        raise AnalysisError(error_msg)
    if params.get('max_delay', 0) < 0 or params.get('dimension', MIN_DIMENSION) < MIN_DIMENSION or base <= 0:
        error_msg = (
            f'information has the settings {params!r} and base={base!r}. Use a max_delay of 0 or more, a dimension '
            'of 2 or more, and a positive base.'
        )
        raise AnalysisError(error_msg)
    series = _read_series(source, variables)
    columns: AnyArray = series.values
    coded = None
    if symbols is not None:
        coded = np.column_stack([_symbolize(column, symbols, coding) for column in series.values.T])
        columns = coded
    measure: float | Array
    if kind in PAIRWISE:
        conditioned = _get_conditions(params.get('conditions'), series.labels)
        given = columns[:, conditioned]
        measure = np.asarray(
            [
                [
                    _compute_pair(
                        kind,
                        first,
                        second,
                        params,
                        base,
                        given=given,
                        same=row == column or row in conditioned or column in conditioned,
                    )
                    for column, second in enumerate(columns.T)
                ]
                for row, first in enumerate(columns.T)
            ],
            dtype=float,
        )
    elif kind in JOINT:
        measure = _compute_joint(kind, columns, params['method'], params['n_neighbors'], base)
    else:
        measure = np.asarray([_compute_series(kind, column, params, base) for column in columns.T], dtype=float)
    return InformationResult(series.labels, measure, coded)


def _get_symbols_params(
    kind: str,
    symbols: str | None,
    symbols_params: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Return the settings of the symbols, the given ones over their defaults."""
    if symbols is None:
        if symbols_params is not None:
            error_msg = f'information has symbols_params={symbols_params!r} but no symbols. Set `symbols`.'
            raise AnalysisError(error_msg)
        return {}
    _check_choice('information', 'symbols', symbols, SYMBOLS)
    if kind == 'kl-divergence':
        error_msg = 'information of kind kl-divergence reads probability vectors, not symbols. Leave symbols=None.'
        raise AnalysisError(error_msg)
    if symbols_params is not None and not isinstance(symbols_params, Mapping):
        error_msg = f'information has symbols_params={symbols_params!r}. Give a dict of the settings or None.'
        raise AnalysisError(error_msg)
    given = dict(symbols_params or {})
    unknown = sorted(set(given) - set(SYMBOLS[symbols]))
    if unknown:
        error_msg = (
            f'information of symbols {symbols!r} does not read {", ".join(map(repr, unknown))} in symbols_params. It '
            f'reads {", ".join(map(repr, SYMBOLS[symbols]))}.'
        )
        raise AnalysisError(error_msg)
    return {**SYMBOLS[symbols], **given}


def _get_conditions(conditions: object, labels: Sequence[str]) -> list[int]:
    """Return the columns of the conditions of the transfer entropy, none for `None`."""
    if conditions is None:
        return []
    if isinstance(conditions, str) or not isinstance(conditions, Sequence) or not set(conditions) <= set(labels):
        error_msg = (
            f'information has conditions={conditions!r}. Give a list of labels of the series, from '
            f'{", ".join(map(repr, labels))}, or None.'
        )
        raise AnalysisError(error_msg)
    return [list(labels).index(label) for label in conditions]


def _compute_pair(
    kind: str,
    first: AnyArray,
    second: AnyArray,
    params: dict[str, Any],
    base: float,
    *,
    given: AnyArray,
    same: bool,
) -> float:
    """Return the mutual information, transfer entropy, or divergence of two series.

    They go from one series to another, and the transfer entropy is conditioned on the columns of `given`. It is NaN
    when `same` marks a series with itself or a condition.
    """
    if kind == 'transfer' and same:
        return math.nan
    if kind == 'mutual' and params['method'] == 'plugin':
        return _mutual_information(first, second, base=base)
    if kind == 'mutual':
        if same:
            return math.inf
        return _total(np.column_stack([first, second]), params['method'], params['n_neighbors']) / math.log(base)
    if kind == 'transfer':
        return _transfer_entropy(
            first,
            second,
            history=params['history'],
            lag=params['lag'],
            base=base,
            method=params['method'],
            n_neighbors=params['n_neighbors'],
            given=given,
        )
    return _kl_divergence(first, second, base=base)


def _compute_series(kind: str, symbols: AnyArray, params: dict[str, Any], base: float) -> float | Array:
    """Return the auto mutual information, storage, or correlation information.

    They are those of one series.
    """
    if kind == 'auto-mutual':
        return _delayed_information(symbols, params['max_delay'], base=base)
    if kind == 'active-storage':
        return _active_information_storage(symbols, params['history'], base=base)
    return _correlation_information(symbols, params['dimension'], base=base)


def _compute_joint(kind: str, columns: AnyArray, method: str, n_neighbors: int, base: float) -> float | Array:
    """Return the total correlations, the O-information, or its gradients.

    They are those of all series together.
    """
    scale = math.log(base)
    if kind == 'total-correlation':
        return _total(columns, method, n_neighbors) / scale
    if kind == 'dual-total-correlation':
        return _dual(columns, method, n_neighbors) / scale
    whole = _o_information(columns, method, n_neighbors, base)
    if kind == 'o-information':
        return whole
    parts = [
        _o_information(np.delete(columns, index, axis=1), method, n_neighbors, base)
        for index in range(columns.shape[1])
    ]
    return whole - np.asarray(parts, dtype=float)


def _rank_index(patterns: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Return the lexicographic rank of every permutation, one per row.

    The rank is its Lehmer code.
    """
    order = patterns.shape[1]
    later_smaller = np.triu(patterns[:, None, :] < patterns[:, :, None], k=1).sum(axis=2)
    weights = np.asarray([math.factorial(order - 1 - position) for position in range(order)], dtype=np.int64)
    return later_smaller.astype(np.int64) @ weights


def _ordinal_patterns(values: npt.ArrayLike, order: int = 3, *, delay: int = 1) -> npt.NDArray[np.int64]:
    """Return the ordinal pattern of every window of a series.

    It is the lexicographic rank of its permutation.
    """
    array = np.asarray(values, dtype=float)
    ordpy = load_module('ordpy', 'information')
    patterns = np.asarray(ordpy.ordinal_sequence(array, dx=order, taux=delay), dtype=np.int64)
    return _rank_index(patterns.reshape(-1, order))


def _symbolize(values: npt.ArrayLike, symbols: str, params: Mapping[str, Any]) -> npt.NDArray[np.int64]:
    """Return a series as bins or ordinal patterns.

    The bins are `n_bins` equal-width or equally filled bins, and the patterns have length `order`.
    """
    array = _read_real(values, 'values')
    if symbols == 'bins':
        edges = np.linspace(array.min(), array.max(), params['n_bins'] + 1)[1:-1]
        return np.digitize(array, edges).astype(np.int64)
    if symbols == 'quantiles':
        edges = np.quantile(array, np.linspace(0, 1, params['n_bins'] + 1)[1:-1])
        return np.digitize(array, edges).astype(np.int64)
    return _ordinal_patterns(array, params['order'], delay=params['delay'])


def _codes(items: Sequence[Hashable]) -> list[int]:
    """Return one integer code per distinct item."""
    table: dict[Hashable, int] = {}
    return [table.setdefault(item, len(table)) for item in items]


def _joint_entropy(*columns: Sequence[Hashable], base: float) -> float:
    """Return the entropy of aligned columns taken together."""
    return _shannon(_codes(list(zip(*columns, strict=True))), base=base)


def _histories(values: npt.NDArray[np.generic], history: int, start: int) -> list[tuple[object, ...]]:
    """Return the `history` values before every time from `start` on.

    The values are one series, or one row per time with the series side by side.
    """
    return [tuple(values[t - history : t].ravel()) for t in range(start, len(values))]


def _kl_divergence(p: npt.ArrayLike, q: npt.ArrayLike, *, base: float = 2.0) -> float:
    """Return the Kullback-Leibler divergence of `p` from a reference `q`.

    Here `p` is a distribution. It is infinite off support.
    """
    return float(stats.entropy(np.asarray(p, dtype=float), np.asarray(q, dtype=float), base=base))


def _correlation_information(symbols: npt.ArrayLike, max_m: int = 8, *, base: float = 2.0) -> Array:
    """Return Lindgren's correlation information `k_m = ΔS_{m-1} - ΔS_m`.

    The block lengths run from 2 to `max_m`.
    """
    differences = np.diff(_block_entropies(symbols, max_m, base=base))
    return -np.diff(differences)


def _mutual_information(first: npt.ArrayLike, second: npt.ArrayLike, *, base: float = 2.0) -> float:
    """Return the mutual information `H(X) + H(Y) - H(X, Y)` of two symbol sequences.

    It uses plug-in counts.
    """
    x, y = list(np.asarray(first).ravel()), list(np.asarray(second).ravel())
    joint = list(zip(x, y, strict=True))
    return _shannon(x, base=base) + _shannon(y, base=base) - _shannon(_codes(joint), base=base)


def _delayed_information(symbols: npt.NDArray[np.generic], max_delay: int, *, base: float) -> Array:
    """Return the mutual information of symbols with themselves delayed.

    The delays run from 0 to `max_delay` steps.
    """
    return np.asarray(
        [
            _mutual_information(symbols[: symbols.size - delay], symbols[delay:], base=base)
            for delay in range(max_delay + 1)
        ],
    )


def _active_information_storage(symbols: npt.ArrayLike, history: int = 1, *, base: float = 2.0) -> float:
    """Return `I(X_t ; X_{t-history}, ..., X_{t-1})`.

    It is the information the past symbols hold about the next one.
    """
    x = np.asarray(symbols).ravel()
    future = [(value,) for value in x[history:]]
    past = _histories(x, history, history)
    return float(
        _joint_entropy(future, base=base) + _joint_entropy(past, base=base) - _joint_entropy(future, past, base=base),
    )


def _knn_transfer(x: Array, y: Array, given: Array, *, history: int, lag: int, k: int) -> float:
    """Return the transfer entropy in nats, conditioned on the past of `given`.

    It uses the nearest-neighbour conditional mutual information.
    """
    start = max(history, lag)
    past = np.column_stack(
        [np.column_stack([y, given])[start - step : y.size - step] for step in range(1, history + 1)],
    )
    ennemi = load_module('ennemi', 'information')
    estimate = ennemi.estimate_mi(y[start:], x[start - lag : x.size - lag], cond=past, k=k)
    return float(np.asarray(estimate).item())


def _transfer_entropy(
    source: npt.ArrayLike,
    target: npt.ArrayLike,
    *,
    history: int = 1,
    lag: int = 1,
    base: float = 2.0,
    method: str = 'plugin',
    n_neighbors: int = 3,
    given: AnyArray | None = None,
) -> float:
    """Return the transfer entropy by plug-in counts or nearest neighbours.

    It is `H(Y_t | Y_past, Z_past) - H(Y_t | Y_past, Z_past, X_{t-lag})`, with `Z` the columns of `given`.
    """
    x, y = np.asarray(source).ravel(), np.asarray(target).ravel()
    conditions = np.empty((y.size, 0)) if given is None else np.asarray(given).reshape(y.size, -1)
    if method == 'knn':
        return _knn_transfer(
            x.astype(float),
            y.astype(float),
            conditions.astype(float),
            history=history,
            lag=lag,
            k=n_neighbors,
        ) / math.log(base)
    start = max(history, lag)
    future = [(value,) for value in y[start:]]
    past = _histories(np.column_stack([y, conditions]) if conditions.shape[1] else y, history, start)
    driver = [(x[t - lag],) for t in range(start, y.size)]
    return float(
        _joint_entropy(future, past, base=base)
        - _joint_entropy(past, base=base)
        - _joint_entropy(future, past, driver, base=base)
        + _joint_entropy(past, driver, base=base),
    )


def _row_codes(columns: AnyArray) -> npt.NDArray[np.int64]:
    """Return one integer code per distinct row."""
    _, codes = np.unique(columns, axis=0, return_inverse=True)
    return np.asarray(codes, dtype=np.int64).ravel()


def _log_determinant(columns: Array) -> float:
    """Return the logarithm of the determinant of the sample covariance of the columns."""
    if columns.shape[1] == 0:
        return 0.0
    _, value = np.linalg.slogdet(np.atleast_2d(np.cov(columns, rowvar=False, bias=True)))
    return float(value)


def _knn_chain(
    target: Array,
    others: Array,
    k: int,
    given: Array | None = None,
    *,
    owner: str = 'information',
) -> float:
    """Return `I(target ; others | given)` in nats.

    It is a chain of k-nearest-neighbour conditional informations, and `owner` is the analysis that asks for it.
    """
    ennemi = load_module('ennemi', owner)
    condition = np.empty((target.size, 0)) if given is None else given
    total = 0.0
    for column in range(others.shape[1]):
        cond = np.column_stack([condition, others[:, :column]])
        estimate = ennemi.estimate_mi(target, others[:, column], cond=cond if cond.shape[1] else None, k=k)
        total += float(np.asarray(estimate).item())
    return total


def _dit_distribution(columns: AnyArray) -> object:
    """Return the `dit` distribution of the empirical frequencies of the rows."""
    counts = Counter(tuple(row) for row in columns.tolist())
    total = sum(counts.values())
    return load_module('dit', 'information').Distribution(list(counts), [count / total for count in counts.values()])


def _total(columns: AnyArray, estimator: str, k: int) -> float:
    """Return the total correlation `Σ H(X_i) - H(X)` of the columns in nats."""
    if estimator == 'plugin':
        return float(
            load_module('dit', 'information').multivariate.total_correlation(
                _dit_distribution(columns),
            ),
        ) * math.log(
            2,
        )
    values = _read_real(columns, 'data')
    if estimator == 'gaussian':
        return -_log_determinant(values / values.std(axis=0)) / 2
    return sum(_knn_chain(values[:, index], values[:, :index], k) for index in range(1, values.shape[1]))


def _dual(columns: AnyArray, estimator: str, k: int) -> float:
    """Return the dual total correlation of the columns in nats.

    It is `H(X) - Σ H(X_i | X_-i)`.
    """
    if estimator == 'plugin':
        return float(
            load_module('dit', 'information').multivariate.dual_total_correlation(
                _dit_distribution(columns),
            ),
        ) * math.log(2)
    values = _read_real(columns, 'data')
    if estimator == 'gaussian':
        precision = np.linalg.inv(np.atleast_2d(np.cov(values, rowvar=False, bias=True)))
        return (_log_determinant(values) + float(np.sum(np.log(np.diag(precision))))) / 2
    parts = sum(_knn_chain(values[:, index], np.delete(values, index, axis=1), k) for index in range(values.shape[1]))
    return parts - _total(values, estimator, k)


def _o_information(columns: AnyArray, estimator: str, k: int, base: float) -> float:
    """Return the O-information in the base of the logarithm.

    It is the total minus the dual total correlation.
    """
    return (_total(columns, estimator, k) - _dual(columns, estimator, k)) / math.log(base)
