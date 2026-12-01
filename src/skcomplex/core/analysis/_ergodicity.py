"""Diagnose ergodicity."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import Array
from ._base import _get_kind_params, _read_series, _validate_source
from ._markov import _stationary_distribution
from .types import DataSource

MIN_RUNS = 2
FIT_POINTS = 50
KINDS: dict[str, dict[str, object]] = {
    'breaking': {},
    'metric': {'start': 0.01, 'dt': 1.0},
    'distance': {'bins': 20},
    'invariant-density': {'bins': 100, 'value_range': None},
    'ulam': {'bins': None, 'n_samples': 100},
}
ENSEMBLE_DIMENSIONS = 2


@dataclass(frozen=True)
class ErgodicityResult:
    """A result of `ergodicity`, whether a time average equals an ensemble average.

    It holds the measure of the kind, such as an ergodicity breaking of 0 for two runs
    that visit the same values and near 1 for runs frozen in their own states. It tells whether one long run of a gas,
    a wealth process, or a neuron stands for the whole ensemble.

    Read more in the user guide, under Analyse.

    Args:
        ergodicity_breaking:
            The ergodicity-breaking parameter, of `'breaking'`.

        times:
            The times of the columns, of `'metric'`.

        metric:
            The fluctuation metric at every time, of `'metric'`.

        exponent:
            The slope of `log metric` against `log time` at log-spaced later times, -1 for ergodic runs and 0 for
            frozen ones, of `'metric'`.

        ergodicity_distance:
            The median distance between the law of every run and that of the ensemble, of `'distance'`.

        edges:
            The edges of the bins or of the cells, of the density kinds.

        density:
            The density in every bin or cell, of the density kinds.

        transition_matrix:
            The probability that a point of every cell lands in every cell, of `'ulam'`.

    See Also:
        ergodicity: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import ergodicity
        >>> ergodicity([[0.0, 0.0], [1.0, 1.0]], kind='distance').ergodicity_distance
        0.5
    """

    ergodicity_breaking: float | None = None
    times: Array | None = None
    metric: Array | None = None
    exponent: float | None = None
    ergodicity_distance: float | None = None
    edges: Array | None = None
    density: Array | None = None
    transition_matrix: Array | None = None


@carry_tags(
    Tags(
        'analysis',
        analysis_tags=AnalysisTags(
            'series',
            kinds={'breaking': 'ensemble', 'metric': 'ensemble', 'distance': 'ensemble'},
        ),
    ),
)
def ergodicity(
    source: DataSource | Callable[[Array], Array],
    *,
    kind: str = 'breaking',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
) -> ErgodicityResult:
    """Return whether a time average equals an ensemble average, of one kind.

    The ensemble kinds read one row per run and one column per time, such as `ExperimentResult.get_ensemble` returns,
    and compare what one run visits over time with what all runs visit, such as a breaking of 0 for two runs that swap
    between 1 and -1. The density kinds read one long run or a map of the line and give the density it settles to. It
    asks whether the growth of one fortune, the motion of one gas molecule, or one firing neuron stands for the whole
    ensemble.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The runs of an ensemble, one row per run, for the ensemble kinds, the trajectory or the values of one run
            for `'invariant-density'`, or the map, a function of an array of points, for `'ulam'`.

        kind:
            What to return. `'breaking'` gives the variance across runs of the time averages over the variance of all
            the values, near 0 for ergodic runs longer than their relaxation time and near 1 when every run is frozen
            in its own state. `'metric'` gives the fluctuation metric of Thirumalai and Mountain, the mean square
            deviation of the running time averages from their ensemble mean, which decays as `1 / t` for ergodic runs
            and levels off for frozen ones. `'distance'` gives the median total variation distance between the values
            one run visits over time and the values of all runs, after Lesmana et al. (2026), near 0 for ergodic runs
            and near `1 - p` when every run stays in its own state of ensemble weight `p`. `'invariant-density'` gives
            the histogram density of the values of a long run. `'ulam'` gives the Markov chain of a map on the cells
            between the edges `bins` by Ulam's method, and the density of its stationary vector.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `start` is the
            fraction of the run after which the exponent of the metric is fitted, at 50 log-spaced times, and `dt` the
            time between the columns of the runs. `bins` is the number of bins or their edges, the increasing edges of
            the cells of `'ulam'`, and `value_range` the range of the bins, or `None` for the range of the values.
            `n_samples` is the number of evenly spaced points per cell of `'ulam'`.

        variables:
            The variable of a trajectory whose values `'invariant-density'` reads, or `None` for the first one.

    Returns:
        result:
            The diagnostic of the kind.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, a setting is out of range, the edges of
            the Ulam chain are missing, the map is not callable, or the ensemble has fewer than two runs.

    See Also:
        irreversibility: Measures how far a run is from its reverse in time.
        markov: Estimates a Markov chain from a run.

    Examples:
        >>> from skcomplex.core.analysis import ergodicity
        >>> runs = [[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]]
        >>> ergodicity(runs).ergodicity_breaking
        0.0
    """
    _validate_source(ergodicity, source)
    params = _get_kind_params('ergodicity', kind, kind_params, KINDS)
    if kind == 'ulam' and params['bins'] is None:
        error_msg = "ergodicity of kind 'ulam' needs the edges of the cells. Set kind_params={'bins': ...}."
        raise AnalysisError(error_msg)
    n_samples, dt = params.get('n_samples', 1), params.get('dt', 1.0)
    if n_samples < 1 or dt <= 0:
        error_msg = f'ergodicity has n_samples={n_samples!r} and dt={dt!r}. Use positive values.'
        raise AnalysisError(error_msg)
    if kind == 'ulam':
        if not callable(source):
            error_msg = (
                f'ergodicity of kind ulam reads a map, not {type(source).__name__}. Pass a function of an array of '
                'points.'
            )
            raise AnalysisError(error_msg)
        return _ulam(source, np.asarray(params['bins'], dtype=float), n_samples)
    if callable(source):
        error_msg = f'ergodicity of kind {kind!r} reads data, not a function.'
        raise AnalysisError(error_msg)
    if kind == 'invariant-density':
        values = _read_series(source, variables).values[:, 0].astype(float)
        density, found = np.histogram(values, bins=params['bins'], range=params['value_range'], density=True)
        return ErgodicityResult(edges=found, density=density)
    runs = np.asarray(source, dtype=float)
    times = np.arange(1, runs.shape[-1] + 1) * dt
    if runs.ndim != ENSEMBLE_DIMENSIONS or runs.shape[0] < MIN_RUNS:
        error_msg = f'The diagnostics need at least two runs, one row per run, not an array of shape {runs.shape}.'
        raise AnalysisError(error_msg)
    if kind == 'breaking':
        spread = float(runs.var())
        breaking = float(runs.mean(axis=1).var() / spread) if spread > 0 else 0.0
        return ErgodicityResult(ergodicity_breaking=breaking)
    if kind == 'metric':
        metric = (np.cumsum(runs, axis=1) / np.arange(1, runs.shape[1] + 1)).var(axis=0)
        first = max(int(params['start'] * times.size), 1)
        spaced = np.unique(np.geomspace(first, times.size, FIT_POINTS).astype(int) - 1)
        fitted = spaced[(times[spaced] > 0) & (metric[spaced] > 0)]
        exponent = float(np.polyfit(np.log(times[fitted]), np.log(metric[fitted]), 1)[0]) if fitted.size > 1 else 0.0
        return ErgodicityResult(times=times, metric=metric, exponent=exponent)
    found = np.histogram_bin_edges(runs, bins=params['bins'])
    ensemble = np.histogram(runs, bins=found)[0] / runs.size
    distances = [0.5 * np.abs(np.histogram(run, bins=found)[0] / run.size - ensemble).sum() for run in runs]
    return ErgodicityResult(ergodicity_distance=float(np.median(distances)))


def _ulam(mapping: Callable[[Array], Array], grid: Array, samples: int) -> ErgodicityResult:
    """Return the Ulam chain of the map and the density of its stationary vector."""
    cells = grid.size - 1
    offsets = (np.arange(samples) + 0.5) / samples
    points = grid[:-1, None] + np.diff(grid)[:, None] * offsets[None, :]
    landed = np.searchsorted(grid, np.asarray(mapping(points.ravel())), side='right') - 1
    landed = np.clip(landed, 0, cells - 1)
    origins = np.repeat(np.arange(cells), samples)
    counts = np.bincount(origins * cells + landed, minlength=cells * cells).reshape(cells, cells)
    transition_matrix = counts / samples
    return ErgodicityResult(
        edges=grid,
        density=_stationary_distribution(transition_matrix) / np.diff(grid),
        transition_matrix=transition_matrix,
    )
