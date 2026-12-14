"""Fit laws to samples."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import Array, check_random_state
from ._base import _get_kind_params, _read_real, _read_samples_of, _validate_source
from ._utils import load_module
from .types import DataSource

NAMED_LAWS = {
    'exponential': stats.expon,
    'normal': stats.norm,
    'lognormal': stats.lognorm,
    'gamma': stats.gamma,
    'maxwell': stats.maxwell,
    'rayleigh': stats.rayleigh,
    'uniform': stats.uniform,
}
ALTERNATIVES = {
    'exponential': 'exponential',
    'lognormal': 'lognormal',
    'stretched-exponential': 'stretched_exponential',
    'truncated-power-law': 'truncated_power_law',
}
KINDS: dict[str, dict[str, object]] = {
    'power': {
        'minimum': None,
        'maximum': None,
        'discrete': False,
        'n_resamples': 100,
        'n_candidates': 50,
        'compare_with': tuple(ALTERNATIVES),
    },
    'stable': {},
    'extreme-value': {'block': None},
    **{kind: {'fixed': None, 'n_simulations': 199} for kind in NAMED_LAWS},
}
MIN_TAIL = 10
MIN_BLOCKS = 10
GAUSSIAN_TOLERANCE = 1e-6


@dataclass(frozen=True)
class _PowerLawFit:
    """Power law fitted to the tail of samples by `powerlaw`.

    It holds the exponent, the lower cutoff, the Kolmogorov-Smirnov distance, and the comparison of the power law with
    a named alternative, which returns the log-likelihood ratio and its p-value.
    """

    alpha: float
    cutoff: float
    distance: float
    compare: Callable[[str, str], tuple[float, float]]


@dataclass(frozen=True)
class FitLawResult:
    """A result of `fit_law`, a law fitted to a pooled sample.

    It holds the fitted parameters of the law with how well it fits, such as an exponent near 2.5 for
    samples drawn from `p(x) ∝ x^-2.5`. It reports whether the sizes of earthquakes, cities, or firms follow a power
    law, and the scale of the energies of a gas.

    Read more in the user guide, under Analyse.

    Args:
        labels:
            The label of every series.

        exponent:
            The exponent `alpha` of the density of the power law, for `'power'`.

        minimum:
            The lower cutoff of the power law, for `'power'`.

        maximum:
            The upper cutoff of the power law, or `None` without one.

        statistic:
            The Kolmogorov-Smirnov distance between the tail and the power law, or between the sample and a named law.

        p_value:
            For the power law, the share of bootstrap samples from the fit whose distance exceeds `statistic`, or
            `None` without resamples, values above 0.1 not rejecting it. For a named law, the Monte Carlo p-value,
            values below the significance level rejecting it.

        n_tail:
            The number of samples between the cutoffs of the power law, for `'power'`.

        comparisons:
            For every alternative of `compare_with`, the log-likelihood ratio of the power law against it, positive
            when the power law fits better, and its p-value, for `'power'`.

        index:
            The stability index of the stable law, 2 for the normal law, for `'stable'`.

        skewness:
            The skewness of the stable law, 0 at an index of 2, where it is not identified, for `'stable'`.

        shape:
            The shape `xi` of the extreme-value law, 0 for the Gumbel class, positive for the Fréchet class of heavy
            tails, and negative for the Weibull class of bounded tails, for `'extreme-value'`.

        location:
            The location of the stable law in the `S0` parametrisation, or of the extreme-value law.

        scale:
            The scale of the stable or the extreme-value law.

        maxima:
            The maximum of every block of the extreme-value law, for `'extreme-value'`.

        parameters:
            The fitted and fixed parameters of a named law.

    See Also:
        fit_law: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import fit_law
        >>> sample = np.random.default_rng(0).exponential(2.0, 1000)
        >>> fit = fit_law(sample, kind='exponential', kind_params={'fixed': {'loc': 0}}, random_state=0)
        >>> round(fit.parameters['scale'], 0), fit.p_value > 0.05
        (2.0, True)
    """

    labels: list[str]
    exponent: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    statistic: float | None = None
    p_value: float | None = None
    n_tail: int | None = None
    comparisons: dict[str, tuple[float, float]] | None = None
    index: float | None = None
    skewness: float | None = None
    shape: float | None = None
    location: float | None = None
    scale: float | None = None
    maxima: Array | None = None
    parameters: dict[str, float] | None = None


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series'), extras=frozenset({'analysis'})))
def fit_law(
    source: DataSource,
    *,
    kind: str = 'power',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    group: str | None = None,
    random_state: int | np.random.Generator | None = None,
) -> FitLawResult:
    """Return the law fitted to the values of a source, pooled into one sample.

    It pools the series of a trajectory or an array, or the speeds of the agents of a trajectory at every frame, into
    one sample and fits the law to it, such as an exponent near 2.5 for samples drawn from `p(x) ∝ x^-2.5`. It tests
    whether the sizes of earthquakes, cities, or firms follow a power law, and whether the energies of a gas or the
    money of traders are exponential.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array of samples.

        kind:
            The law to fit. `'power'` fits `p(x) ∝ x^-alpha` to the tail of the positive samples by maximum likelihood,
            with the method of Clauset, Shalizi, and Newman. The lower cutoff makes the Kolmogorov-Smirnov distance
            between the tail and the fit smallest, unless `minimum` fixes it. The goodness of fit is the share of
            `n_resamples` bootstrap samples whose distance exceeds that of the data, and the law is compared with every
            alternative of `compare_with` by a likelihood ratio test. Discrete samples use the exact discrete
            likelihood, and the warnings of `powerlaw` about its optimiser are silenced. `'stable'` fits the Lévy
            stable law by the quantile method of McCulloch, and reports its location in the `S0` parametrisation of
            Nolan, which is continuous in the index. It is `loc1 + beta * scale * tan(pi * alpha / 2)` for the
            location `loc1` of SciPy's default `S1`, or `loc1 + beta * scale * 2 / pi * log(scale)` at an index of 1.
            `'extreme-value'` fits the generalized extreme value law by maximum likelihood to the maxima of blocks of
            `block` samples. `'exponential'`, `'normal'`, `'lognormal'`, `'gamma'`, `'maxwell'`, `'rayleigh'`, and
            `'uniform'` fit the free parameters of the named law and test it with a Monte Carlo Kolmogorov-Smirnov
            test of `n_simulations` samples that accounts for the fit.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `minimum` and
            `maximum` are fixed lower and upper cutoffs of the power law, or `None` to choose the lower one and to have
            no upper one. `discrete` is whether the samples of the power law are integers, such as avalanche sizes.
            `n_resamples` is the number of bootstrap samples for the p-value of the power law, 0 for none,
            `n_candidates` the largest number of lower cutoffs tried, and `compare_with` the alternatives the power law
            is compared with, among `'exponential'`, `'lognormal'`, `'stretched-exponential'`, and
            `'truncated-power-law'`. `block` is the number of samples per block of the extreme-value law. `fixed` holds
            the parameters of a named law held fixed by SciPy name, such as `{'loc': 0}`, or `None` to fit all, and
            `n_simulations` the number of Monte Carlo samples of its null distribution.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series.

        group:
            The path of the agent or particle group whose speeds are read, or `None` for the series of a trajectory, or
            the first group of a trajectory without series.

        random_state:
            The seed or the generator of the bootstrap of the power law and of the Monte Carlo samples of a named law.

    Returns:
        result:
            The fitted law.

    Raises:
        AnalysisError:
            The kind or an alternative is unknown, a setting the kind does not read is given, a needed setting is
            missing, or the sample is too small for the fit.

    See Also:
        distribution: Measures the shape of a distribution without fitting a law.
        scaling: Fits how a measure grows with the size of a sample.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import fit_law
        >>> samples = (1 - np.random.default_rng(0).random(5000)) ** (-1 / 1.5)
        >>> round(fit_law(samples, kind_params={'minimum': 1.0, 'n_resamples': 0}).exponent, 1)
        2.5
    """
    _validate_source(fit_law, source)
    params = _get_kind_params('fit_law', kind, kind_params, KINDS)
    unknown = [name for name in params.get('compare_with', ()) if name not in ALTERNATIVES]
    if unknown:
        error_msg = f'fit_law has compare_with={params["compare_with"]!r}. Use some of {", ".join(ALTERNATIVES)}.'
        raise AnalysisError(error_msg)
    if kind == 'extreme-value' and params['block'] is None:
        error_msg = (
            "fit_law of kind 'extreme-value' needs the number of samples per block. Set kind_params={'block': ...}."
        )
        raise AnalysisError(error_msg)
    series = _read_samples_of(source, variables, group)
    values = _read_real(series.values, 'values').ravel()
    labels = series.labels
    if kind == 'power':
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', module=r'powerlaw\.')
            return _fit_power(values, labels, params, random_state)
    if kind == 'stable':
        return _fit_stable(values, labels)
    if kind == 'extreme-value':
        return _fit_extreme_value(values, labels, params['block'])
    result = stats.goodness_of_fit(
        NAMED_LAWS[kind],
        values,
        known_params=dict(params['fixed'] or {}),
        statistic='ks',
        n_mc_samples=params['n_simulations'],
        rng=check_random_state(random_state),
    )
    return FitLawResult(
        labels,
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        parameters={name: float(value) for name, value in result.fit_result.params._asdict().items()},
    )


def _fit_bootstrap(
    array: Array,
    fit: _PowerLawFit,
    tail: int,
    minimum: float | None,
    maximum: float | None,
    *,
    discrete: bool,
    bootstrap: int,
    candidates: int,
    random_state: int | np.random.Generator | None,
) -> float:
    """Return the share of synthetic samples farther from their fit.

    A synthetic sample is a power-law tail and a resampled body.
    """
    alpha, cutoff, distance = fit.alpha, fit.cutoff, fit.distance
    rng = check_random_state(random_state)
    body = array[array < cutoff]
    exceed = 0
    for _ in range(bootstrap):
        in_tail = rng.random(array.size) < tail / array.size
        synthetic = np.concatenate(
            [
                _sample_power_law(int(in_tail.sum()), alpha, cutoff, rng, discrete=discrete),
                rng.choice(body, int((~in_tail).sum())) if body.size else np.zeros(0),
            ],
        )
        if minimum is None:
            refit = _best_fit(synthetic, maximum, discrete=discrete, candidates=candidates)
        else:
            refit = _fit_at(synthetic, minimum, maximum, discrete=discrete)
        exceed += refit.distance >= distance
    return exceed / bootstrap


def _fit_power(
    values: Array,
    labels: list[str],
    params: dict[str, Any],
    random_state: int | np.random.Generator | None,
) -> FitLawResult:
    """Fit a power law to the tail of the positive samples, and test and compare it.

    It is compared with the alternatives.
    """
    minimum, maximum, discrete = params['minimum'], params['maximum'], params['discrete']
    bootstrap, candidates = params['n_resamples'], params['n_candidates']
    array = values[values > 0]
    upper = np.inf if maximum is None else maximum
    if minimum is None:
        fit = _best_fit(array, maximum, discrete=discrete, candidates=candidates)
    else:
        inside = array[(array >= minimum) & (array <= upper)]
        if inside.size < MIN_TAIL:
            error_msg = (
                f'Only {inside.size} samples lie at or above minimum = {minimum}. A fit needs at least '
                f'{MIN_TAIL}. Lower the minimum or give more samples.'
            )
            raise AnalysisError(error_msg)
        fit = _fit_at(array, float(minimum), maximum, discrete=discrete)
    cutoff = fit.cutoff
    tail = int(np.sum((array >= cutoff) & (array <= upper)))
    p_value = (
        _fit_bootstrap(
            array,
            fit,
            tail,
            minimum,
            maximum,
            discrete=discrete,
            bootstrap=bootstrap,
            candidates=candidates,
            random_state=random_state,
        )
        if bootstrap
        else None
    )
    comparisons = {}
    for name in params['compare_with']:
        ratio, compared = fit.compare('power_law', ALTERNATIVES[name])
        comparisons[name] = (float(ratio), float(compared))
    return FitLawResult(
        labels,
        exponent=fit.alpha,
        minimum=cutoff,
        maximum=maximum,
        statistic=fit.distance,
        p_value=p_value,
        n_tail=tail,
        comparisons=comparisons,
    )


def _fit_extreme_value(values: Array, labels: list[str], block: int | None) -> FitLawResult:
    """Fit the generalized extreme-value law to the maxima of blocks of samples."""
    if block is None:
        error_msg = "fit_law of kind 'extreme-value' needs the size of a block. Set kind_params={'block': ...}."
        raise AnalysisError(error_msg)
    count = values.size // block
    if count < MIN_BLOCKS:
        error_msg = (
            f'{values.size} samples fill {count} blocks of {block}. A fit needs at least {MIN_BLOCKS} '
            'blocks. Use smaller blocks or give more samples.'
        )
        raise AnalysisError(error_msg)
    maxima = values[: count * block].reshape(count, block).max(axis=1)
    shape, location, scale = stats.genextreme.fit(maxima)
    return FitLawResult(
        labels,
        shape=float(-shape),
        location=float(location),
        scale=float(scale),
        maxima=maxima,
    )


def _fit_stable(values: Array, labels: list[str]) -> FitLawResult:
    """Return the stable law of McCulloch's quantile estimate, located in `S0`.

    The skewness is 0 at an index of 2, where it is not identified.
    """
    index, skewness, location, scale = (float(value) for value in stats.levy_stable._fitstart(values))
    if stats.levy_stable.parameterization == 'S1':
        shift = 2 / np.pi * np.log(scale) if index == 1 else np.tan(np.pi * index / 2)
        location += skewness * scale * float(shift)
    if abs(index - 2) < GAUSSIAN_TOLERANCE:
        skewness = 0.0
    return FitLawResult(labels, index=index, skewness=skewness, location=location, scale=scale)


def _fit_at(array: Array, minimum: float, maximum: float | None, *, discrete: bool) -> _PowerLawFit:
    """Return the maximum-likelihood power law of the samples between the cutoffs."""
    fit = load_module('powerlaw', 'fit_law').Fit(
        array,
        xmin=minimum,
        xmax=maximum,
        discrete=discrete,
        estimate_discrete=False,
        verbose=False,
    )
    return _PowerLawFit(float(fit.power_law.alpha), float(fit.xmin), float(fit.power_law.D), fit.distribution_compare)


def _cutoffs(array: Array, maximum: float | None, candidates: int) -> Array:
    """Return up to `candidates` lower cutoffs.

    Every cutoff leaves at least `MIN_TAIL` samples in the tail.
    """
    inside = np.sort(array if maximum is None else array[array <= maximum])
    distinct = np.unique(inside)
    above = inside.size - np.searchsorted(inside, distinct)
    distinct = distinct[above >= MIN_TAIL]
    if distinct.size > candidates:
        distinct = distinct[np.unique(np.linspace(0, distinct.size - 1, candidates).astype(int))]
    return distinct


def _best_fit(array: Array, maximum: float | None, *, discrete: bool, candidates: int) -> _PowerLawFit:
    """Return the power law of the candidate cutoff with the least KS distance.

    The lower cutoff minimises the Kolmogorov-Smirnov distance over the candidates.
    """
    cutoffs = _cutoffs(array, maximum, candidates)
    if cutoffs.size == 0:
        error_msg = f'No cutoff leaves at least {MIN_TAIL} samples in the tail. Give more samples.'
        raise AnalysisError(error_msg)
    fits = [_fit_at(array, float(cutoff), maximum, discrete=discrete) for cutoff in cutoffs]
    return min(fits, key=lambda fit: fit.distance)


def _sample_power_law(
    size: int,
    alpha: float,
    minimum: float,
    rng: np.random.Generator,
    *,
    discrete: bool,
) -> Array:
    """Return samples of a power law above `minimum`.

    They are rounded with Clauset's approximation when discrete.
    """
    uniform = rng.random(size)
    if discrete:
        return np.floor((minimum - 0.5) * (1 - uniform) ** (-1 / (alpha - 1)) + 0.5)
    return minimum * (1 - uniform) ** (-1 / (alpha - 1))
