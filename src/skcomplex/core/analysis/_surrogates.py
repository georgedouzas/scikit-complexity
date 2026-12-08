"""Test a measure of dependence against surrogates."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import Array, check_random_state
from ._base import _get_kind_params, _read_series, _validate_source
from .types import DataSource

ALTERNATIVES = ('greater', 'less', 'two-sided')
KINDS: dict[str, dict[str, object]] = {
    'shuffle': {},
    'fourier': {'joint': False},
    'aaft': {'joint': False},
    'iaaft': {'joint': False, 'n_iterations': 100},
}


def _measure(analysis: Callable[[Array], object], attribute: str, values: Array) -> float:
    """Return the field of the result of the analysis applied to the values."""
    return float(getattr(analysis(values), attribute))


def _shuffle(values: Array, rng: np.random.Generator, params: Mapping[str, Any]) -> Array:
    """Return the values with every column permuted on its own."""
    return np.column_stack([rng.permutation(column) for column in values.T])


def _randomize_phases(values: Array, rng: np.random.Generator, params: Mapping[str, Any]) -> Array:
    """Return the values with the phases of their Fourier coefficients drawn uniformly."""
    size = values.shape[0]
    coefficients = np.fft.rfft(values, axis=0)
    phases = rng.uniform(0.0, 2 * np.pi, (coefficients.shape[0], 1 if params['joint'] else values.shape[1]))
    phases[0] = 0.0
    if size % 2 == 0:
        phases[-1] = 0.0
    return np.fft.irfft(coefficients * np.exp(1j * phases), n=size, axis=0)


def _rank(values: Array) -> npt.NDArray[np.intp]:
    """Return the rank of every value within its column."""
    return np.argsort(np.argsort(values, axis=0, kind='stable'), axis=0, kind='stable')


def _reorder(values: Array, order: Array) -> Array:
    """Return the sorted values of every column in the order of another array."""
    return np.take_along_axis(np.sort(values, axis=0), _rank(order), axis=0)


def _adjust_amplitudes(values: Array, rng: np.random.Generator, params: Mapping[str, Any]) -> Array:
    """Return the values in the order of a phase-randomised Gaussian copy."""
    gaussian = _reorder(rng.standard_normal(values.shape), values)
    return _reorder(values, _randomize_phases(gaussian, rng, params))


def _iterate_amplitudes(values: Array, rng: np.random.Generator, params: Mapping[str, Any]) -> Array:
    """Return the values matched in turn to the amplitudes of the data."""
    target = np.fft.rfft(values, axis=0)
    surrogate = rng.permutation(values) if params['joint'] else _shuffle(values, rng, params)
    ranks = _rank(surrogate)
    for _ in range(params['n_iterations']):
        overlap = np.conj(target) * np.fft.rfft(surrogate, axis=0)
        if params['joint']:
            overlap = overlap.sum(axis=1, keepdims=True)
        spectral = np.fft.irfft(target * np.exp(1j * np.angle(overlap)), n=values.shape[0], axis=0)
        surrogate = _reorder(values, spectral)
        previous, ranks = ranks, _rank(spectral)
        if np.array_equal(previous, ranks):
            break
    return surrogate


GENERATORS: dict[str, Callable[[Array, np.random.Generator, Mapping[str, Any]], Array]] = {
    'shuffle': _shuffle,
    'fourier': _randomize_phases,
    'aaft': _adjust_amplitudes,
    'iaaft': _iterate_amplitudes,
}


@dataclass(frozen=True)
class SurrogateTestResult:
    """A result of `surrogate_test`, a measure tested against surrogates.

    It holds the measure on the data and on every surrogate, and the p-value, such as 0.05 for three copies of one
    coin flip tested against 19 shuffled surrogates. Shuffled surrogates keep the values of every variable,
    Fourier surrogates its power spectrum, and amplitude-adjusted surrogates both. It reports whether a coupling
    between brain regions, markets, or climate indices is more than chance, and whether a series is more than linear
    Gaussian noise.

    Read more in the user guide, under Analyse.

    Args:
        value:
            The measure on the data.

        surrogates:
            The measure on every surrogate.

        p_value:
            The p-value of the data against the surrogates.

    See Also:
        surrogate_test: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import surrogate_test
        >>> x = np.sin(np.arange(200) / 5)
        >>> surrogate_test(x, analysis=np.mean, attribute='real', kind='fourier', n_surrogates=9).surrogates.shape
        (9,)
    """

    value: float
    surrogates: Array
    p_value: float


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series')))
def surrogate_test(
    source: DataSource,
    *,
    analysis: Callable[[Array], object],
    attribute: str,
    kind: str = 'shuffle',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    n_surrogates: int = 99,
    alternative: str = 'two-sided',
    random_state: int | np.random.Generator | None = None,
) -> SurrogateTestResult:
    """Return the test of an analysis of many variables against surrogates.

    The analysis runs on the data and on `n_surrogates` surrogates, and the field of its result gives the value of
    each. The p-value is the fraction of surrogates, with the data counted among them, at least as extreme as the data,
    such as 0.05 for three copies of one coin flip tested against 19 shuffled surrogates. The kind of surrogate states
    the null hypothesis. A shuffle keeps the values of every variable and breaks its autocorrelation and every link
    between variables, so it tests independent noise. The Fourier kinds keep the autocorrelation of every variable,
    so they test linear Gaussian dynamics, as in Theiler et al. (1992) and Schreiber and Schmitz (1996). The Fourier
    kinds assume a stationary series, and a large jump between the first and the last value adds spurious power at
    high frequencies. It tests whether a coupling between brain regions, markets, or climate indices is more than
    chance, and whether a series is nonlinear.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array with one row per sample and one column per variable.

        analysis:
            The analysis of the variables, a function of an array such as `partial(information, kind='o-information')`,
            applied to the data and to every surrogate.

        attribute:
            The scalar field of the result of the analysis that measures the dependence, such as `'information'`.

        kind:
            `'shuffle'` permutes every variable on its own. `'fourier'` keeps the amplitude of every Fourier coefficient
            of every variable and draws its phases uniformly, keeping the mean, so a surrogate keeps the power spectrum
            and the autocorrelation. `'aaft'` puts the values of the data in the order of a phase-randomised Gaussian
            series of the same ranks, so a surrogate keeps the values exactly and the spectrum approximately. `'iaaft'`
            alternates the exact spectrum and the exact values of the data, so a surrogate keeps the values exactly
            and the spectrum more closely than `'aaft'`.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `joint`, of the
            Fourier kinds, draws one set of phases for every variable, which keeps their cross-spectra, as in Prichard
            and Theiler (1994), where false draws phases for every variable on its own, which breaks the links between
            them. `n_iterations`, of `'iaaft'`, is the largest number of iterations, which stop early once the order of
            the values repeats.

        variables:
            The variables of a trajectory, or `None` for every scalar state or observable.

        n_surrogates:
            The number of surrogates.

        alternative:
            `'greater'`, `'less'`, or `'two-sided'`, the direction in which the data differ from the null hypothesis.

        random_state:
            The seed or the generator of the surrogates.

    Returns:
        result:
            The measure on the data and on every surrogate, and the p-value.

    Raises:
        AnalysisError:
            The kind or the alternative is unknown, a setting the kind does not read is given, `n_iterations` or the
            number of surrogates is below 1, or the analysis is not callable.

    See Also:
        information: Gives the information among series.
        correlation: Gives the correlation of series, of an ensemble, or of a field.

    Examples:
        >>> from functools import partial
        >>> from skcomplex.core.analysis import information, surrogate_test
        >>> bits = [[0, 0, 0], [1, 1, 1]] * 250
        >>> measure = partial(information, kind='o-information')
        >>> surrogate_test(bits, analysis=measure, attribute='information', n_surrogates=19, random_state=0).p_value
        0.05
    """
    _validate_source(surrogate_test, source)
    params = _get_kind_params('surrogate_test', kind, kind_params, KINDS)
    if alternative not in ALTERNATIVES:
        error_msg = f'Unknown alternative {alternative!r}. Use one of {", ".join(ALTERNATIVES)}.'
        raise AnalysisError(error_msg)
    if isinstance(n_surrogates, bool) or not isinstance(n_surrogates, int) or n_surrogates < 1:
        error_msg = f'surrogate_test has n_surrogates={n_surrogates!r}. Use a positive number of surrogates.'
        raise AnalysisError(error_msg)
    iterations = params.get('n_iterations', 1)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        error_msg = f'surrogate_test has n_iterations={iterations!r} in kind_params. Use 1 or more iterations.'
        raise AnalysisError(error_msg)
    if not callable(analysis):
        error_msg = f'The measure of a surrogate test is an analysis function, not {analysis!r}.'
        raise AnalysisError(error_msg)
    values = np.asarray(_read_series(source, variables).values, dtype=float)
    rng = check_random_state(random_state)
    value = _measure(analysis, attribute, values)
    generate = GENERATORS[kind]
    surrogates = np.asarray(
        [_measure(analysis, attribute, generate(values, rng, params)) for _ in range(n_surrogates)],
        dtype=float,
    )
    if alternative == 'greater':
        extreme = int(np.sum(surrogates >= value))
    elif alternative == 'less':
        extreme = int(np.sum(surrogates <= value))
    else:
        center = float(np.mean(surrogates))
        extreme = int(np.sum(np.abs(surrogates - center) >= abs(value - center)))
    return SurrogateTestResult(value, surrogates, (1 + extreme) / (1 + surrogates.size))
