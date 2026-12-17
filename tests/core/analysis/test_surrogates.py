"""Test surrogate tests of measures of dependence."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.core.analysis import SurrogateTestResult, information, surrogate_test
from skcomplex.core.errors import AnalysisError


def _test(kind: str, data: np.ndarray, **settings: object) -> SurrogateTestResult:
    """Return the surrogate test of an information measure of the columns of data."""
    measure = partial(information, kind=kind)
    return surrogate_test(data, analysis=measure, attribute='information', **settings)


def _ar1(size: int, seed: int, coefficient: float = 0.8) -> np.ndarray:
    """Return a linear Gaussian AR(1) series."""
    noise = np.random.default_rng(seed).normal(size=size)
    series = np.zeros(size)
    for step in range(1, size):
        series[step] = coefficient * series[step - 1] + noise[step]
    return series


def _logistic(size: int, start: float = 0.3) -> np.ndarray:
    """Return iterates of the logistic map at r = 4."""
    series = np.empty(size)
    series[0] = start
    for step in range(1, size):
        series[step] = 4 * series[step - 1] * (1 - series[step - 1])
    return series


def _draw(data: np.ndarray, kind: str, n_surrogates: int = 5, **settings: object) -> list[np.ndarray]:
    """Return the surrogates a surrogate test of the data draws."""
    seen: list[np.ndarray] = []

    def record(values: np.ndarray) -> SimpleNamespace:
        seen.append(np.array(values))
        return SimpleNamespace(value=0.0)

    surrogate_test(data, analysis=record, attribute='value', n_surrogates=n_surrogates, kind=kind, **settings)
    return seen[1:]


def _periodogram(values: np.ndarray) -> np.ndarray:
    """Return the squared amplitudes of the Fourier coefficients of every column."""
    return np.abs(np.fft.rfft(values, axis=0)) ** 2


def _asymmetry(values: np.ndarray) -> SimpleNamespace:
    """Return the mean cubed increment, a statistic of time-reversal asymmetry."""
    return SimpleNamespace(value=float(np.mean(np.diff(values[:, 0]) ** 3)))


def _cross_correlation(values: np.ndarray) -> float:
    """Return the circular cross-correlation of two standardised columns at delay 3."""
    centred = (values - values.mean(axis=0)) / values.std(axis=0)
    return float(np.mean(centred[:, 0] * np.roll(centred[:, 1], -3)))


@pytest.mark.extra('analysis')
def test_surrogate_test_independent_variables_are_not_significant():
    """Test that independent bits give a large p-value for their total correlation."""
    data = np.random.default_rng(0).integers(0, 2, (2000, 3))
    test = _test('total-correlation', data, n_surrogates=49, alternative='greater', random_state=1)
    assert test.p_value > 0.05
    assert test.surrogates.shape == (49,)


@pytest.mark.extra('analysis')
def test_surrogate_test_synergy_is_significant():
    """Test that the negative O-information of XOR lies below every surrogate."""
    bits = np.random.default_rng(2).integers(0, 2, (2000, 2))
    data = np.column_stack([bits, bits[:, 0] ^ bits[:, 1]])
    test = _test('o-information', data, n_surrogates=19, alternative='less', random_state=3)
    assert test.value == pytest.approx(-1.0, abs=0.01)
    assert test.p_value == pytest.approx(0.05)


def test_surrogate_test_rejects_invalid_settings():
    """Test that an unknown alternative, no surrogates, and a measure that is not an analysis raise errors."""
    measure = partial(information, kind='total-correlation')
    with pytest.raises(AnalysisError, match='two-sided'):
        surrogate_test([0, 1, 0, 1], analysis=measure, attribute='information', alternative='both')
    with pytest.raises(AnalysisError, match='n_surrogates=0'):
        surrogate_test([0, 1, 0, 1], analysis=measure, attribute='information', n_surrogates=0)
    with pytest.raises(AnalysisError, match='is an analysis'):
        surrogate_test([0, 1, 0, 1], analysis='mean', attribute='information')


def test_surrogate_test_unknown_kind():
    """Test that an unknown kind of surrogate raises an error that lists the kinds."""
    measure = partial(information, kind='total-correlation')
    with pytest.raises(AnalysisError, match='shuffle, fourier, aaft, iaaft'):
        surrogate_test([0, 1, 0, 1], analysis=measure, attribute='information', kind='bootstrap')


@pytest.mark.extra('analysis')
def test_surrogate_test_shuffle_unchanged():
    """Test that the default kind gives the p-value of before and the surrogates of the shuffle."""
    bits = np.array([[0, 0, 0], [1, 1, 1]] * 250)
    test = _test('o-information', bits, n_surrogates=19, random_state=0)
    measure = partial(information, kind='o-information')
    shuffled = surrogate_test(
        bits,
        analysis=measure,
        attribute='information',
        kind='shuffle',
        n_surrogates=19,
        random_state=0,
    )
    assert test.p_value == pytest.approx(0.05)
    np.testing.assert_array_equal(test.surrogates, shuffled.surrogates)
    data = np.random.default_rng(4).normal(size=(50, 2))
    expected = np.random.default_rng(5)
    first = np.column_stack([expected.permutation(column) for column in data.T])
    np.testing.assert_array_equal(_draw(data, 'shuffle', random_state=5)[0], first)


def test_surrogate_test_fourier_keeps_spectrum():
    """Test that every Fourier surrogate keeps the periodogram of an AR(1) series and changes its values."""
    series = _ar1(1000, 0)[:, None]
    for surrogate in _draw(series, 'fourier', random_state=1):
        np.testing.assert_allclose(_periodogram(surrogate), _periodogram(series), rtol=1e-8, atol=1e-8)
        assert not np.allclose(surrogate, series)


def test_surrogate_test_fourier_single_variable_ignores_joint():
    """Test that one variable gets the same Fourier surrogates with joint and separate phases."""
    series = _ar1(101, 2)[:, None]
    joint = _draw(series, 'fourier', random_state=3, kind_params={'joint': True})
    separate = _draw(series, 'fourier', random_state=3, kind_params={'joint': False})
    np.testing.assert_allclose(np.array(joint), np.array(separate))


def test_surrogate_test_fourier_joint_keeps_cross_correlation():
    """Test that joint phases keep the circular cross-correlation and separate phases break it."""
    first = _ar1(1000, 7)
    data = np.column_stack([first, np.roll(first, 3) + 0.5 * np.random.default_rng(6).normal(size=1000)])
    for surrogate in _draw(data, 'fourier', random_state=8, kind_params={'joint': True}):
        assert _cross_correlation(surrogate) == pytest.approx(_cross_correlation(data), abs=1e-8)
    separate = _draw(data, 'fourier', n_surrogates=99, random_state=9, kind_params={'joint': False})
    assert _cross_correlation(data) > 0.5
    assert abs(np.mean([_cross_correlation(surrogate) for surrogate in separate])) < 0.1


def test_surrogate_test_amplitude_kinds_keep_values():
    """Test that AAFT and IAAFT surrogates keep the values, and that IAAFT matches the spectrum better."""
    series = np.exp(_ar1(1000, 10) / 3)[:, None]
    target = _periodogram(series)[1:]
    aaft = _draw(series, 'aaft', random_state=11)
    iaaft = _draw(series, 'iaaft', random_state=11)
    for surrogate in [*aaft, *iaaft]:
        np.testing.assert_array_equal(np.sort(surrogate, axis=0), np.sort(series, axis=0))
    errors = [
        np.mean([np.mean(np.abs(_periodogram(item)[1:] - target) / target) for item in surrogates])
        for surrogates in (aaft, iaaft)
    ]
    assert errors[1] < errors[0]


def test_surrogate_test_joint_amplitude_kinds_keep_values():
    """Test that joint AAFT and IAAFT surrogates of two variables keep the values of each."""
    first = _ar1(300, 12)
    data = np.column_stack([first, np.roll(first, 2) ** 3])
    iaaft = _draw(data, 'iaaft', random_state=13, kind_params={'joint': True, 'n_iterations': 20})
    aaft = _draw(data, 'aaft', random_state=13, kind_params={'joint': True})
    for surrogate in [*iaaft, *aaft]:
        np.testing.assert_array_equal(np.sort(surrogate, axis=0), np.sort(data, axis=0))


@pytest.mark.slow
def test_surrogate_test_iaaft_rejects_logistic_map():
    """Test that IAAFT surrogates reject linear dynamics for the logistic map."""
    test = surrogate_test(_logistic(1000), analysis=_asymmetry, attribute='value', kind='iaaft', random_state=0)
    assert test.p_value == pytest.approx(0.01)


@pytest.mark.slow
def test_surrogate_test_iaaft_keeps_linear_process():
    """Test that IAAFT surrogates do not reject linear dynamics for AR(1) series."""
    for seed in range(20):
        test = surrogate_test(_ar1(1000, seed), analysis=_asymmetry, attribute='value', kind='iaaft', random_state=seed)
        assert test.p_value > 0.05


def test_surrogate_test_rejects_invalid_kind_params():
    """Test that fewer than one iteration and a setting of another kind raise errors."""
    measure = partial(information, kind='total-correlation')
    with pytest.raises(AnalysisError, match='n_iterations'):
        surrogate_test(
            [0, 1, 0, 1],
            analysis=measure,
            attribute='information',
            kind='iaaft',
            kind_params={'n_iterations': 0},
        )
    with pytest.raises(AnalysisError, match="'joint'"):
        surrogate_test([0, 1, 0, 1], analysis=measure, attribute='information', kind_params={'joint': True})
