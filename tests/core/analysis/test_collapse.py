"""Test the collapse analysis of finite-size scaling, aging, distributions scaled by age, and crossings."""

import math

import numpy as np
import pytest

from skcomplex.core.analysis import DataCollapseResult, clusters, correlation, data_collapse, distribution
from skcomplex.core.errors import AnalysisError
from skcomplex.systems.physics.statistical_mechanics import IsingSystem

from .conftest import ISING_SIZES, ISING_TEMPERATURES

CRITICAL = 2 / math.log(1 + math.sqrt(2))
PERCOLATION = 0.5927


def _collapse(kind: str, source: object, **settings: object) -> DataCollapseResult:
    """Return the collapse analysis of a source for one kind, run."""
    return data_collapse(source, kind=kind, kind_params=settings)


def _susceptibilities(magnetizations: dict[int, list[np.ndarray]]) -> dict[int, np.ndarray]:
    """Return the susceptibility `N var(|m|) / T` of every size at every temperature."""
    return {
        side: side**2
        * distribution(np.column_stack(samples), kind='moments', kind_params={'absolute': True}).variance
        / np.asarray(ISING_TEMPERATURES)
        for side, samples in magnetizations.items()
    }


def _spanning(grids: list[np.ndarray]) -> float:
    """Return the share of grids with a cluster joining the opposite edges of their first axis."""
    return clusters(grids, kind='spanning').probability


def _trap_renewals(rng: np.random.Generator, walkers: int, horizon: float) -> list[np.ndarray]:
    """Return the jump times of walkers in Bouchaud's trap system with T / T_g = 0.5, waiting times of exponent 1/2."""
    jumps = []
    for _ in range(walkers):
        times = np.cumsum(rng.random(64) ** (-1 / 0.5))
        while times[-1] < horizon:
            times = np.concatenate([times, times[-1] + np.cumsum(rng.random(64) ** (-1 / 0.5))])
        jumps.append(times)
    return jumps


@pytest.mark.slow
def test_scaling_collapse_same_on_two_transitions(ising_magnetizations):
    """Test that the Ising susceptibility and the spanning probability collapse better than with wrong exponents."""
    susceptibilities = _susceptibilities(ising_magnetizations)
    grid = ISING_TEMPERATURES
    exact = _collapse('scaling', susceptibilities, control_values=grid, critical=CRITICAL, nu=1.0, exponent=7 / 4)
    wrong = _collapse('scaling', susceptibilities, control_values=grid, critical=CRITICAL, nu=1.2, exponent=7 / 4 * 1.2)
    fitted = _collapse(
        'scaling',
        susceptibilities,
        control_values=grid,
        critical=CRITICAL,
        nu=1.3,
        exponent=7 / 4,
        fit=('nu',),
    )
    assert exact.quality < wrong.quality
    assert fitted.nu == pytest.approx(1, rel=0.1)
    rng = np.random.default_rng(0)
    probabilities = np.linspace(0.56, 0.62, 13)
    spanning = {
        side: np.asarray(
            [_spanning([rng.random((side, side)) < p for _ in range(600)]) for p in probabilities],
        )
        for side in (16, 32, 64)
    }
    exact = _collapse('scaling', spanning, control_values=probabilities, critical=PERCOLATION, nu=4 / 3)
    wrong = _collapse('scaling', spanning, control_values=probabilities, critical=PERCOLATION, nu=4 / 3 * 1.2)
    fitted = _collapse('scaling', spanning, control_values=probabilities, critical=PERCOLATION, nu=1.0, fit=('nu',))
    assert exact.quality < wrong.quality
    assert fitted.nu == pytest.approx(4 / 3, rel=0.1)
    with pytest.raises(AnalysisError, match='at least 2 sizes'):
        _collapse('scaling', {32: spanning[32]}, control_values=probabilities, critical=PERCOLATION, nu=1.0)


@pytest.mark.slow
def test_two_time_correlation_aging_on_two_domains():
    """Test that an Ising quench and the trap system age: correlations grow with the age and collapse on tau / t_w."""
    system = IsingSystem(shape=256, temperature=1.0, sampler='glauber', random_state=0).prepare()
    # One quench gives a ratio spread between 0.01 and 0.13 by seed, so the curves average four seeded quenches.
    quenches = [
        system.set_params(random_state=seed).prepare().simulate(horizon=np.arange(401.0)) for seed in range(4, 8)
    ]
    runs = [quench.get_lattice('spins.spin') for quench in quenches]
    waiting, lags = [50, 100, 200], np.arange(0, 200)
    ising = correlation(np.stack(runs), kind='two-time', kind_params={'waiting': waiting, 'lags': lags})
    horizon = 1000.0
    renewals = _trap_renewals(np.random.default_rng(1), 20_000, horizon)
    grid = np.arange(0, 1001, 5.0)
    counts = np.asarray([np.searchsorted(times, grid, side='right') for times in renewals])
    trap_waiting = [20, 40, 80]
    trap_lags = np.arange(0, 21)
    trap_curves = np.asarray(
        [[np.mean(counts[:, start] == counts[:, start + lag]) for lag in trap_lags] for start in trap_waiting],
    )
    cases = ((ising.correlation, waiting, lags, 1.0), (trap_curves, trap_waiting, trap_lags, 5.0))
    for curves, starts, steps, scale in cases:
        assert np.all(np.diff(curves[:, 10]) > 0)
        collapse = _collapse('aging', curves, waiting=np.asarray(starts) * scale, lags=steps * scale)
        assert collapse.ratio_spread < 0.05
        assert collapse.time_spread > collapse.ratio_spread


@pytest.mark.slow
def test_collapse_distributions_trap_system():
    """Test that the trapping times of the traps occupied at ages 10^3, 10^4, and 10^5 collapse within 10 percent."""
    renewals = _trap_renewals(np.random.default_rng(2), 20_000, 1e5)
    samples = {}
    for age in (1e3, 1e4, 1e5):
        durations = []
        for times in renewals:
            index = np.searchsorted(times, age)
            start = times[index - 1] if index > 0 else 0.0
            durations.append(times[index] - start)
        samples[age] = np.asarray(durations)
    collapse = _collapse('distribution', samples, bins=np.geomspace(0.3, 3, 5))
    assert collapse.spread < 0.1
    assert collapse.densities.shape == (3, 4)


@pytest.mark.slow
def test_crossings_of_moment_ratios_at_the_ising_critical_point(ising_magnetizations):
    """Test that the moment-ratio cumulants of Ising lattices of sides 16, 32, and 64 cross within 1 percent of T_c."""
    cumulants = {
        side: distribution(np.column_stack(ising_magnetizations[side]), kind='moment-ratio').cumulant
        for side in ISING_SIZES
    }
    crossings = _collapse('crossings', cumulants, control_values=ISING_TEMPERATURES).crossings
    np.testing.assert_allclose(crossings, CRITICAL, rtol=0.01)
    np.testing.assert_array_equal(
        _collapse('crossings', [cumulants[side] for side in ISING_SIZES], control_values=ISING_TEMPERATURES).crossings,
        crossings,
    )
    with pytest.raises(AnalysisError, match='at least 2 sizes'):
        _collapse('crossings', {16: cumulants[16]}, control_values=ISING_TEMPERATURES)


def test_unknown_kind_ignored_setting_and_missing_settings():
    """Test that an unknown kind, an ignored setting, and missing settings raise errors."""
    with pytest.raises(AnalysisError, match='scaling, aging, distribution'):
        data_collapse({}, kind='unknown')
    with pytest.raises(AnalysisError, match="does not read 'bins'"):
        data_collapse({}, kind='aging', kind_params={'waiting': [1], 'lags': [1], 'bins': [0.1, 1.0]})
    with pytest.raises(AnalysisError, match='needs control_values, critical, and nu'):
        data_collapse({}, kind='scaling')
    with pytest.raises(AnalysisError, match='crossings needs the control values'):
        data_collapse({}, kind='crossings')
    with pytest.raises(AnalysisError, match="fit='gamma'"):
        data_collapse({}, kind_params={'control_values': [0.0], 'critical': 0.0, 'nu': 1.0, 'fit': ('gamma',)})
