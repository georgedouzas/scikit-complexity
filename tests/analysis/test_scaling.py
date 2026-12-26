"""Test the scaling analysis of series, cells, points, fluctuations at growing scales, and power laws."""

import math
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import optimize
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

from skcomplex.analysis import ScalingResult, coarse_grain, scaling
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.errors import AnalysisError
from skcomplex.systems import System


def _ott_antonsen_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Stuart-Landau flow of the order parameter `z = x + i y` of non-rotating frequencies."""
    x, y, t = s.target.x, s.target.y, s.t
    saturation = s.kappa * (x**2 + y**2)
    return [
        DynamicLaw(target=x.diff(t), rate=s.mu * x - saturation * x),
        DynamicLaw(target=y.diff(t), rate=s.mu * y - saturation * y),
    ]


def _ott_antonsen(r: float, K: float, Delta: float) -> System:
    """Return the Ott-Antonsen order parameter `field` of Kuramoto oscillators with Lorentzian frequencies."""
    flow = Interaction(
        'flow',
        roles={'target': 'field'},
        constants={'mu': K / 2 - Delta, 'kappa': K / 2},
        laws=_ott_antonsen_laws,
    )
    return System(elements=[Element('field', values={'x': r, 'y': 0.0})], interactions=[flow])


def _scaling(
    kind: str,
    source: object,
    variables: list[str] | None = None,
    random_state: int | None = 0,
    **settings: object,
) -> ScalingResult:
    """Return the scaling analysis of a source for one kind."""
    return scaling(source, kind=kind, kind_params=settings, variables=variables, random_state=random_state)


def _fractional_gaussian_noise(size: int, hurst: float, rng: np.random.Generator) -> np.ndarray:
    """Return fractional Gaussian noise by the circulant embedding of Davies and Harte."""
    lags = np.arange(size + 1, dtype=float)
    covariance = 0.5 * (np.abs(lags + 1) ** (2 * hurst) - 2 * lags ** (2 * hurst) + np.abs(lags - 1) ** (2 * hurst))
    circulant = np.concatenate([covariance, covariance[-2:0:-1]])
    eigenvalues = np.clip(np.fft.fft(circulant).real, 0, None)
    weights = np.sqrt(eigenvalues / circulant.size) * (
        rng.standard_normal(circulant.size) + 1j * rng.standard_normal(circulant.size)
    )
    return np.fft.fft(weights).real[:size]


def _sierpinski(size: int) -> np.ndarray:
    """Return a Sierpinski triangle as Pascal's triangle modulo 2."""
    rows, columns = np.indices((size, size))
    return (rows & columns) == columns


def _sierpinski_chaos_game(size: int, rng: np.random.Generator) -> np.ndarray:
    """Return points of the chaos game of a Sierpinski triangle, each halfway to a random corner."""
    corners = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    points = np.zeros((size, 2))
    point = np.asarray([0.1, 0.1])
    for index, corner in enumerate(rng.integers(3, size=size)):
        point = (point + corners[corner]) / 2
        points[index] = point
    return points


def _lorenz_states(rho: float, step: float, duration: float) -> np.ndarray:
    """Return states of the Lorenz-63 flow every `step` after a transient of 100, one row per sample."""

    def drift(_, state):
        x, y, z = state
        return [10 * (y - x), x * (rho - z) - y, x * y - 8 / 3 * z]

    times = np.arange(100, 100 + duration, step)
    solution = solve_ivp(drift, (0, times[-1]), [1, 1, 1], t_eval=times, rtol=1e-9, atol=1e-9)
    return solution.y.T


def _henon(size: int) -> np.ndarray:
    """Return iterates of the Hénon map after a transient of 100, one row per iterate."""
    points = np.empty((size + 100, 2))
    x, y = 0.1, 0.0
    for index in range(points.shape[0]):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        points[index] = x, y
    return points[100:]


@pytest.mark.extra('analysis')
def test_hurst_exponent_white_noise_memory():
    """Test that white noise has a Hurst exponent within 0.05 of 0.5 by both estimators."""
    noise = np.random.default_rng(4).standard_normal(20_000)
    assert _scaling('detrended-fluctuation', noise).exponent[0] == pytest.approx(0.5, abs=0.05)
    assert _scaling('rescaled-range', noise).exponent[0] == pytest.approx(0.5, abs=0.05)


@pytest.mark.slow
@pytest.mark.extra('analysis')
def test_white_noise_has_no_memory():
    """Test that white noise has a Hurst exponent within 0.05 of 0.5 and integrated noise near 1.5."""
    noise = np.random.default_rng(6).standard_normal(50_000)
    assert _scaling('detrended-fluctuation', noise).exponent[0] == pytest.approx(0.5, abs=0.05)
    assert _scaling('detrended-fluctuation', np.cumsum(noise)).exponent[0] == pytest.approx(1.5, abs=0.1)


@pytest.mark.extra('analysis')
def test_detrended_fluctuation_persistent_and_integrated_noise():
    """Test that fractional Gaussian noise with H = 0.7 gives 0.7 and a random walk 1.5, within 0.05."""
    persistent = _fractional_gaussian_noise(20_000, 0.7, np.random.default_rng(11))
    walk = np.cumsum(np.random.default_rng(5).standard_normal(20_000))
    exponents = _scaling('detrended-fluctuation', np.column_stack([persistent, walk])).exponent
    assert exponents == pytest.approx([0.7, 1.5], abs=0.05)


def test_detrended_fluctuation_rejects_short_series():
    """Test that short series raise an error."""
    with pytest.raises(AnalysisError, match='at least 100'):
        _scaling('detrended-fluctuation', np.zeros(10))


def test_sierpinski_dimension():
    """Test that the box-counting dimension of a Sierpinski triangle is within 0.05 of log 3 / log 2."""
    assert _scaling('box-counting', _sierpinski(1024)).exponent == pytest.approx(np.log(3) / np.log(2), abs=0.05)


@pytest.mark.slow
def test_box_counting_of_chaos_game_points():
    """Test that 50000 chaos game points of a Sierpinski triangle have a dimension near log 3 / log 2."""
    points = _sierpinski_chaos_game(50_000, np.random.default_rng(0))
    expected = np.log(3) / np.log(2)
    assert _scaling('box-counting', points).exponent == pytest.approx(expected, abs=0.05)
    assert _scaling('box-counting', points, as_points=True).exponent == pytest.approx(expected, abs=0.05)


def test_box_counting_rejects_thin_grids():
    """Test that a grid thinner than its largest box raises an error naming the short side."""
    grid = np.zeros((1, 512))
    grid[0, ::3] = 1
    with pytest.raises(AnalysisError, match='side 1 along axis 0'):
        _scaling('box-counting', grid)
    with pytest.raises(AnalysisError, match='side 1 along axis 0'):
        _scaling('box-counting', grid, scales=[2, 4, 8])


@pytest.mark.slow
def test_correlation_dimension_of_attractors_and_agents():
    """Test the correlation dimensions of the Lorenz and Hénon attractors and of uniform agents in a square."""
    lorenz = _lorenz_states(28.0, 0.05, 1000.0)[:20_000]
    assert _scaling('correlation-dimension', lorenz).exponent == pytest.approx(2.05, abs=0.1)
    assert _scaling('correlation-dimension', _henon(20_000)).exponent == pytest.approx(1.21, abs=0.05)
    agents = np.random.default_rng(1).random((5000, 2))
    assert _scaling('correlation-dimension', agents).exponent == pytest.approx(2, abs=0.05)
    with pytest.raises(AnalysisError, match='Fewer than 2 radii'):
        _scaling('correlation-dimension', agents, scales=[10.0, 20.0])


def _density(positions: np.ndarray, side: float) -> np.ndarray:
    """Return the agents of a square of a side coarse-grained on a 64 by 64 grid."""
    return coarse_grain(positions, shape=[64, 64], box=[side, side]).field


def _vicsek_densities(rng: np.random.Generator, agents: int, side: float, noise: float, steps: int) -> np.ndarray:
    """Return coarse-grained densities of Vicsek agents of speed 0.5 aligning within distance 1 in a periodic box."""
    positions = rng.random((agents, 2)) * side
    headings = rng.uniform(-np.pi, np.pi, agents)
    densities = []
    for step in range(steps):
        pairs = cKDTree(positions, boxsize=side).query_pairs(1.0, output_type='ndarray')
        sines, cosines = np.sin(headings), np.cos(headings)
        total_sines, total_cosines = sines.copy(), cosines.copy()
        for first, second in ((0, 1), (1, 0)):
            np.add.at(total_sines, pairs[:, first], sines[pairs[:, second]])
            np.add.at(total_cosines, pairs[:, first], cosines[pairs[:, second]])
        headings = np.arctan2(total_sines, total_cosines) + noise * rng.uniform(-np.pi, np.pi, agents)
        positions = np.mod(positions + 0.5 * np.column_stack([np.cos(headings), np.sin(headings)]), side)
        if step >= steps // 3 and step % 50 == 0:
            densities.append(_density(positions, side))
    return np.asarray(densities)


@pytest.mark.slow
def test_variance_mean_of_box_counts_giant_in_ordered_flocks():
    """Test that an ideal gas has normal number fluctuations and ordered Vicsek agents giant ones."""
    rng = np.random.default_rng(2)
    gas = np.asarray([_density(rng.random((4000, 2)) * 32, 32) for _ in range(40)])
    assert _scaling('variance-mean', gas).exponent == pytest.approx(0.5, abs=0.05)
    assert _scaling('variance-mean', _vicsek_densities(rng, 2000, 22.6, 0.3, 2000)).exponent > 0.6


def test_variance_mean_against_size_of_an_ideal_lattice_gas():
    """Test that the particle number in subvolumes of a lattice gas fluctuates as the inverse root of the volume."""
    occupied = np.random.default_rng(3).random((200, 256, 256)) < 0.3
    samples = {side**2: occupied[:, :side, :side].sum(axis=(1, 2)) for side in (4, 8, 16, 32, 64)}
    relative = _scaling('variance-mean', samples, against='size')
    assert relative.exponent == pytest.approx(-0.5, abs=0.05)
    assert relative.scales.tolist() == [16.0, 64.0, 256.0, 1024.0, 4096.0]
    assert _scaling('variance-mean', samples).exponent == pytest.approx(0.5, abs=0.05)


@pytest.mark.slow
def test_power_exponent_of_two_mean_field_transitions():
    """Test that the mean-field Ising system and the Ott-Antonsen Kuramoto system give the exponent 1/2."""
    temperatures = np.linspace(0.95, 0.995, 10)
    magnetizations = [optimize.brentq(lambda m, t=t: m - math.tanh(m / t), 1e-6, 1.0) for t in temperatures]
    power = _scaling('power', magnetizations, control_values=temperatures, critical=1.0)
    assert power.exponent[0] == pytest.approx(0.5, abs=0.05)
    couplings = np.linspace(1.02, 1.2, 10)
    orders = [
        _ott_antonsen(r=0.5, K=coupling, Delta=0.5).prepare().simulate(horizon=np.arange(401.0))
        for coupling in couplings
    ]
    names = orders[0].problem.states.names
    final = [float(np.abs(trajectory.get_values(names[0])[-1])) for trajectory in orders]
    power = _scaling('power', final, control_values=couplings, critical=1.0, above=True)
    assert power.exponent[0] == pytest.approx(0.5, abs=0.05)
    with pytest.raises(AnalysisError, match='chosen side'):
        _scaling('power', [0.1, 0.2], control_values=[1.5, 2.0], critical=1.0)


def test_unknown_kind_and_ignored_setting():
    """Test that an unknown kind and a setting the kind ignores raise errors."""
    with pytest.raises(AnalysisError, match='detrended-fluctuation, rescaled-range'):
        scaling(np.zeros(10), kind='wavelet')
    with pytest.raises(AnalysisError, match="does not read 'order'"):
        scaling(np.zeros(10), kind='box-counting', kind_params={'order': 2})
    with pytest.raises(AnalysisError, match="against='variance'"):
        scaling(np.zeros(10), kind='variance-mean', kind_params={'against': 'variance'})
    with pytest.raises(AnalysisError, match='critical value'):
        scaling(np.zeros(10), kind='power', kind_params={'control_values': [1.0, 2.0]})


def _allometric_samples(seed: int, sigma: float = 0.3) -> dict[float, np.ndarray]:
    """Return a quantity generated as `N^1.15` times lognormal noise across 50 sizes."""
    rng = np.random.default_rng(seed)
    return {float(size): size**1.15 * rng.lognormal(0.0, sigma, 4) for size in np.geomspace(100, 1e5, 50)}


def test_run_allometric_interval_contains_a_known_exponent():
    """Test that the 95% confidence interval of a quantity generated as `N^1.15` contains 1.15."""
    analysis = _scaling('allometric', _allometric_samples(0))
    assert analysis.exponent == pytest.approx(1.15, abs=0.05)
    assert analysis.interval[0] < 1.15 < analysis.interval[1]
    assert analysis.scales.size == 50


@pytest.mark.slow
def test_run_allometric_interval_covers_the_exponent_at_about_its_level():
    """Test that the 95% interval contains the exponent in about 95 of 100 data sets, and a 50% one in about half."""
    wide = [_scaling('allometric', _allometric_samples(seed), n_resamples=300).interval for seed in range(100)]
    narrow = [
        _scaling('allometric', _allometric_samples(seed), n_resamples=300, confidence_level=0.5).interval
        for seed in range(100)
    ]
    assert sum(low < 1.15 < high for low, high in wide) >= 88
    assert 30 <= sum(low < 1.15 < high for low, high in narrow) <= 70


def test_run_allometric_reads_two_columns():
    """Test that two columns of sizes and samples give the exponent of the mapping."""
    pairs = np.array([(size, sample) for size, samples in _allometric_samples(1).items() for sample in samples])
    from_columns = _scaling('allometric', pairs)
    assert from_columns.exponent == pytest.approx(_scaling('allometric', _allometric_samples(1)).exponent)


def test_run_allometric_is_reproducible_with_its_seed():
    """Test that one seed gives one interval."""
    samples = _allometric_samples(2)
    first, second = (_scaling('allometric', samples, n_resamples=100, random_state=3).interval for _ in range(2))
    assert first == second


@pytest.mark.parametrize(
    ('source', 'message'),
    [
        ({1.0: [1.0], 2.0: [0.0]}, 'must be positive'),
        ({1.0: [1.0, 2.0]}, 'at least 2 sizes'),
        (np.ones(3), 'two columns'),
    ],
)
def test_prepare_allometric_rejects_bad_samples(source: object, message: str):
    """Test that samples that are not positive, a single size, and other shapes raise an error."""
    with pytest.raises(AnalysisError, match=message):
        scaling(source, kind='allometric')


@pytest.mark.parametrize('settings', [{'confidence_level': 1.5}, {'n_resamples': 0}])
def test_check_allometric_rejects_bad_settings(settings: dict[str, float]):
    """Test that a confidence level outside the unit interval and no resamples raise an error."""
    with pytest.raises(AnalysisError, match=next(iter(settings))):
        scaling(np.zeros(10), kind='allometric', kind_params=settings)


def test_check_other_kinds_reject_the_allometric_settings():
    """Test that a kind other than allometric does not read a confidence level."""
    with pytest.raises(AnalysisError, match="does not read 'confidence_level'"):
        scaling(np.zeros(10), kind='rescaled-range', kind_params={'confidence_level': 0.9})


def _ageing_walk_decisions(beta: float, last: float) -> np.ndarray:
    """Return the decision times of the ageing walk, which after `t` steps keeps a direction `ceil(t^beta)` steps."""
    times = [1]
    while times[-1] + math.ceil(times[-1] ** beta) <= last:
        times.append(times[-1] + math.ceil(times[-1] ** beta))
    return np.asarray(times, dtype=float)


@pytest.mark.parametrize(
    ('sizes', 'log_volume', 'expected', 'tolerance'),
    [
        (np.arange(10, 1001), lambda sizes: sizes * math.log(2), (1, 1), 0.01),
        (np.geomspace(10, 1e6, 200), lambda sizes: 3 * np.log(sizes), (2 / 3, 0), 1e-3),
        (np.geomspace(100, 1e6, 200), np.sqrt, (1, 2), 0.01),
    ],
    ids=['exponential', 'algebraic', 'stretched-exponential'],
)
def test_scaling_entropy_class_of_growth_laws(
    sizes: np.ndarray,
    log_volume: Callable[[np.ndarray], np.ndarray],
    expected: tuple[float, float],
    tolerance: float,
):
    """Test the exponents (c, d) of exponential, algebraic, and stretched exponential growth of the phase space."""
    result = _scaling('entropy-class', log_volume(sizes), sizes=sizes)
    assert result.exponent.shape == (1, 2)
    assert result.exponent[0].tolist() == pytest.approx(expected, abs=tolerance)
    assert result.scales.tolist() == pytest.approx(sizes.tolist())
    assert result.ratios.shape == (1, sizes.size)


def test_scaling_entropy_class_of_the_ageing_walk():
    """Test that the ageing walk with beta 0.5 is of the class (1, 2) of Thurner."""
    times = _ageing_walk_decisions(0.5, 1e7)
    log_volume = np.arange(1, times.size + 1) * math.log(2)
    result = _scaling('entropy-class', log_volume, sizes=times, fit_sizes=(1e5, None))
    assert result.exponent[0, 0] == pytest.approx(1, abs=0.01)
    assert result.exponent[0, 1] == pytest.approx(2, abs=0.05)


@pytest.mark.parametrize(
    ('log_volume', 'settings', 'message'),
    [
        ([1.0, 2.0], {'sizes': [1, 2]}, 'three sizes'),
        ([1.0, 2.0, 3.0], {'sizes': [1, 3, 2]}, 'grow'),
        ([1.0, 2.0, 3.0], {}, 'sizes'),
    ],
    ids=['too-few-sizes', 'sizes-not-growing', 'missing-sizes'],
)
def test_scaling_entropy_class_rejects_bad_sizes(log_volume: list[float], settings: dict[str, object], message: str):
    """Test that fewer than three sizes, sizes that do not grow, and missing sizes raise an error."""
    with pytest.raises(AnalysisError, match=message):
        scaling(log_volume, kind='entropy-class', kind_params=settings)
