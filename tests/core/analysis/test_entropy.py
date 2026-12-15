"""Test the entropy analysis of distributions, blocks, ordinal patterns, and regularity."""

import math
import time
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from skcomplex.core.analysis import entropy, markov
from skcomplex.core.errors import AnalysisError
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.chemistry.pattern_formation import GrayScottSystem
from skcomplex.systems.physics.nonlinear_oscillators import VanDerPolSystem
from skcomplex.systems.physics.statistical_mechanics import IsingSystem

from ...conftest import _horizon

RUNS = 20_000


def _entropy(kind: str, source: object, random_state: int | None = None, **settings: object) -> np.ndarray:
    """Return the entropies of a source for one kind."""
    return entropy(source, kind=kind, kind_params=settings, random_state=random_state).entropy


def _logistic(r: float, size: int, start: float = 0.3) -> np.ndarray:
    """Return iterates of the logistic map after a transient of 500."""
    values = np.empty(size + 500)
    values[0] = start
    for t in range(1, values.size):
        values[t] = r * values[t - 1] * (1 - values[t - 1])
    return values[500:]


def _pink_noise(rng: np.random.Generator, size: int) -> np.ndarray:
    """Return 1/f noise shaped in Fourier space."""
    frequencies = np.fft.rfftfreq(size)
    amplitudes = np.zeros_like(frequencies)
    amplitudes[1:] = 1 / np.sqrt(frequencies[1:])
    return np.fft.irfft(amplitudes * np.exp(2j * np.pi * rng.random(frequencies.size)), n=size)


def _previous_draws() -> tuple[list[np.ndarray], np.ndarray]:
    """Return the fixed sequences and the noise the previous in-house estimators were evaluated on."""
    rng = np.random.default_rng(7)
    sequences = [rng.integers(0, 2, 500), rng.integers(0, 4, 300), rng.integers(0, 3, 1000)]
    return sequences, rng.standard_normal(3000)


def test_shannon_entropy_of_probabilities():
    """Test the Shannon entropy of a probability vector and of symbols."""
    assert _entropy('shannon', [0.5, 0.25, 0.25], probabilities=True)[0] == pytest.approx(1.5)
    assert _entropy('shannon', [0, 1, 0, 1])[0] == pytest.approx(1.0)


def test_renyi_entropy_of_a_uniform_distribution():
    """Test that every order of the Rényi entropy of a uniform law on 8 outcomes gives 3 bits."""
    uniform = np.full(8, 1 / 8)
    for order in (0, 0.5, 1, 2, math.inf):
        assert _entropy('renyi', uniform, order=order, probabilities=True)[0] == pytest.approx(3, abs=1e-12)


def test_tsallis_entropy_limit():
    """Test that the Tsallis entropy near index 1 equals the Shannon entropy in nats."""
    _, counts = np.unique(np.random.default_rng(0).poisson(3.0, 10_000), return_counts=True)
    probabilities = counts / counts.sum()
    expected = _entropy('shannon', probabilities, base=math.e, probabilities=True)[0]
    near_one = _entropy('tsallis', probabilities, order=1 + 1e-9, probabilities=True)[0]
    assert near_one == pytest.approx(expected, abs=1e-6)
    assert _entropy('tsallis', [0.5, 0.5], order=1, probabilities=True)[0] == pytest.approx(math.log(2))


def test_periodic_sequence():
    """Test that the repeated sequence 0011 has entropy rate 0 and excess entropy 2 bits."""
    sequence = [0, 0, 1, 1] * 500
    assert _entropy('rate', sequence, dimension=6)[0] == pytest.approx(0.0, abs=1e-6)
    assert _entropy('excess', sequence, dimension=6)[0] == pytest.approx(2.0, abs=1e-6)
    assert _entropy('block', sequence, dimension=2)[0].tolist() == pytest.approx([0.0, 1.0, 2.0])


@pytest.mark.slow
def test_random_sequence_has_full_entropy_rate():
    """Test that fair random bits have an entropy rate near 1 bit and no excess entropy."""
    bits = np.random.default_rng(0).integers(0, 2, 100_000)
    assert _entropy('rate', bits, dimension=6)[0] == pytest.approx(1.0, abs=0.01)
    assert _entropy('excess', bits, dimension=6)[0] == pytest.approx(0.0, abs=0.05)


@pytest.mark.extra('analysis')
def test_permutation_entropy_of_monotone_and_random_series():
    """Test that a ramp has no permutation entropy and white noise has full permutation entropy."""
    assert _entropy('permutation', np.arange(50.0))[0] == 0.0
    noise = np.random.default_rng(4).normal(size=50_000)
    assert _entropy('permutation', noise)[0] == pytest.approx(1.0, abs=0.01)


@pytest.mark.extra('analysis')
def test_permutation_entropy_matches_previous_values():
    """Test that the permutation entropy equals the previous in-house estimate on a fixed seed."""
    _, values = _previous_draws()
    assert _entropy('permutation', values, dimension=4, normalize=False)[0] == pytest.approx(
        4.5814617588460695,
        abs=1e-8,
    )
    assert _entropy('permutation', values, dimension=4, delay=2)[0] == pytest.approx(1, abs=0.01)


@pytest.mark.extra('analysis')
def test_permutation_entropy_of_fields_of_two_domains():
    """Test that a hot Ising lattice gives above 0.98 and a Gray-Scott pattern at least 0.1 less."""
    settings = {'dimension': (2, 2), 'ties': 'random', 'random_state': 0}
    spins = IsingSystem(shape=64, temperature=10.0, random_state=0).prepare().simulate(horizon=20)
    hot = _entropy('permutation', spins, **settings)[-1]
    spots = GrayScottSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 20)
    pattern = _entropy('permutation', spots, **settings)[-1]
    assert hot > 0.98
    assert pattern < hot - 0.1


@pytest.mark.slow
@pytest.mark.extra('analysis')
def test_lempel_ziv_complexity():
    """Test the LZ76 phrase counts of fixed sequences and the normalised complexity of random bits."""
    kaspar = [int(bit) for bit in '0001101001000101']
    assert _entropy('lempel-ziv', kaspar, normalize=False)[0] == 6
    sequences, _ = _previous_draws()
    assert [_entropy('lempel-ziv', item, normalize=False)[0] for item in sequences] == [62.0, 75.0, 165.0]
    flips = np.random.default_rng(10).integers(0, 2, 100_000)
    assert _entropy('lempel-ziv', flips)[0] == pytest.approx(1, abs=0.1)


@pytest.mark.benchmark
def test_lempel_ziv_complexity_of_a_long_sequence_is_fast():
    """Test that the complexity of 10^5 coin flips returns within one second on an idle machine."""
    flips = np.random.default_rng(10).integers(0, 2, 100_000)
    _entropy('lempel-ziv', flips[:100])
    start = time.perf_counter()
    _entropy('lempel-ziv', flips)
    assert time.perf_counter() - start < 1


@pytest.mark.extra('analysis')
def test_sample_entropy_of_white_noise():
    """Test that 10,000 values of white noise give a sample entropy within 0.1 of 2.2 nats."""
    noise = np.random.default_rng(2).standard_normal(10_000)
    assert _entropy('sample', noise, dimension=2)[0] == pytest.approx(2.2, abs=0.1)
    assert _entropy('approximate', noise, dimension=2)[0] > 1.5


@pytest.mark.extra('analysis')
def test_sample_entropy_of_periodic_orbits_on_two_domains():
    """Test that the Van der Pol limit cycle and the logistic map at r = 3.2 give sample entropies below 0.05."""
    trajectory = VanDerPolSystem().prepare().simulate(horizon=_horizon(100, 0.01))
    cycle = trajectory.get_values('oscillator.x')[len(trajectory.times) // 2 :]
    assert _entropy('sample', cycle, dimension=2)[0] < 0.05
    assert _entropy('sample', _logistic(3.2, 3000), dimension=2)[0] < 0.05


@pytest.mark.extra('analysis')
def test_multiscale_entropy_signature():
    """Test that white noise loses entropy with the scale while 1/f noise keeps it within 15 percent."""
    rng = np.random.default_rng(3)
    white = _entropy('multiscale', rng.standard_normal(20_000), dimension=2)[0]
    pink = _entropy('multiscale', _pink_noise(rng, 20_000), dimension=2)[0]
    assert np.all(np.diff(white) < 0)
    assert np.all(np.abs(pink / pink[0] - 1) < 0.15)


@pytest.mark.extra('analysis')
def test_spectral_entropy_of_a_tone_and_of_noise():
    """Test that a pure sine gives below 0.1 and white noise above 0.9."""
    tone = np.sin(2 * np.pi * 64 * np.arange(4096) / 4096)
    assert _entropy('spectral', tone)[0] < 0.1
    assert _entropy('spectral', np.random.default_rng(4).standard_normal(4096))[0] > 0.9


@pytest.mark.extra('analysis')
def test_every_series_of_a_trajectory_gets_an_entropy():
    """Test that the named series of a trajectory each get an entropy, labelled by name."""
    trajectory = LotkaVolterraSystem().prepare().simulate(horizon=5.0)
    analysis = entropy(trajectory, kind='sample', kind_params={'dimension': 2}, variables=['prey.x', 'predators.x'])
    assert analysis.labels == ['prey.x', 'predators.x']
    assert analysis.entropy.shape == (2,)


def test_unknown_kind_lists_the_kinds():
    """Test that an unknown kind raises an error that lists the kinds."""
    with pytest.raises(AnalysisError, match='shannon, renyi'):
        entropy([0, 1, 0, 1], kind='unknown')


def test_setting_the_kind_ignores_is_rejected():
    """Test that a setting the kind does not read raises an error naming it."""
    with pytest.raises(AnalysisError, match="does not read 'tolerance'"):
        entropy([0, 1, 0, 1], kind='shannon', kind_params={'tolerance': 0.5})
    with pytest.raises(AnalysisError, match='kind_params='):
        entropy([0, 1, 0, 1], kind_params=[('base', 2.0)])


def test_invalid_settings_are_rejected():
    """Test that unknown ties, a negative dimension, and a window for another kind raise errors."""
    with pytest.raises(AnalysisError, match='ties'):
        entropy([0, 1, 0, 1], kind='permutation', kind_params={'ties': 'last'})
    with pytest.raises(AnalysisError, match='dimension=-1'):
        entropy([0, 1, 0, 1], kind='sample', kind_params={'dimension': -1})
    with pytest.raises(AnalysisError, match='window'):
        entropy([0, 1, 0, 1], kind='sample', kind_params={'dimension': (2, 2)})


def test_result_is_frozen():
    """Test that the result of an entropy is a frozen value."""
    result = entropy([0, 1, 1], kind='renyi', kind_params={'order': 3.0})
    with pytest.raises(FrozenInstanceError):
        result.entropy = np.zeros(1)


def _ehrenfest(rng: np.random.Generator, balls: int, steps: int) -> np.ndarray:
    """Return an ensemble of lazy Ehrenfest urns of `balls` balls started all in the first urn, runs by steps."""
    states = np.full(RUNS, balls)
    frames = [states.copy()]
    for _ in range(steps):
        active = rng.random(RUNS) < 0.5
        moved = rng.random(RUNS) < states / balls
        states = states + np.where(active, np.where(moved, -1, 1), 0)
        frames.append(states.copy())
    return np.asarray(frames).T


def _birth_death(rng: np.random.Generator, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return an ensemble of a birth-death chain on 0 to 20 started at 20, and its transition matrix."""
    size = 21
    matrix = np.zeros((size, size))
    for state in range(size):
        up, down = (0.3 if state < size - 1 else 0.0), (0.4 if state > 0 else 0.0)
        if state < size - 1:
            matrix[state, state + 1] = up
        if state > 0:
            matrix[state, state - 1] = down
        matrix[state, state] = 1 - up - down
    states = np.full(RUNS, size - 1)
    frames = [states.copy()]
    cumulative = matrix.cumsum(axis=1)
    for _ in range(steps):
        states = (rng.random(RUNS)[:, None] > cumulative[states]).sum(axis=1)
        frames.append(states.copy())
    return np.asarray(frames).T, matrix


@pytest.mark.slow
def test_ensemble_entropy_h_theorem_of_a_relaxing_ensemble():
    """Test that the divergence to the stationary law of two relaxing chains falls and ends below 0.01 bits."""
    rng = np.random.default_rng(1)
    balls = 20
    urn = _ehrenfest(rng, balls, 150)
    binomial = np.asarray([math.comb(balls, count) for count in range(balls + 1)]) / 2**balls
    chain, matrix = _birth_death(rng, 600)
    stationary = markov(matrix, kind='stationary', kind_params={'matrix': 'transition'}).stationary
    for samples, law in ((urn, binomial), (chain, stationary)):
        relaxation = entropy(samples, kind='ensemble', kind_params={'reference': law})
        noise = 5 * relaxation.error
        assert relaxation.entropy.shape == relaxation.divergence.shape == (samples.shape[1],)
        assert np.all(np.diff(relaxation.divergence) <= noise)
        assert relaxation.divergence[-1] < 0.01


def test_ensemble_entropy_checks_the_reference_law():
    """Test that the ensemble kind needs a reference law and rejects outcomes outside it."""
    with pytest.raises(AnalysisError, match='needs the reference law'):
        entropy([0, 1, 0, 1], kind='ensemble')
    with pytest.raises(AnalysisError, match='Outcomes must lie'):
        entropy([[0, 3]], kind='ensemble', kind_params={'reference': [0.5, 0.5]})


def test_entropy_cd_of_the_shannon_class():
    """Test that the (1, 1)-entropy of a dyadic law is its Shannon entropy in nats plus 1."""
    probabilities = [0.5, 0.25, 0.125, 0.125]
    value = _entropy('cd', probabilities, c=1, d=1, probabilities=True)[0]
    assert value == pytest.approx(1 + 7 / 4 * math.log(2), abs=1e-9)


def test_entropy_cd_of_the_tsallis_class():
    """Test that the (q, 0)-entropy equals (S_q + 1) / q for the Tsallis entropy S_q."""
    probabilities = [0.5, 0.25, 0.125, 0.125]
    tsallis = _entropy('tsallis', probabilities, order=0.5, probabilities=True)[0]
    value = _entropy('cd', probabilities, c=0.5, d=0, probabilities=True)[0]
    assert value == pytest.approx((tsallis + 1) / 0.5, abs=1e-9)


@pytest.mark.parametrize('settings', [{'c': 1.5}, {'c': 0}, {'d': -2}])
def test_entropy_cd_rejects_exponents_out_of_range(settings: dict[str, float]):
    """Test that exponents outside the range of the (c, d) classes raise an error stating the range."""
    with pytest.raises(AnalysisError, match='0 < c <= 1'):
        entropy([0.5, 0.5], kind='cd', kind_params={'probabilities': True, **settings})


def test_entropy_cd_of_samples_equals_that_of_their_probabilities():
    """Test that the (c, d)-entropy of samples equals that of their empirical probabilities."""
    samples = np.random.default_rng(0).integers(0, 5, 2000)
    probabilities = np.bincount(samples) / samples.size
    from_samples = _entropy('cd', samples, c=0.7, d=0.5)[0]
    assert from_samples == pytest.approx(_entropy('cd', probabilities, c=0.7, d=0.5, probabilities=True)[0], abs=1e-12)


def _markov_chain(transition: np.ndarray, steps: int, seed: int) -> np.ndarray:
    """Return the states of a Markov chain on the rows of a transition matrix, started in state 1."""
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(transition, axis=1)
    states = np.ones(steps, dtype=np.int64)
    draws = rng.random(steps)
    for t in range(1, steps):
        states[t] = int(np.searchsorted(cumulative[states[t - 1]], draws[t], side='right'))
    return states


def test_entropy_block_rejects_a_measure_or_an_order_out_of_range():
    """Test that the Tsallis measure and a negative order of the block kinds raise an error."""
    with pytest.raises(AnalysisError, match='shannon, renyi'):
        entropy([0, 1, 0, 1], kind='block', kind_params={'measure': 'tsallis'})
    with pytest.raises(AnalysisError, match='order=-1'):
        entropy([0, 1, 0, 1], kind='rate', kind_params={'measure': 'renyi', 'order': -1})


def test_entropy_block_reads_a_renyi_measure():
    """Test that the block and rate kinds read the Rényi measure and order of issue 133."""
    x = np.random.default_rng(0).integers(0, 2, 1000)
    settings = {'dimension': 10, 'measure': 'renyi', 'order': 2}
    assert entropy(x, kind='block', kind_params=settings).entropy.shape == (1, 11)
    assert entropy(x, kind='rate', kind_params=settings).entropy.shape == (1,)


def test_entropy_block_of_order_one_equals_shannon():
    """Test that the Rényi block entropies of order 1 equal the Shannon ones of a sequence and of a lattice."""
    rng = np.random.default_rng(3)
    sequence = rng.integers(0, 3, 5000)
    lattice = rng.integers(0, 2, (40, 40))
    renyi = {'measure': 'renyi', 'order': 1}
    for kind in ('block', 'rate', 'excess'):
        expected = _entropy(kind, sequence, dimension=4)
        assert _entropy(kind, sequence, dimension=4, **renyi) == pytest.approx(expected, abs=1e-12)
    assert _entropy('block', lattice, dimension=3, **renyi) == pytest.approx(
        _entropy('block', lattice, dimension=3),
        abs=1e-12,
    )


@pytest.mark.slow
@pytest.mark.parametrize(('order', 'tolerance'), [(0, 0.005), (0.5, 0.005), (2, 0.005), (math.inf, 0.05)])
def test_entropy_rate_renyi_of_a_fair_coin(order: float, tolerance: float):
    """Test that every Rényi rate of fair independent bits is 1 bit."""
    bits = np.random.default_rng(0).integers(0, 2, 200_000)
    rate = _entropy('rate', bits, dimension=6, measure='renyi', order=order)[0]
    assert rate == pytest.approx(1, abs=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize('order', [0, 0.5, 1, 2])
def test_entropy_rate_renyi_of_the_golden_mean_shift(order: float):
    """Test that every Rényi rate of the golden mean shift under its Parry measure is the log of the golden ratio."""
    golden = (1 + math.sqrt(5)) / 2
    parry = np.array([[0.0, 1.0], [1 / golden**2, 1 / golden]])
    symbols = _markov_chain(parry, 200_000, 1)
    rate = _entropy('rate', symbols, dimension=6, measure='renyi', order=order)[0]
    assert rate == pytest.approx(math.log2(golden), abs=0.005)


@pytest.mark.slow
def test_entropy_rate_renyi_of_a_biased_markov_chain():
    """Test that the Rényi rates of a biased chain equal the log of the largest eigenvalue of P^alpha over 1 - alpha."""
    transition = np.array([[0.9, 0.1], [0.4, 0.6]])
    symbols = _markov_chain(transition, 200_000, 2)
    rates = []
    for order in (0.5, 2):
        expected = math.log2(max(abs(np.linalg.eigvals(transition**order)))) / (1 - order)
        rate = _entropy('rate', symbols, dimension=6, measure='renyi', order=order)[0]
        assert rate == pytest.approx(expected, abs=0.01)
        rates.append(rate)
    assert rates[0] - rates[1] > 0.4


def test_entropy_block_of_order_zero_counts_distinct_words():
    """Test that the order-0 block entropy of every length is the log of the number of distinct words."""
    sequence = np.random.default_rng(4).integers(0, 3, 300)
    blocks = _entropy('block', sequence, dimension=5, measure='renyi', order=0)[0]
    for length in range(1, 6):
        words = {tuple(window) for window in np.lib.stride_tricks.sliding_window_view(sequence, length)}
        assert blocks[length] == pytest.approx(math.log2(len(words)), abs=1e-12)
    assert blocks[0] == 0
