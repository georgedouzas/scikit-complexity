"""Test the event analysis of avalanches, event counts in windows, laminar phases, excursions, and branching."""

from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.analysis import EventsResult, FitLawResult, distribution, events, fit_law, spectrum
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import relax, where
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.errors import AnalysisError
from skcomplex.systems import System
from skcomplex.types import Array, check_random_state

from ..conftest import DrawingInteraction, _horizon, _poisson_process

MAX_GENERATIONS = 5000
TOPPLING_THRESHOLD = 4
NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


def _drop_grain(heights: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
    """Return the heights after one grain falls on a site drawn at random."""
    following = heights.copy()
    following[tuple(random.integers(size) for size in heights.shape)] += 1
    return following


def _topple(value: Array, *around: Array, **kwargs: object) -> Array:
    """Return the height of a site after every site at the threshold sends one grain to each of its neighbours."""
    gains = sum((np.where(item >= TOPPLING_THRESHOLD, 1.0, 0.0) for item in around), 0.0)
    return np.asarray(value - TOPPLING_THRESHOLD * (value >= TOPPLING_THRESHOLD) + gains, dtype=float)


def _avalanche_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the drop of a grain followed by the topplings of the pile until every site is below the threshold."""
    height = s.target.height
    relaxation = relax(
        height,
        [DynamicLaw(target=height, update=_topple, update_params={'neighborhood': NEAREST})],
        lambda values: bool((values < TOPPLING_THRESHOLD).all()),
        drive=[DynamicLaw(target=height, update=_drop_grain, update_params={'arrays': True, 'stochastic': True})],
        activity=lambda values: values >= TOPPLING_THRESHOLD,
    )
    return [DynamicLaw(target=height, update=relaxation, label='avalanche')]


def _sandpile(shape: tuple[int, int], random_state: int) -> System:
    """Return the Bak-Tang-Wiesenfeld sandpile `pile` on a lattice with open edges, from random stable heights."""
    heights = check_random_state(random_state).integers(0, TOPPLING_THRESHOLD, size=shape).astype(float)
    pile = Element('pile', values={'height': heights.ravel()}, space=LatticeSpace(shape, boundary='fixed'))
    avalanche = DrawingInteraction('avalanche', roles={'target': 'pile'}, laws=_avalanche_laws)
    return System(elements=[pile], interactions=[avalanche], random_state=random_state)


def _events(kind: str, source: object, variables: list[str] | None = None, **settings: object) -> EventsResult:
    """Return the event analysis of a source for one kind."""
    return events(source, kind=kind, kind_params=settings, variables=variables)


def _exponent(values: np.ndarray, minimum: float) -> FitLawResult:
    """Return the discrete power law fitted above a fixed lower cutoff."""
    return fit_law(values, kind='power', kind_params={'minimum': minimum, 'discrete': True, 'n_resamples': 0})


def _galton_watson(rng: np.random.Generator, trees: int) -> np.ndarray:
    """Return the activity of critical Galton-Watson trees with Poisson offspring of mean 1, one generation a step.

    The trees follow one another, each followed by a silent step, so that every tree is one avalanche.
    """
    alive, active = np.arange(trees), np.ones(trees, dtype=np.int64)
    durations = np.zeros(trees, dtype=np.int64)
    history: list[tuple[np.ndarray, np.ndarray]] = []
    while alive.size and len(history) < MAX_GENERATIONS:
        history.append((alive, active))
        durations[alive] += 1
        active = rng.poisson(active)
        alive, active = alive[active > 0], active[active > 0]
    starts = np.concatenate([[0], np.cumsum(durations + 1)[:-1]])
    activity = np.zeros(int(np.sum(durations + 1)))
    for generation, (ids, members) in enumerate(history):
        activity[starts[ids] + generation] = members
    return activity


def _branching_activity(rng: np.random.Generator, ratio: float, drive: float, steps: int) -> np.ndarray:
    """Return the activity of a driven branching process, each active unit triggering Poisson descendants."""
    activity = np.zeros(steps)
    activity[0] = drive / (1 - ratio)
    for t in range(1, steps):
        activity[t] = rng.poisson(ratio * activity[t - 1] + drive)
    return activity


def test_avalanche_sizes():
    """Test that an avalanche's size is the sum of topplings over its consecutive nonzero steps."""
    events = _events('detect', [0, 0, 3, 5, 1, 0, 2, 0, 0, 0, 7, 7])
    assert events.sizes.tolist() == [9.0, 2.0, 14.0]
    assert events.durations.tolist() == [3.0, 1.0, 2.0]
    assert events.waiting_times.tolist() == [1.0, 3.0]
    assert events.starts.tolist() == [2.0, 6.0, 10.0]
    assert events.peaks.tolist() == [5.0, 2.0, 7.0]


def test_events_of_a_trajectory_use_its_times():
    """Test that the events of a trajectory start at its times."""
    trajectory = _poisson_process(n_processes=1, random_state=0).prepare().simulate(50.0)
    events = _events('detect', trajectory, variables=['counters.count'])
    assert set(events.starts) <= set(trajectory.times)


def test_event_counts_and_dispersion_of_event_times():
    """Test that the event times of a Poisson process give counts per window with a dispersion index near 1."""
    times = np.cumsum(np.random.default_rng(1).exponential(1.0, 100_000))
    counts = _events('counts', times, window=10.0).counts
    assert counts.sum() <= times.size
    assert distribution(counts, kind='dispersion-index').index[0] == pytest.approx(1, abs=0.1)


@pytest.mark.extra('analysis')
def test_laminar_durations_of_on_off_intermittency():
    """Test that the laminar phases of on-off intermittency have a tail of exponent 3/2."""
    rng = np.random.default_rng(1)
    rng.choice([-1, 1], 2_000_000)
    size = 2_000_000
    values = np.empty(size)
    values[0] = 0.5
    factors = np.e * rng.random(size)
    for t in range(1, size):
        values[t] = max(factors[t] * values[t - 1] * (1 - values[t - 1]), 1e-12)
    durations = _events('laminar-durations', values, threshold=1e-3).durations
    fit = fit_law(durations, kind_params={'minimum': 10, 'discrete': True, 'n_resamples': 0})
    assert fit.exponent == pytest.approx(1.5, abs=0.1)
    assert _events('laminar-durations', [1, 0, 0, 1, 0, 1], threshold=0.5).durations.tolist() == [2.0, 1.0]


def test_unknown_kind_ignored_setting_and_missing_window():
    """Test that an unknown kind, an ignored setting, a missing window, and several series raise errors."""
    with pytest.raises(AnalysisError, match='detect, counts, laminar-durations'):
        events([0, 1, 0, 1], kind='unknown')
    with pytest.raises(AnalysisError, match="does not read 'window'"):
        events([0, 1, 0, 1], kind='detect', kind_params={'window': 1.0})
    with pytest.raises(AnalysisError, match='positive window'):
        events([0, 1, 0, 1], kind='counts')
    with pytest.raises(AnalysisError, match='Pick one'):
        _events('detect', np.zeros((5, 2)))


@pytest.mark.slow
@pytest.mark.extra('analysis')
def test_excursions_of_critical_branching():
    """Test that critical Galton-Watson excursions have size exponent 3/2 and duration exponent 2."""
    found = _events('excursions', _galton_watson(np.random.default_rng(0), 100_000))
    assert _exponent(found.sizes, 10).exponent == pytest.approx(1.5, abs=0.05)
    assert _exponent(found.durations, 10).exponent == pytest.approx(2, abs=0.1)


def test_excursions_of_an_activity_series():
    """Test that runs of activity above a threshold are excursions with their profiles."""
    found = _events('excursions', np.asarray([0, 2, 3, 0, 1, 0]), threshold=0.5)
    assert found.sizes.tolist() == [4.0, 0.5]
    assert [shape.size for shape in found.shapes] == [2, 1]


@pytest.mark.extra('analysis')
def test_branching_ratio_prints_nothing_and_warns(capsys: pytest.CaptureFixture[str]):
    """Test that a branching ratio prints nothing and raises the messages of its estimator as warnings."""
    activity = _branching_activity(np.random.default_rng(0), 0.98, 5.0, 300)
    with pytest.warns(RuntimeWarning, match='autocorrelationtime'):
        _events('branching', activity, max_step=40)
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == ''


@pytest.mark.extra('analysis')
def test_branching_ratio_subsampled_network():
    """Test that a branching network with ratio 0.98 gives 0.98 from all units and from 5 percent of them."""
    rng = np.random.default_rng(2)
    activity = _branching_activity(rng, 0.98, 20.0, 100_000)
    assert _events('branching', activity).branching_ratio == pytest.approx(0.98, abs=0.01)
    subsampled = rng.binomial(activity.astype(int), 0.05)
    assert _events('branching', subsampled).branching_ratio == pytest.approx(0.98, abs=0.01)


@pytest.mark.extra('analysis')
def test_branching_ratio_neuronal_and_epidemic_activity():
    """Test a critical stochastic neural network and a subcritical epidemic with reproduction number 0.9."""
    rng = np.random.default_rng(3)
    neurons, targets = 10_000, 10
    active = 100
    spikes = []
    for _ in range(20_000):
        hits = rng.binomial(active * targets, 1 / targets)
        active = np.unique(rng.integers(0, neurons, hits)).size + rng.binomial(neurons, 1e-4)
        spikes.append(active)
    assert _events('branching', np.asarray(spikes, dtype=float)).branching_ratio == pytest.approx(1, abs=0.02)
    cases = _branching_activity(rng, 0.9, 5.0, 50_000)
    assert _events('branching', cases).branching_ratio == pytest.approx(0.9, abs=0.03)


def test_excursions_and_branching_reject_sources():
    """Test that the branching ratio takes no records, excursions take one series, and branching reads its steps."""
    with pytest.raises(AnalysisError, match="does not read 'max_step'"):
        events([0, 1, 0, 1], kind='excursions', kind_params={'max_step': 10})
    with pytest.raises(AnalysisError, match='reads one series'):
        _events('excursions', np.ones((5, 2)))
    with pytest.raises(AnalysisError, match='Use positive values'):
        events([0, 1, 0, 1], kind='branching', kind_params={'max_step': 0})


def test_counts_laminar_durations_and_excursions_of_short_series():
    """Test the counts in windows, the laminar phases, and the excursions of short series."""
    assert _events('counts', [0.1, 0.2, 1.5, 2.2], window=1.0, end=3.0).counts.tolist() == [2.0, 1.0, 1.0]
    assert _events('laminar-durations', [1, 0, 0, 1, 0, 1], threshold=0.5).durations.tolist() == [2.0, 1.0]
    excursions = _events('excursions', [0, 1, 2, 1, 0, 3, 0])
    assert excursions.sizes.tolist() == [4.0, 3.0]
    assert excursions.durations.tolist() == [3.0, 1.0]


@pytest.mark.extra('analysis')
def test_branching_ratio_of_a_driven_poisson_series():
    """Test that a Poisson series driven by 0.9 of its last value has the branching ratio 0.9."""
    rng = np.random.default_rng(0)
    activity = np.zeros(20_000)
    activity[0] = 100
    for t in range(1, activity.size):
        activity[t] = rng.poisson(0.9 * activity[t - 1] + 10)
    assert round(_events('branching', activity).branching_ratio, 1) == 0.9


def _two_avalanches() -> list[object]:
    """Return the records of a counter whose activity `0, 1, 2, 0, 3, 0` gives the profiles `(1, 2)` and `(3,)`."""

    def laws(s):
        """Return the count of steps, active by the series at every count."""
        n = s.target.n
        level = sum(where(n == step, value, 0) for step, value in enumerate([0, 1, 2, 0, 3, 0]))
        return [DynamicLaw(target=n, update=n + 1, update_params={'activity': level}, label='avalanche')]

    rule = Interaction('count', roles={'target': 'counter'}, laws=laws)
    system = System(elements=[Element('counter', values={'n': 0.0})], interactions=[rule])
    return system.prepare().simulate(horizon=np.arange(6.0)).events


@pytest.mark.slow
def test_activity_and_shapes_of_two_avalanches():
    """Test that the records of two avalanches give the series `0, 1, 2, 0, 3` and their profiles as shapes."""
    records = _two_avalanches()
    activity = _events('activity', records)
    assert activity.activity.tolist() == [0.0, 1.0, 2.0, 0.0, 3.0]
    assert [shape.tolist() for shape in _events('excursions', records).shapes] == [[1.0, 2.0], [3.0]]
    with pytest.raises(AnalysisError, match='records of cascades'):
        events([0, 1, 0], kind='activity')
    with pytest.raises(AnalysisError, match='excursions and activity'):
        events(records, kind='detect')


@pytest.mark.slow
def test_activity_spectrum_of_a_sandpile():
    """Test that the fast-time activity of a sandpile has a round per round and per avalanche, and red power."""
    records = _sandpile((50, 50), 0).prepare().simulate(horizon=_horizon(100000, 100000)).events
    activity = _events('activity', records)
    assert activity.activity.size == sum(record.duration for record in records) + len(records)
    power = spectrum(activity.activity, kind_params={'segment_length': 8192})
    low = power.power[0][(power.frequencies > 1e-3) & (power.frequencies < 2e-3)].mean()
    high = power.power[0][(power.frequencies > 1e-1) & (power.frequencies < 2e-1)].mean()
    assert low > 10 * high
