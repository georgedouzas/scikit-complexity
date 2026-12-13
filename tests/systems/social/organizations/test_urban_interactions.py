"""Test the `_urban_interactions` module of `skcomplex.systems.social.organizations`."""

import numpy as np
import pytest

from skcomplex.core.analysis import ScalingResult, scaling
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.systems.social.organizations import UrbanScalingInteractionsSystem

SIZES = [100, 200, 400, 800]
SEEDS = [0, 1, 2]


def _fit(internal: float) -> ScalingResult:
    """Return the allometric fit of the meetings of cities over a sweep of their size."""
    result = sweep(
        UrbanScalingInteractionsSystem,
        {'population': SIZES, 'internal': [internal], 'random_state': SEEDS},
        scoring={'meetings': 'total_meetings'},
        random_state=0,
        horizon=float(max(SIZES)),
    )
    meetings = result['score_meetings']
    samples = dict(zip(SIZES, meetings.reshape(len(SIZES), len(SEEDS)), strict=True))
    return scaling(samples, kind='allometric', kind_params={'n_resamples': 300}, random_state=0)


@pytest.mark.slow
def test_urban_scaling_interactions_meetings_are_superlinear_with_internal_links():
    """Test that the exponent of the meetings is above 1 at the rate of internal links that this system assumes."""
    fit = _fit(0.002)
    assert fit.interval[0] > 1.0
    assert fit.exponent == pytest.approx(1.14, abs=0.05)


@pytest.mark.slow
def test_urban_scaling_interactions_meetings_are_linear_without_internal_links():
    """Test that the exponent of the meetings is near 1 without internal links, whose rate makes it superlinear."""
    assert _fit(0.0).exponent == pytest.approx(1.0, abs=0.05)


def test_urban_scaling_interactions_city_stops_growing_at_its_population():
    """Test that a run past the size of the city leaves its residents and links unchanged."""
    system = UrbanScalingInteractionsSystem(population=30, internal=0.01, random_state=0).prepare().system_
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=40)
    grown, later = trajectory.get_network(27), trajectory.get_network(-1)
    assert grown.nodes.size == later.nodes.size == 30
    assert grown.sources.size == later.sources.size


def test_urban_scaling_interactions_growth_holds_the_population():
    """Test that the growth holds the population, so a smaller one set on it stops the city earlier."""
    system = UrbanScalingInteractionsSystem(population=30, random_state=0).prepare().system_
    assert system.get_params()['growth__population'] == 30
    trajectory = system.set_params(growth__population=20, random_state=0).prepare().simulate(horizon=30)
    assert trajectory.get_network(-1).nodes.size == 20


def test_urban_scaling_interactions_meetings_stay_within_the_neighbours():
    """Test that no resident meets more residents than it had neighbours."""
    system = UrbanScalingInteractionsSystem(population=30, random_state=0).prepare().system_
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=30)
    meetings = np.asarray(trajectory.get_values('residents.meetings')[-1])
    degree = np.asarray(trajectory.get_values('residents.degree')[-2])
    present = ~np.isnan(meetings) & ~np.isnan(degree)
    assert present.sum() == 30
    assert (meetings[present] <= degree[present]).all()
    assert meetings[present].sum() > 0


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'exponent': 2.0}, 'exponent of UrbanScalingInteractionsSystem'),
        ({'temperature': 0.0}, 'temperature'),
        ({'temperature': 1.0}, 'temperature'),
    ],
)
def test_urban_scaling_interactions_rejects_invalid_settings(settings: dict[str, float], message: str):
    """Test that an exponent not above 2 and a temperature outside the unit interval raise an error."""
    with pytest.raises(ValidationError, match=message):
        UrbanScalingInteractionsSystem(population=20, **settings).prepare()


def test_urban_scaling_interactions_hold_their_rates_on_the_interactions():
    """Test that the bridging and the meeting probabilities are parameters of their interactions."""
    params = UrbanScalingInteractionsSystem(population=20, random_state=0).prepare().system_.get_params()
    assert {'bridging__internal', 'meetings__meeting'} <= set(params)
