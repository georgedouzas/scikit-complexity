"""Test the `_calibration` module of `skcomplex.core.experiments`."""

import copy
import multiprocessing
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import r2_score

from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import CalibrationResult, calibrate
from skcomplex.core.experiments._calibration import (
    KEPT_RUNS,
    _CalibrationObjective,
    _check_priors,
    _get_observations,
    _numpyro_prior,
)
from skcomplex.core.experiments._utils import get_seeds
from skcomplex.core.systems import System
from skcomplex.core.types import check_random_state

from ...conftest import DrawingInteraction, _logistic_growth, _logistic_map, _sir

LOGISTIC_BOUNDS = {'growth__r': (0.1, 2.0), 'growth__K': (100.0, 1000.0)}
SIR_BOUNDS = {'infection__beta': (0.0003, 0.005), 'recovery__gamma': (0.02, 0.4)}
HIDE_INFERENCE = """
import sys
HIDDEN = {'SALib', 'optuna', 'pyabc', 'numpyro', 'pypesto', 'jax', 'jaxlib', 'optax', 'diffrax'}
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in HIDDEN:
            raise ImportError(f'{name} is hidden')
        return None
sys.meta_path.insert(0, Blocker())
"""


def _meet(system: SystemViewProtocol) -> None:
    """Pair every agent with another at random, and let each pair compromise with a chance that falls with their gap."""
    agents = system.get_agents('target')
    pairs = [system.random_state.choice(len(agents), size=2, replace=False) for _ in agents]
    for index in system.random_state.permutation(len(pairs)):
        first, second = (agents[int(item)] for item in pairs[int(index)])
        _compromise(first, second, system)


def _compromise(first: AgentViewProtocol, second: AgentViewProtocol, system: SystemViewProtocol) -> None:
    """Move two opinions towards each other with the probability of a logistic function of their gap."""
    difference = second.opinion - first.opinion
    gap = system.get_parameter('confidence') - abs(difference)
    probability = float(1 / (1 + np.exp(-system.get_parameter('steepness') * gap)))
    if system.draw('outcome', 'bernoulli', p=probability):
        first.set_value('opinion', first.opinion + 0.5 * difference)
        second.set_value('opinion', second.opinion - 0.5 * difference)


def _meetings_laws(s: SimpleNamespace) -> list[BaseLaw]:
    """Return the meetings of random pairs of agents."""
    return [UpdateLaw(s, _meet)]


def _deffuant(*, confidence: float = 0.2, random_state: int | None = None) -> System:
    """Return 100 agents of random opinions in Deffuant meetings of random pairs, with a smooth confidence."""
    opinions = check_random_state(random_state).random(100)
    meetings = DrawingInteraction(
        'meetings',
        roles={'target': 'people'},
        params={'confidence': confidence, 'steepness': 50.0},
        laws=_meetings_laws,
    )
    people = Element('people', values={'opinion': opinions}, n_members=100)
    return System(elements=[people], interactions=[meetings], random_state=random_state)


def _logistic_data(noise: float = 0.01, seed: int = 0):
    """Return logistic data at r = 0.8 and K = 500 with relative Gaussian noise."""
    rng = np.random.default_rng(seed)
    times = np.arange(0.0, 21.0)
    truth = 500 / (1 + 49 * np.exp(-0.8 * times))
    return {'population.x': (times, truth * (1 + noise * rng.standard_normal(times.size)))}


@pytest.mark.slow
def test_calibration_recovers_logistic_parameters():
    """Test that calibration recovers r = 0.8 and K = 500 from data with 1% noise and fits with R² above 0.99."""
    rng = np.random.default_rng(0)
    times = np.arange(0.0, 21.0)
    truth = 500 / (1 + 49 * np.exp(-0.8 * times))
    data = {'population.x': (times, truth * (1 + 0.01 * rng.standard_normal(times.size)))}
    system = _logistic_growth(n=10.0)
    result = calibrate(system, data, LOGISTIC_BOUNDS)
    assert isinstance(result, CalibrationResult)
    assert result.estimates['growth__r'] == pytest.approx(0.8, rel=0.05)
    assert result.estimates['growth__K'] == pytest.approx(500, rel=0.05)
    assert isinstance(result.system, System)
    fitted = result.system.get_params()
    kept = {name: value for name, value in system.get_params().items() if '__' in name and name != 'growth__params'}
    assert {name: fitted[name] for name in kept} == {**kept, **result.estimates}
    assert system.get_params()['growth__r'] == 1.0
    assert result.scores['r2'] > 0.99
    assert result.covariance is not None
    assert 0 < result.scores['mape'] < 0.05
    assert result.scores['rmse'] >= result.scores['mae'] > 0


@pytest.mark.slow
def test_calibration_scores_the_fit_with_given_metrics():
    """Test that `scoring` takes metrics of scikit-learn by name, and rejects what is no dict of functions."""
    result = calibrate(_logistic_growth(n=10.0), _logistic_data(), LOGISTIC_BOUNDS, scoring={'r2': r2_score})
    assert list(result.scores) == ['r2']
    assert result.scores['r2'] > 0.99
    with pytest.raises(ValidationError, match='It takes a dict of metrics by name'):
        calibrate(_logistic_growth(n=10.0), _logistic_data(), LOGISTIC_BOUNDS, scoring=['r2'])


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ({'loss': 'absolute'}, 'Unknown loss'),
        ({'method': 'nested'}, 'Use one of local, global, abc_smc, mcmc, variational'),
        ({'method': 'abc_smc', 'loss': 'events'}, "'abc_smc' takes the losses squares"),
        ({'method': 'mcmc', 'loss': 'squares'}, "'mcmc' takes the losses likelihood, events"),
        ({'loss': 'events'}, 'recorded with'),
        ({'bounds': {'growth__r': 'wide'}}, 'a pair'),
        ({'bounds': {'growth__r': (2.0, 0.1)}}, 'low < high'),
        ({'replicates': 0}, 'replicates = 0'),
        ({'method_params': {'n_chains': 2}}, "n_chains in `method_params`, which the method 'local' does not take"),
        ({'method': 'mcmc', 'loss': 'likelihood', 'method_params': {'n_chains': 0}}, 'n_chains = 0'),
        ({'data': {}}, 'observed series'),
        ({'bounds': {'growth.r': (0.1, 2.0)}}, r'not the dotted paths growth\.r'),
    ],
    ids=[
        'loss',
        'method',
        'abc-loss',
        'mcmc-loss',
        'events-data',
        'string',
        'order',
        'replicates',
        'setting',
        'count',
        'data',
        'path',
    ],
)
def test_calibration_rejects_invalid_settings(arguments, message):
    """Test that bad methods, settings, losses, bounds, replicates, data, or dotted paths raise a named error."""
    settings = {'data': {'population.x': ([0.0, 1.0], [1.0, 2.0])}, 'bounds': {'growth__r': (0.1, 2.0)}, **arguments}
    with pytest.raises(ValidationError, match=message):
        calibrate(_logistic_growth(), **settings)


@pytest.mark.slow
def test_default_method_is_the_local_fit():
    """Test that a call without a method gives the estimates of `method='local'`."""
    default = calibrate(_logistic_growth(n=10.0), _logistic_data(), LOGISTIC_BOUNDS)
    local = calibrate(_logistic_growth(n=10.0), _logistic_data(), LOGISTIC_BOUNDS, method='local')
    assert default.estimates == local.estimates


@pytest.mark.slow
def test_point_fit_holds_no_posterior():
    """Test that a local fit holds `None` in the posterior fields and the Jacobian covariance."""
    result = calibrate(_logistic_growth(n=10.0), _logistic_data(), LOGISTIC_BOUNDS)
    assert result.samples is None
    assert result.weights is None
    assert result.predictive is None
    assert result.covariance.shape == (2, 2)
    assert np.all(np.diag(result.covariance) > 0)


@pytest.mark.slow
def test_point_fit_searches_the_central_part_of_a_scipy_prior():
    """Test that a normal prior gives the search box of its central 99.9% and still fits."""
    priors = _check_priors({'growth__r': stats.norm(0.8, 0.1), 'growth__K': (100.0, 1000.0)})
    series, dataset = _get_observations(_logistic_growth(n=10.0), _logistic_data(), 'squares')
    objective = _CalibrationObjective(_logistic_growth(n=10.0), series, priors, data=dataset)
    low, high = objective.box
    np.testing.assert_allclose(low, [stats.norm(0.8, 0.1).ppf(0.0005), 100.0])
    np.testing.assert_allclose(high, [stats.norm(0.8, 0.1).ppf(0.9995), 1000.0])
    bounds = {'growth__r': stats.norm(0.8, 0.1), 'growth__K': (100.0, 1000.0)}
    result = calibrate(_logistic_growth(n=10.0), _logistic_data(), bounds)
    assert result.estimates['growth__r'] == pytest.approx(0.8, rel=0.05)


def test_objective_reuses_a_run_asked_for_again(monkeypatch):
    """Test that a candidate run again at the same parameters and seed is not built again, and a copy keeps no runs."""
    series, dataset = _get_observations(_logistic_growth(n=10.0), _logistic_data(), 'squares')
    objective = _CalibrationObjective(
        _logistic_growth(n=10.0),
        series,
        _check_priors(LOGISTIC_BOUNDS),
        data=dataset,
    )
    expected = objective.get_residuals([0.8, 500.0])
    objective.simulate([0.8, 500.0])['population.x'][:] = 0.0
    monkeypatch.setattr(objective, 'build', lambda *_: pytest.fail('The kept run was built again.'))
    np.testing.assert_array_equal(objective.get_residuals([0.8, 500.0]), expected)
    assert objective in KEPT_RUNS
    assert copy.copy(objective) not in KEPT_RUNS
    monkeypatch.undo()
    other = objective.get_residuals([0.7, 500.0])
    assert not np.array_equal(other, objective.get_residuals([0.8, 500.0]))


def _epidemic_data():
    """Return the infected counts of a small stochastic epidemic."""
    truth = _sir(susceptible=198, infected=2, beta=0.0015, mode='jump', random_state=0).prepare().simulate(horizon=60)
    times = np.arange(0.0, 61.0, 3.0)
    return {'I.x': (times, np.interp(times, truth.times, truth.get_values('I.x')))}


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_global_fit_is_reproducible_and_beats_the_midpoints():
    """Test that two seeded global fits of a stochastic epidemic agree and beat the midpoints of the bounds."""
    data, bounds = _epidemic_data(), SIR_BOUNDS
    settings = {'method': 'global', 'method_params': {'n_trials': 200}, 'random_state': 0}
    first = calibrate(_sir(susceptible=198, infected=2, mode='jump'), data, bounds, **settings)
    second = calibrate(_sir(susceptible=198, infected=2, mode='jump'), data, bounds, **settings)
    assert first.estimates == second.estimates
    series, dataset = _get_observations(_sir(susceptible=198, infected=2, mode='jump'), data, 'squares')
    objective = _CalibrationObjective(
        _sir(susceptible=198, infected=2, mode='jump'),
        series,
        _check_priors(bounds),
        data=dataset,
        seeds=get_seeds(0, 3)[:1],  # The seed of the single replicate of `random_state=0`.
    )
    best = objective.get_loss(list(first.estimates.values()), 'squares')
    assert best < objective.get_loss([0.00265, 0.21], 'squares')


@pytest.mark.slow
def test_event_likelihood_recovers_the_confidence_of_deffuant():
    """Test that the event likelihood of a recorded Deffuant run recovers the confidence within 0.02."""
    recorded = _deffuant(confidence=0.25, random_state=0).prepare().simulate(record_draws=True, horizon=50)
    result = calibrate(
        _deffuant(random_state=0),
        recorded,
        {'meetings__confidence': (0.05, 0.5)},
        loss='events',
        random_state=0,
    )
    assert result.estimates['meetings__confidence'] == pytest.approx(0.25, abs=0.02)
    assert result.covariance is None


@pytest.mark.slow
def test_event_likelihood_recovers_the_rates_of_a_gillespie_run():
    """Test that the event likelihood of one Gillespie run of 1000 people recovers beta and gamma within 10%."""
    recorded = _sir(mode='jump', random_state=0).prepare().simulate(record_draws=True, horizon=100)
    bounds = {'infection__beta': (0.0001, 0.001), 'recovery__gamma': (0.02, 0.5)}
    result = calibrate(_sir(mode='jump'), recorded, bounds, loss='events', random_state=0)
    assert result.estimates['infection__beta'] == pytest.approx(0.0003, rel=0.1)
    assert result.estimates['recovery__gamma'] == pytest.approx(0.1, rel=0.1)
    assert result.scores['r2'] == pytest.approx(1.0)


@pytest.mark.extra('inference')
@pytest.mark.parametrize(
    'prior',
    [
        stats.uniform(0.2, 0.5),
        stats.norm(0.8, 0.1),
        stats.lognorm(0.3, scale=0.8),
        stats.truncnorm(-1.0, 2.0, loc=0.8, scale=0.1),
        stats.beta(2.0, 3.0),
        stats.gamma(2.0, scale=0.4),
        stats.expon(scale=0.5),
    ],
    ids=['uniform', 'norm', 'lognorm', 'truncnorm', 'beta', 'gamma', 'expon'],
)
def test_numpyro_priors_match_their_scipy_densities(prior):
    """Test that every supported SciPy family maps to a numpyro distribution of the same density."""
    points = prior.ppf([0.1, 0.5, 0.9])
    mapped = _numpyro_prior('r', prior)
    np.testing.assert_allclose(np.asarray(mapped.log_prob(points)), prior.logpdf(points), rtol=1e-5)


@pytest.mark.extra('inference')
def test_mcmc_rejects_an_unsupported_prior_family():
    """Test that a Cauchy prior raises a named error for MCMC."""
    bounds = {'growth__r': stats.cauchy(0.8, 0.1), 'growth__K': (100.0, 1000.0)}
    with pytest.raises(ValidationError, match='cauchy distribution, which MCMC and variational calibration'):
        calibrate(_logistic_growth(n=10.0), _logistic_data(), bounds, method='mcmc', loss='likelihood')


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_mcmc_samples_the_logistic_posterior_with_converged_chains():
    """Test that four NUTS chains of 500 samples give a split R-hat below 1.05 and an ESS above 200."""
    result = calibrate(
        _logistic_growth(n=10.0),
        _logistic_data(0.02),
        LOGISTIC_BOUNDS,
        method='mcmc',
        loss='likelihood',
        method_params={'n_samples': 500, 'n_chains': 4},
        random_state=0,
    )
    assert result.diagnostics['sampler'] == 'nuts'
    assert all(value < 1.05 for value in result.diagnostics['rhat'].values())
    assert all(value > 200 for value in result.diagnostics['ess'].values())
    assert result.samples['growth__r'].size == 2000
    assert result.weights.sum() == pytest.approx(1.0)
    assert result.estimates['growth__r'] == pytest.approx(0.8, rel=0.05)
    assert result.success


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_mcmc_with_a_normal_prior_narrows_it():
    """Test that MCMC under the prior norm(0.8, 0.05) on r gives samples narrower than the prior near 0.8."""
    bounds = {'growth__r': stats.norm(0.8, 0.05), 'growth__K': (100.0, 1000.0)}
    result = calibrate(
        _logistic_growth(n=10.0),
        _logistic_data(0.02),
        bounds,
        method='mcmc',
        loss='likelihood',
        method_params={'n_samples': 300},
        random_state=0,
    )
    assert np.std(result.samples['growth__r']) < 0.05
    assert abs(np.mean(result.samples['growth__r']) - 0.8) < 0.1


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_mcmc_of_the_event_likelihood_runs_the_ensemble_sampler():
    """Test that MCMC of a recorded Gillespie run uses the gradient-free ensemble sampler and recovers the rates."""
    system = _sir(susceptible=198, infected=2, beta=0.0015, gamma=0.1, mode='jump', random_state=3)
    recorded = system.prepare().simulate(record_draws=True, horizon=60)
    result = calibrate(
        _sir(susceptible=198, infected=2, mode='jump'),
        recorded,
        SIR_BOUNDS,
        method='mcmc',
        loss='events',
        method_params={'n_samples': 100},
        random_state=0,
    )
    assert result.diagnostics['sampler'] == 'aies'
    assert result.estimates['infection__beta'] == pytest.approx(0.0015, rel=0.25)
    assert result.estimates['recovery__gamma'] == pytest.approx(0.1, rel=0.25)


def _weighted_interval(values, weights, level=0.9):
    """Return the central interval of weighted samples."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    tail = (1 - level) / 2
    return values[order][np.searchsorted(cumulative, tail)], values[order][np.searchsorted(cumulative, 1 - tail)]


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_abc_smc_covers_the_rates_of_a_stochastic_epidemic():
    """Test that the 99% intervals of ABC-SMC of the infected counts of one run hold the true rates.

    The transmission rate 0.3 per day of a well-mixed population of 200 is the mass-action rate 0.3 / 200.
    """
    system = _sir(susceptible=198, infected=2, beta=0.0015, gamma=0.1, mode='jump', random_state=3)
    truth = system.prepare().simulate(horizon=60)
    times = np.arange(0.0, 61.0, 3.0)
    data = {'I.x': (times, np.interp(times, truth.times, truth.get_values('I.x')))}
    result = calibrate(
        _sir(susceptible=198, infected=2, mode='jump'),
        data,
        SIR_BOUNDS,
        method='abc_smc',
        method_params={'n_samples': 150, 'max_simulations': 3000},
        random_state=0,
    )
    for name, value in (('infection__beta', 0.0015), ('recovery__gamma', 0.1)):
        # One run on each platform, so the interval is wide enough that a true rate falls outside it by chance rarely.
        low, high = _weighted_interval(result.samples[name], result.weights, level=0.99)
        assert low <= value <= high
    epsilons, rates = result.diagnostics['epsilons'], result.diagnostics['acceptance_rates']
    assert epsilons.size == rates.size >= 2
    assert np.all((rates > 0) & (rates <= 1))
    assert result.weights.sum() == pytest.approx(1.0)
    assert set(result.predictive) == {'q05', 'q50', 'q95', 'coverage'}


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_abc_smc_compares_summary_statistics():
    """Test that ABC-SMC compares the summaries of the series, here the three final counts."""
    truth = _sir(susceptible=48, infected=2, beta=0.006, mode='jump', random_state=0).prepare().simulate(horizon=30)
    times = np.arange(0.0, 31.0, 5.0)
    data = {path: (times, np.interp(times, truth.times, truth.get_values(path))) for path in ('S.x', 'I.x', 'R.x')}

    def finals(series):
        return [series[path][-1] for path in ('S.x', 'I.x', 'R.x')]

    result = calibrate(
        _sir(susceptible=48, infected=2, mode='jump'),
        data,
        {'infection__beta': (0.001, 0.02)},
        method='abc_smc',
        method_params={'summary': finals, 'n_samples': 50, 'max_simulations': 300},
        random_state=0,
    )
    assert result.diagnostics['summaries'] == 3


@pytest.mark.extra('inference')
def test_abc_smc_runs_its_candidates_on_the_executor():
    """Test that ABC-SMC on a thread pool runs every candidate there and returns normalised weights."""
    data = _logistic_data()
    result = calibrate(
        _logistic_growth(),
        data,
        LOGISTIC_BOUNDS,
        method='abc_smc',
        method_params={'n_samples': 20, 'max_simulations': 60},
        random_state=0,
        executor='thread',
    )
    assert result.weights.sum() == pytest.approx(1.0)
    assert result.diagnostics['simulations'] >= 20


def test_variational_calibration_needs_a_differentiable_system():
    """Test that variational calibration of a stochastic system names the tag and the other methods."""
    data = {'I.x': ([0.0, 1.0], [10.0, 12.0])}
    with pytest.raises(ValidationError, match=r'differentiable\. Use one of the methods local, global, abc_smc, mcmc'):
        calibrate(_sir(mode='jump'), data, {'infection__beta': (0.0001, 0.001)}, method='variational')


@pytest.mark.extra('inference')
@pytest.mark.slow
@pytest.mark.parametrize('loss', ['likelihood', 'squares'])
def test_variational_calibration_recovers_the_logistic_parameters(loss):
    """Test that variational calibration through the JAX run recovers r and K."""
    result = calibrate(
        _logistic_growth(n=10.0),
        _logistic_data(0.02),
        LOGISTIC_BOUNDS,
        method='variational',
        loss=loss,
        method_params={'n_samples': 300},
        random_state=0,
    )
    assert result.estimates['growth__r'] == pytest.approx(0.8, rel=0.05)
    assert result.estimates['growth__K'] == pytest.approx(500, rel=0.05)
    assert result.diagnostics['losses'].size == 2000
    assert result.success


def test_predictive_check_runs_when_first_read():
    """Test that the predictive check of a result runs once, when first read."""
    calls = []

    def compute():
        calls.append(1)
        return {'coverage': 0.9}

    fields = {'estimates': {}, 'scores': {}, 'covariance': None, 'simulated': {}, 'success': True}
    result = CalibrationResult(_logistic_growth(), **fields, predictive_check=compute)
    assert not calls
    assert result.predictive == {'coverage': 0.9}
    assert result.predictive['coverage'] == 0.9
    assert len(calls) == 1
    assert CalibrationResult(_logistic_growth(), **fields).predictive is None


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_predictive_band_covers_a_well_specified_model():
    """Test that the 90% predictive band of MCMC on logistic data with 5% noise holds 75% to 100% of the data."""
    result = calibrate(
        _logistic_growth(n=10.0),
        _logistic_data(0.05, seed=1),
        LOGISTIC_BOUNDS,
        method='mcmc',
        loss='likelihood',
        method_params={'n_samples': 300},
        random_state=0,
    )
    predictive = result.predictive
    assert 0.75 <= predictive['coverage'] <= 1
    assert np.all(predictive['q05']['population.x'] <= predictive['q95']['population.x'])
    assert predictive['q50']['population.x'].shape == (21,)


@pytest.mark.slow
def test_calibration_of_a_prepared_system_recovers_its_rate():
    """Test that calibration fits the growth rate of the logistic map from its own run and keeps the user's system."""
    times = np.arange(0.0, 9.0)
    data = {'map.x': (times, _logistic_map(r=2.6).prepare().simulate(8).get_values('map.x'))}
    system = _logistic_map(r=2.2)
    result = calibrate(system, data, {'logistic__r': (2.0, 3.0)})
    assert result.estimates['logistic__r'] == pytest.approx(2.6, abs=1e-4)
    assert system.get_params()['logistic__r'] == 2.2


@pytest.mark.slow
def test_calibration_without_inference_names_the_extra():
    """Test that MCMC without the extra `inference` raises an error naming the calibration and the extra."""
    code = HIDE_INFERENCE + (
        'from skcomplex.core.errors import MissingExtraError\n'
        'from skcomplex.core.experiments import calibrate\n'
        'from skcomplex.core.components.elements import Element\n'
        'from skcomplex.core.components.interactions import Interaction\n'
        'from skcomplex.core.components.laws import RateLaw\n'
        'from skcomplex.core.systems import System\n'
        'def laws(s):\n'
        '    return [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))]\n'
        "growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0}, laws=laws)\n"
        "system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])\n"
        "data = {'population.x': ([0.0, 1.0, 2.0], [10.0, 15.0, 22.0])}\n"
        "local = calibrate(system, data, {'growth__r': (0.1, 2.0)})\n"
        "assert 0.1 <= local.estimates['growth__r'] <= 2.0\n"
        'try:\n'
        "    calibrate(system, data, {'growth__r': (0.1, 2.0)}, method='mcmc', loss='likelihood')\n"
        'except MissingExtraError as error:\n'
        "    assert 'calibrate' in str(error) and \"'inference'\" in str(error)\n"
        'else:\n'
        '    raise AssertionError\n'
        'assert not HIDDEN & {name.partition(".")[0] for name in sys.modules}\n'
    )
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code, {}))
    process.start()
    process.join()
    assert process.exitcode == 0
