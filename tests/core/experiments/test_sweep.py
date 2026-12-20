"""Test the `_sweep` module of `skcomplex.core.experiments`."""

import multiprocessing

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw, UpdateLaw
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import System

from ...conftest import _logistic_growth
from .conftest import HenonParamsSystem, _henon

HIDE_EXTRAS = """
import sys
INFERENCE = {'SALib', 'optuna', 'pyabc', 'numpyro', 'pypesto', 'jax', 'jaxlib', 'optax', 'diffrax'}
HIDDEN = INFERENCE | {'pysindy', 'pydmd', 'reservoirpy', 'pysd'}
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in HIDDEN:
            raise ImportError(f'{name} is hidden')
        return None
sys.meta_path.insert(0, Blocker())
"""


def _logistic(s):
    """Return the logistic map `x -> r x (1 - x)`."""
    x = s.target.x
    return [UpdateLaw(x, s.target.r * x * (1 - x))]


def logistic_map():
    """Return the logistic map of the element `map`, with `x = 0.2` and `r = 3`."""
    logistic = Interaction('logistic', roles={'target': 'map'}, laws=_logistic)
    return System(elements=[Element('map', values={'x': 0.2, 'r': 3.0})], interactions=[logistic])


def _decay(s):
    """Return the decay `x' = -x`."""
    x = s.target.x
    return [RateLaw(x.diff(s.t), -x)]


def decaying_vector():
    """Return the decay of the element `bob`, whose state `x` of shape `(2,)` starts at `[1.0, 1.5]`."""
    decay = Interaction('decay', roles={'target': 'bob'}, laws=_decay)
    return System(elements=[Element('bob', values={'x': np.array([1.0, 1.5])})], interactions=[decay])


def start(trajectory):
    """Return the state `bob.x` a run starts from."""
    return np.asarray(trajectory.get_values('bob.x')[0], dtype=float)


def count_prepares(monkeypatch):
    """Return the list that records the label of every system `System._prepare` compiles."""
    calls = []
    prepare = System._prepare

    def counted(self, context=None):
        calls.append(self.label)
        prepare(self, context)

    monkeypatch.setattr(System, '_prepare', counted)
    return calls


def last_hundred(trajectory):
    """Return the last 100 values of the logistic map."""
    return np.asarray(trajectory.get_values('map.x'), dtype=float)[-100:]


def map_series(trajectory):
    """Return the series of the logistic map."""
    return np.asarray(trajectory.get_values('map.x'), dtype=float)


def test_sweep_of_one_parameter_gives_one_entry_per_value():
    """Test that a sweep over one model parameter gives one entry per value with its score."""
    result = sweep(_logistic_growth(), {'growth__K': [50.0, 100.0]}, scoring={'size': 'population.x'}, horizon=40)
    assert result['param_growth__K'].tolist() == [50.0, 100.0]
    np.testing.assert_allclose(result['score_size'], [50.0, 100.0], rtol=1e-3)


@pytest.mark.slow
def test_orbit_diagram_sweep():
    """Test that a sweep of 200 growth rates of the logistic map keeps the last 100 values of each run."""
    system = logistic_map()
    rates = np.linspace(2.8, 4.0, 200)
    result = sweep(system, {'map.r': rates}, scoring={'orbit': last_hundred}, horizon=400)
    assert len(result['params']) == 200
    assert result['param_map.r'].tolist() == rates.tolist()
    assert result['score_orbit'].shape == (200, 100)


def test_sampled_sweep_stays_within_bounds():
    """Test that a sampled sweep runs `n` rows within the bounds."""
    result = sweep(_logistic_growth(), {'growth__r': (0.5, 1.0)}, design='sobol', n=4, random_state=0, horizon=1)
    assert len(result['params']) == 4
    assert all(0.5 <= value <= 1.0 for value in result['param_growth__r'])


def test_sweep_leaves_the_system_of_the_user_unchanged():
    """Test that a sweep of a nested parameter runs clones, so the system keeps its parameters and is not prepared."""
    system = _henon()
    before = system.get_params()
    result = sweep(system, {'henon__a': [1.2, 1.4]}, horizon=20)
    assert system.get_params() == before
    assert not hasattr(system, 'system_')
    assert result['param_henon__a'].tolist() == [1.2, 1.4]


def test_sweep_of_one_value_of_an_element():
    """Test that a sweep over the nested name of one value of an element runs each value."""
    system = logistic_map()
    result = sweep(system, {'map__r': [2.5, 3.2]}, scoring={'x': 'map.x'}, horizon=1)
    assert result['param_map__r'].tolist() == [2.5, 3.2]
    np.testing.assert_allclose(result['score_x'], [2.5 * 0.2 * 0.8, 3.2 * 0.2 * 0.8])
    assert system.elements[0].values == {'x': 0.2, 'r': 3.0}


def test_sweep_of_nested_parameters_matches_the_ready_made_system():
    """Test that the nested parameter `henon__a` of a `System` gives the runs of `HenonParamsSystem(a=...)`."""
    result = sweep(_henon(), {'henon__a': [1.2, 1.4]}, scoring={'x': map_series}, horizon=20)
    for a, series in zip([1.2, 1.4], result['score_x'], strict=True):
        expected = HenonParamsSystem(a=a).prepare().simulate(20).get_values('map.x')
        np.testing.assert_array_equal(series, expected)


def test_sweep_prepares_per_parameter_and_once_for_initial_states(monkeypatch):
    """Test that a sweep prepares once per value of a nested parameter and once for many initial states."""
    calls = count_prepares(monkeypatch)
    sweep(_henon(), {'henon__a': [1.1, 1.2, 1.3]}, horizon=5)
    assert len(calls) == 3
    calls.clear()
    sweep(_henon(), {'map.x': [0.0, 0.1, 0.2], 'henon.b': [0.2, 0.3]}, horizon=5)
    assert len(calls) == 1


def test_sweep_of_start_values_compiles_once(monkeypatch):
    """Test that a sweep of a dotted state over 10 values starts every run from its value and compiles once."""
    calls = count_prepares(monkeypatch)
    starts = np.linspace(-0.5, 0.5, 10)
    result = sweep(HenonParamsSystem(), {'map.x': starts.tolist()}, scoring={'x': map_series}, horizon=3)
    assert len(calls) == 1
    np.testing.assert_allclose([series[0] for series in result['score_x']], starts)
    expected = HenonParamsSystem().prepare({'map.x': float(starts[3])}).simulate(3).get_values('map.x')
    np.testing.assert_array_equal(result['score_x'][3], expected)


def test_sweep_of_a_ready_made_system_by_model_parameter_and_path():
    """Test that a model parameter and the dotted path of the same parameter give the same runs."""
    by_parameter = sweep(HenonParamsSystem(), {'a': [1.2, 1.4]}, scoring={'x': map_series}, horizon=20)
    by_path = sweep(HenonParamsSystem(), {'henon.a': [1.2, 1.4]}, scoring={'x': map_series}, horizon=20)
    np.testing.assert_allclose(by_parameter['score_x'], by_path['score_x'], atol=1e-12)


def test_verbose_sweep_logs_its_runs_and_a_quiet_one_logs_nothing(caplog):
    """Test that `verbose=1` logs every run done out of the total and the default logs nothing."""
    with caplog.at_level('INFO', logger='skcomplex'):
        sweep(_logistic_growth(), {'growth__r': [0.5, 1.0]}, horizon=1)
    assert not caplog.records
    sweep(_logistic_growth(), {'growth__r': [0.5, 1.0]}, verbose=1, horizon=1)
    assert [record.getMessage() for record in caplog.records] == ['1 of 2 calls done.', '2 of 2 calls done.']


def test_an_indexed_path_sets_one_component_of_a_vector_state():
    """Test that a sweep over the second component of a vector state keeps the first at its initial value."""
    result = sweep(decaying_vector(), {'bob.x[1]': [0.0, 1.0]}, horizon=1, scoring={'start': start})
    np.testing.assert_allclose(result['score_start'], [[1.0, 0.0], [1.0, 1.0]])


@pytest.mark.slow
def test_grid_sweep_runs_without_the_extras():
    """Test that a grid sweep runs with every library of the extras inference, learning, and exchange hidden."""
    code = HIDE_EXTRAS + (
        'import skcomplex.core.engine.translators\n'
        'from skcomplex.core.experiments import sweep\n'
        'from skcomplex.core.components.elements import Element\n'
        'from skcomplex.core.components.interactions import Interaction\n'
        'from skcomplex.core.components.laws import RateLaw\n'
        'from skcomplex.core.systems import System\n'
        "growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},\n"
        "    laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])\n"
        "system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])\n"
        "result = sweep(system, {'growth__r': [0.5, 1.0]}, horizon=5)\n"
        'assert len(result["params"]) == 2\n'
        'assert not HIDDEN & {name.partition(".")[0] for name in sys.modules}\n'
    )
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code, {}))
    process.start()
    process.join()
    assert process.exitcode == 0
