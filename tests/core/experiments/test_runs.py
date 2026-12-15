"""Test the `_runs` module of `skcomplex.core.experiments`: the runs shared by the experiments, and the surface."""

import inspect

import numpy as np
import pandas as pd
import pytest

from skcomplex.core import experiments
from skcomplex.core.base import BaseConfig
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.errors import ExperimentError, ValidationError
from skcomplex.core.experiments import calibrate, ensemble, orbit_diagram, sweep
from skcomplex.core.experiments._runs import _parse_index
from skcomplex.core.systems import System
from skcomplex.systems.biology.ecology import LogisticGrowthSystem
from skcomplex.systems.biology.epidemiology import SIRSystem
from skcomplex.systems.mathematics.dynamical_systems import LogisticMapSystem


def _logistic(s):
    """Return the logistic map `x -> r x (1 - x)`."""
    x = s.target.x
    return [UpdateLaw(x, s.target.r * x * (1 - x))]


def logistic_map():
    """Return the logistic map of the element `map`, with `x = 0.2` and `r = 3`."""
    logistic = Interaction('logistic', roles={'target': 'map'}, laws=_logistic)
    return System(elements=[Element('map', values={'x': 0.2, 'r': 3.0})], interactions=[logistic])


def peak(trajectory):
    """Return the height of the peak of the infected."""
    return float(np.max(trajectory.get_values('I.x')))


def infected(trajectory):
    """Return the series of the infected."""
    return np.asarray(trajectory.get_values('I.x'), dtype=float)


def population(trajectory):
    """Return the series of the population."""
    return np.asarray(trajectory.get_values('population.x'), dtype=float)


def test_surface_holds_functions_and_results():
    """Test that the public names are experiment functions and frozen results, and none is an estimator."""
    for name in experiments.__all__:
        item = getattr(experiments, name)
        if inspect.isclass(item):
            assert item.__dataclass_params__.frozen, name
        else:
            assert inspect.isfunction(item), name
        assert not (inspect.isclass(item) and issubclass(item, BaseConfig)), name


def test_system_and_factory_give_the_same_run():
    """Test that a model parameter set on a copy of a system, passed to a factory, or set by path gives one run."""
    scoring = {'population': population}
    results = [
        sweep(LogisticGrowthSystem(), {'r': [0.7]}, scoring=scoring, horizon=np.arange(101) * 0.1),
        sweep(LogisticGrowthSystem, {'r': [0.7]}, scoring=scoring, horizon=np.arange(101) * 0.1),
        sweep(
            LogisticGrowthSystem().prepare().system_,
            {'growth.r': [0.7]},
            scoring=scoring,
            horizon=np.arange(101) * 0.1,
        ),
    ]
    for result in results[1:]:
        np.testing.assert_array_equal(results[0]['score_population'], result['score_population'])


def test_a_sweep_leaves_the_system_unchanged():
    """Test that a sweep sets model parameters on copies, never on the system it is given."""
    system = LogisticGrowthSystem(r=0.3)
    sweep(system, {'r': [0.7, 0.9]}, horizon=1)
    assert system.r == 0.3


def test_paths_of_states_and_parameters_change_one_run():
    """Test that a dotted state path changes the initial value and a parameter path the value for the whole run."""
    system = logistic_map()
    result = sweep(
        system,
        [{'map.x': 0.5, 'map.r': 2.0}],
        scoring={'x': lambda run: run.get_values('map.x')},
        horizon=3,
    )
    assert result['score_x'][0].tolist() == [0.5, 0.5, 0.5, 0.5]


@pytest.mark.slow
def test_result_is_a_dict_of_one_entry_per_run():
    """Test that the result holds the rows, one array per name and per scorer, and reads as a data frame."""
    result = sweep(SIRSystem(), {'gamma': [0.1, 0.2]}, replicates=2, scoring={'peak': peak, 'last': 'I.x'}, horizon=10)
    assert result['params'] == [{'gamma': 0.1}] * 2 + [{'gamma': 0.2}] * 2
    assert result['param_gamma'].tolist() == [0.1, 0.1, 0.2, 0.2]
    assert result['replicate'].tolist() == [0, 1, 0, 1]
    assert result['score_peak'].shape == result['score_last'].shape == (4,)
    assert result['score_peak'][0] > result['score_peak'][2]
    frame = pd.DataFrame({name: value for name, value in result.items() if name != 'params'})
    assert frame.groupby('param_gamma')['score_peak'].mean().size == 2


def test_default_scoring_reads_the_last_value_of_every_state():
    """Test that no scoring gives the last value of every state of a system without observables, by its path."""
    result = sweep(SIRSystem(), [{}], horizon=10)
    assert {'score_S.x', 'score_I.x', 'score_R.x'} <= set(result)


def test_series_of_one_length_are_stacked():
    """Test that a scorer that returns a series gives one row per run."""
    result = ensemble(SIRSystem(mode='jump'), replicates=3, scoring={'I': infected}, horizon=np.arange(11.0))
    assert result['score_I'].shape == (3, 11)


def test_invalid_scoring_is_rejected():
    """Test that a scoring that is no dict, or a scorer that is no path or function, raises an error naming it."""
    with pytest.raises(ValidationError, match='It takes a dict of scorers by name'):
        sweep(SIRSystem(), [{}], scoring=['I.x'], horizon=1)
    with pytest.raises(ValidationError, match="The scorer 'peak' of `scoring` is 3"):
        sweep(SIRSystem(), [{}], scoring={'peak': 3}, horizon=1)


def test_replicates_share_their_seed_across_rows():
    """Test that every row of a replicate runs with its seed, and the replicates with seeds of their own."""
    result = sweep(SIRSystem(mode='jump'), {'gamma': [0.1, 0.2]}, replicates=2, random_state=0, horizon=5)
    assert result['random_state'].tolist()[:2] == result['random_state'].tolist()[2:]
    assert result['random_state'][0] != result['random_state'][1]


@pytest.mark.slow
def test_serial_and_process_runs_are_identical():
    """Test that 20 stochastic runs with seed 7 give identical scores serially and on processes."""
    results = [
        ensemble(
            SIRSystem(mode='jump'),
            replicates=20,
            scoring={'peak': peak, 'I': infected},
            random_state=7,
            executor=executor,
            horizon=50,
        )
        for executor in ('serial', 'process')
    ]
    np.testing.assert_array_equal(results[0]['score_I'], results[1]['score_I'])
    np.testing.assert_array_equal(results[0]['score_peak'], results[1]['score_peak'])


@pytest.mark.slow
def test_thread_runs_equal_serial_runs():
    """Test that runs on threads give the same results as serial runs."""
    scoring = {'I': infected}
    results = [
        ensemble(SIRSystem(mode='jump'), replicates=4, scoring=scoring, random_state=7, executor=item, horizon=20)
        for item in ('serial', 'thread')
    ]
    np.testing.assert_array_equal(results[0]['score_I'], results[1]['score_I'])


@pytest.mark.parametrize(
    'experiment',
    [
        lambda: sweep('sir', {'gamma': [0.1]}, horizon=1),
        lambda: calibrate('logistic_growth', {'population.x': ([0.0], [1.0])}, {}),
        lambda: orbit_diagram('logistic_map', 'r', [3.0], 'map.x', transient=1, keep=1),
    ],
)
def test_system_name_raises_a_named_error(experiment):
    """Test that an experiment of a system name raises an error that says to pass a system or a factory."""
    with pytest.raises(ExperimentError, match=r"not the system name '\w+'\. Pass an instance of the system class"):
        experiment()


def test_unknown_names_are_rejected():
    """Test that unknown parameter names and paths name what is available.

    A name that is no model parameter, and a path that is no state or parameter, are rejected.
    """
    with pytest.raises(ValidationError, match=r'rate is not a parameter of LogisticGrowthSystem\. Its parameters'):
        sweep(LogisticGrowthSystem(), {'rate': [1.0]}, horizon=1)
    with pytest.raises(ValidationError, match=r'growth\.rate is neither a state nor a parameter'):
        sweep(LogisticGrowthSystem(), {'growth.rate': [1.0]}, horizon=1)


def test_invalid_settings_are_rejected():
    """Test that zero replicates and an unknown executor raise errors naming them."""
    with pytest.raises(ValidationError, match='replicates = 0'):
        ensemble(SIRSystem(mode='jump'), replicates=0)
    with pytest.raises(ValidationError, match="executor = 'gpu'"):
        ensemble(SIRSystem(mode='jump'), replicates=1, executor='gpu')


def test_a_system_of_the_library_runs_as_an_instance_or_its_class():
    """Test that a catalog system runs as an instance or as its class, the factory of its instances."""
    for source in (LogisticMapSystem(), LogisticMapSystem):
        diagram = orbit_diagram(source, 'r', [2.9], 'map.x', transient=1000, keep=4)
        assert diagram.periods.tolist() == [1]


@pytest.mark.slow
def test_runs_of_one_structure_compile_once_per_call(monkeypatch):
    """Test that runs differing by dotted paths share one preparation per seed, and model parameters prepare each."""
    calls = []
    prepare = SIRSystem.prepare

    def counted(system, data=None):
        calls.append(system.get_params(deep=False))
        return prepare(system, data)

    monkeypatch.setattr(SIRSystem, 'prepare', counted)
    rows = [{'I.x': value} for value in (1.0, 5.0, 10.0)]
    start = {'start': lambda run: run.get_values('I.x')[0]}
    result = sweep(SIRSystem(), rows, replicates=2, scoring=start, random_state=0, horizon=5)
    assert len(calls) == 2
    np.testing.assert_allclose(result['score_start'][::2], [1.0, 5.0, 10.0])
    sweep(SIRSystem(), rows, horizon=5)
    assert len(calls) == 3
    sweep(SIRSystem(), [{'beta': 0.2}, {'beta': 0.4}, {'beta': 0.2}], horizon=5)
    assert len(calls) == 5


@pytest.mark.parametrize(
    ('path', 'parsed'),
    [('bob.x[1]', ('bob.x', (1,))), ('grid.u[2, 3]', ('grid.u', (2, 3))), ('bob.x', ('bob.x', None))],
)
def test_indexed_paths_split_into_base_path_and_index(path, parsed):
    """Test that an indexed path splits into its base path and the tuple of its indices."""
    assert _parse_index(path) == parsed


def test_an_index_that_is_not_an_integer_is_rejected():
    """Test that an index that is not an integer raises an error naming the path."""
    with pytest.raises(ValidationError, match=r'bob\.x\[a\]'):
        _parse_index('bob.x[a]')
