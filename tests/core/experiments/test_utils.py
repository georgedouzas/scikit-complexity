"""Test the `_utils` module of `skcomplex.core.experiments`: the executor, the seeds, and the settings of methods."""

import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments._utils import _get_method_params, _get_seeds, _map_calls, build_system
from skcomplex.systems.biology.ecology import LogisticGrowthSystem
from skcomplex.systems.biology.epidemiology import SIRSystem


@pytest.mark.parametrize('executor', ['serial', 'thread'])
def test_map_calls_keeps_the_order_of_the_arguments(executor):
    """Test that the values of a function come back in the order of its arguments on every executor."""
    assert _map_calls(abs, [-3, 1, -2], executor) == [3, 1, 2]


def test_map_calls_rejects_an_unknown_executor():
    """Test that an unknown executor raises an error naming the executors."""
    with pytest.raises(ValidationError, match="'serial', 'thread', 'process'"):
        _map_calls(abs, [1], 'cluster')


def test_seeds_repeat_for_a_seed_and_differ_between_runs():
    """Test that a seed gives the same seeds every time, and every run a seed of its own."""
    seeds = _get_seeds(0, 3)
    assert seeds == _get_seeds(0, 3)
    assert len(set(seeds)) == 3


def test_a_seed_becomes_the_seed_of_a_system_that_takes_one():
    """Test that a seed sets `random_state` on a system that takes it, and leaves another system as it is."""
    assert build_system(SIRSystem(), {}, 5).random_state == 5
    assert 'random_state' not in build_system(LogisticGrowthSystem(), {}, 5).get_params(deep=False)


def test_settings_of_a_method_update_its_defaults():
    """Test that the given settings update the defaults, and an unknown method or setting raises an error."""
    defaults = {'morris': {'n_trajectories': 10}, 'oat': {}}
    assert _get_method_params('sensitivity', 'morris', None, defaults) == {'n_trajectories': 10}
    with pytest.raises(ValidationError, match="sensitivity has method='sobol'"):
        _get_method_params('sensitivity', 'sobol', None, defaults)
    with pytest.raises(ValidationError, match=r"n_samples in `method_params`, which the method 'oat' does not take"):
        _get_method_params('sensitivity', 'oat', {'n_samples': 3}, defaults)
