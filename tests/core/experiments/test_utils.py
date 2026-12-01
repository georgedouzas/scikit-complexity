"""Test the `_utils` module of `skcomplex.core.experiments`: the executor, the seeds, the settings, and the logger."""

import logging

import numpy as np
import pytest
from sklearn.metrics import r2_score

from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments._utils import (
    build_system,
    get_method_params,
    get_metrics,
    get_seeds,
    map_calls,
    set_verbosity,
)
from skcomplex.systems.biology.ecology import LogisticGrowthSystem
from skcomplex.systems.biology.epidemiology import SIRSystem


@pytest.mark.parametrize('executor', ['serial', 'thread'])
def test_map_calls_keeps_the_order_of_the_arguments(executor):
    """Test that the values of a function come back in the order of its arguments on every executor."""
    assert map_calls(abs, [-3, 1, -2], executor) == [3, 1, 2]


def test_map_calls_rejects_an_unknown_executor():
    """Test that an unknown executor raises an error naming the executors."""
    with pytest.raises(ValidationError, match="'serial', 'thread', 'process'"):
        map_calls(abs, [1], 'cluster')


def test_seeds_repeat_for_a_seed_and_differ_between_runs():
    """Test that a seed gives the same seeds every time, and every run a seed of its own."""
    seeds = get_seeds(0, 3)
    assert seeds == get_seeds(0, 3)
    assert len(set(seeds)) == 3


def test_seeds_of_a_generator_follow_those_of_its_seed():
    """Test that a generator gives the seeds of the seed it started from, and new seeds on its next call."""
    generator = np.random.default_rng(0)
    assert get_seeds(generator, 3) == get_seeds(0, 3)
    assert get_seeds(generator, 3) != get_seeds(0, 3)


def test_a_seed_becomes_the_seed_of_a_system_that_takes_one():
    """Test that a seed sets `random_state` on a system that takes it, and leaves another system as it is."""
    assert build_system(SIRSystem(), {}, 5).random_state == 5
    assert 'random_state' not in build_system(LogisticGrowthSystem(), {}, 5).get_params(deep=False)


def test_settings_of_a_method_update_its_defaults():
    """Test that the given settings update the defaults, and an unknown method or setting raises an error."""
    defaults = {'morris': {'n_trajectories': 10}, 'oat': {}}
    assert get_method_params('sensitivity', 'morris', None, defaults) == {'n_trajectories': 10}
    with pytest.raises(ValidationError, match="sensitivity has method='sobol'"):
        get_method_params('sensitivity', 'sobol', None, defaults)
    with pytest.raises(ValidationError, match=r"n_samples in `method_params`, which the method 'oat' does not take"):
        get_method_params('sensitivity', 'oat', {'n_samples': 3}, defaults)


@pytest.mark.parametrize('executor', ['serial', 'thread'])
def test_map_calls_logs_the_calls_done_out_of_the_total(executor, caplog):
    """Test that every finished call logs how many of the calls are done."""
    with caplog.at_level(logging.INFO, logger='skcomplex'):
        map_calls(abs, [-3, 1], executor)
    assert [record.getMessage() for record in caplog.records] == ['1 of 2 calls done.', '2 of 2 calls done.']


def test_set_verbosity_sets_the_level_and_restores_it():
    """Test that every level of `verbose` sets the level of the logger for the block, which ends as it began."""
    logger = logging.getLogger('skcomplex')
    before = logger.level
    for verbose, level in [(0, logging.WARNING), (1, logging.INFO), (2, logging.DEBUG), (5, logging.DEBUG)]:
        with set_verbosity(verbose):
            assert logger.level == level
        assert logger.level == before


def test_set_verbosity_adds_a_handler_only_when_the_logger_has_none():
    """Test that a verbose block adds a handler to standard error only to a logger without one, and removes it."""
    logger = logging.getLogger('skcomplex')
    assert not logger.handlers
    with set_verbosity(1):
        assert [type(handler) for handler in logger.handlers] == [logging.StreamHandler]
    assert not logger.handlers
    own = logging.NullHandler()
    logger.addHandler(own)
    try:
        with set_verbosity(1):
            assert logger.handlers == [own]
    finally:
        logger.removeHandler(own)


def test_set_verbosity_rejects_a_level_that_is_no_nonnegative_integer():
    """Test that a negative or fractional level raises an error naming it."""
    for verbose in (-1, 0.5, True):
        with pytest.raises(ValidationError, match='verbose'), set_verbosity(verbose):
            pass


def test_get_metrics_gives_the_defaults_and_rejects_no_dict_of_functions():
    """Test that `None` gives the default metrics and that a list of names raises an error naming the experiment."""
    assert get_metrics('identify', None, {'r2': r2_score}) == {'r2': r2_score}
    with pytest.raises(ValidationError, match='identify has scoring'):
        get_metrics('identify', ['r2'], {'r2': r2_score})
