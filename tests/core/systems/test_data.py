"""Test the `_data` module of `skcomplex.core.systems`."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import as_dataset
from skcomplex.systems.biology.ecology import LogisticGrowthSystem


def test_as_dataset_dict_series() -> None:
    """A dict of `(times, values)` gives series over `time`, joined on the union of their times."""
    dataset = as_dataset({'prey.x': ([0.0, 1.0], [10.0, 12.0]), 'predator.x': ([1.0, 2.0], [3.0, 4.0])})
    assert dataset['time'].to_numpy().tolist() == [0.0, 1.0, 2.0]
    assert dataset['prey.x'].dims == ('time',)
    assert np.isnan(dataset['prey.x'].sel(time=2.0).item())
    assert dataset['predator.x'].sel(time=2.0).item() == 4.0


def test_as_dataset_dict_value_at_one_time() -> None:
    """A dict of values gives variables with no time, along `member` when they have members."""
    dataset = as_dataset({'ball.x': 20.0, 'voters.opinion': np.zeros(5)})
    assert dataset['ball.x'].dims == ()
    assert dataset['voters.opinion'].dims == ('member',)


def test_as_dataset_dict_series_of_members() -> None:
    """A series of a group of members runs over `time` and `member`."""
    dataset = as_dataset({'walkers.x': ([0.0, 1.0], np.zeros((2, 3)))})
    assert dataset['walkers.x'].dims == ('time', 'member')


def test_as_dataset_dataframe() -> None:
    """A DataFrame gives its index as `time` and its columns as variables."""
    frame = pd.DataFrame({'population.x': [1.0, 2.0, 4.0]}, index=[0.0, 0.5, 1.0])
    dataset = as_dataset(frame)
    assert dataset['time'].to_numpy().tolist() == [0.0, 0.5, 1.0]
    assert dataset['population.x'].to_numpy().tolist() == [1.0, 2.0, 4.0]


def test_as_dataset_dataset() -> None:
    """A Dataset passes through, with any dimension such as `event`."""
    dataset = xr.Dataset({'arrivals': (('event',), [0.3, 1.2, 2.5])})
    assert as_dataset(dataset) is dataset


def test_as_dataset_trajectory() -> None:
    """A trajectory converts with `to_dataset`."""
    trajectory = LogisticGrowthSystem().prepare().simulate(horizon=[0.0, 1.0, 2.0])
    dataset = as_dataset(trajectory)
    assert dataset['time'].to_numpy().tolist() == [0.0, 1.0, 2.0]
    assert 'population.x' in dataset


def test_as_dataset_unknown_input() -> None:
    """Another type raises an error that names the accepted ones."""
    with pytest.raises(ValidationError, match='not a list'):
        as_dataset([1.0, 2.0])


def test_as_dataset_name_no_string() -> None:
    """A name of a dict that is no string raises an error."""
    with pytest.raises(ValidationError, match='names of data are strings'):
        as_dataset({1: 2.0})
