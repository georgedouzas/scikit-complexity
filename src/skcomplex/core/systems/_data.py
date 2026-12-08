"""Convert the data a system takes to one labelled structure."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from ..engine.runtime.types import Data
from ..errors import ValidationError

TIME = 'time'
MEMBER = 'member'
SERIES_LENGTH = 2
ACCEPTED = (
    'a dict of `name: (times, values)` or `name: value`, a pandas DataFrame indexed by time, an `xarray.Dataset`, or a '
    '`TrajectoryResult`'
)


def _get_dimensions(name: str, values: np.ndarray, leading: tuple[str, ...]) -> tuple[str, ...]:
    """Return the dimensions of the values of a variable, `member` after the leading ones and numbered after it."""
    extra = values.ndim - len(leading)
    named = (MEMBER,)[:extra]
    return (*leading, *named, *(f'{name}_dim_{index}' for index in range(1, extra)))


def _is_series(value: object) -> bool:
    """Return whether a value of a dict is a pair of times and values at those times."""
    if not isinstance(value, tuple) or len(value) != SERIES_LENGTH:
        return False
    times, values = value
    if isinstance(times, str) or np.ndim(times) != 1:
        return False
    return np.ndim(values) >= 1 and len(np.asarray(values, dtype=object)) == len(np.asarray(times))


def _get_variable(name: str, value: object) -> xr.DataArray:
    """Return a variable of a dict as an array over its dimensions.

    A pair of times and values gives a series over `time`, and any other value is a value at one time, along `member`
    when it has members.
    """
    if isinstance(value, xr.DataArray):
        return value.rename(name)
    if _is_series(value):
        times, values = cast(tuple[object, object], value)
        array = np.asarray(values)
        coordinates = {TIME: np.asarray(cast(npt.ArrayLike, times), dtype=float)}
        return xr.DataArray(array, dims=_get_dimensions(name, array, (TIME,)), coords=coordinates, name=name)
    if isinstance(value, str):
        return xr.DataArray(np.asarray(value, dtype=object), name=name)
    array = np.asarray(value)
    return xr.DataArray(array, dims=_get_dimensions(name, array, ()), name=name)


def _get_mapping_dataset(data: Mapping[str, object]) -> xr.Dataset:
    """Return the dataset of a dict, whose series are joined on the union of their times."""
    for name in data:
        if not isinstance(name, str):
            error_msg = f'The names of data are strings, such as dotted state names, not {name!r}.'
            raise ValidationError(error_msg)
    variables = [_get_variable(name, value) for name, value in data.items()]
    if not variables:
        return xr.Dataset()
    return xr.merge(variables, join='outer', compat='no_conflicts')


def as_dataset(data: Data) -> xr.Dataset:
    """Return data as named variables over named dimensions.

    A dict maps a name to a pair `(times, values)` for a series, or to a value at one time, such as
    `{'ball.x': 20.0}` or `{'voters.opinion': x0}` along `member`. A pandas DataFrame gives its index as `time` and its
    columns as variables, an `xarray.Dataset` passes through, and a trajectory converts with `to_dataset()`. Series at
    different times share the union of their times, with NaN where a series has no value. It reads the observed size
    of a population, the forcing of a climate model, or the opinions of voters alike.

    Read more in the user guide, under Simulate.

    Args:
        data:
            The data, a dict, a DataFrame, a Dataset, or a trajectory.

    Returns:
        dataset:
            The data as an `xarray.Dataset`.

    Raises:
        ValidationError:
            The data is of another type, or a name of a dict is no string, with the accepted types in the message.

    See Also:
        BaseSystem: Takes data in `prepare` and `simulate`.

    Examples:
        >>> from skcomplex.core.systems import as_dataset
        >>> dataset = as_dataset({'population.x': ([0.0, 1.0, 2.0], [10.0, 14.0, 19.0])})
        >>> dataset['population.x'].dims, dataset['time'].values.tolist()
        (('time',), [0.0, 1.0, 2.0])
    """
    if isinstance(data, xr.Dataset):
        return data
    if isinstance(data, pd.DataFrame):
        times = np.asarray(data.index, dtype=float)
        return xr.Dataset(
            {str(column): (TIME, data[column].to_numpy()) for column in data.columns},
            coords={TIME: times},
        )
    if isinstance(data, Mapping):
        return _get_mapping_dataset(cast(Mapping[str, object], data))
    convert = getattr(data, 'to_dataset', None)
    if callable(convert):
        dataset = convert()
        if isinstance(dataset, xr.Dataset):
            return dataset
    error_msg = f'Data is {ACCEPTED}, not a {type(data).__name__}.'
    raise ValidationError(error_msg)
