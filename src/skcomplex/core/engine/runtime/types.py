"""Define the protocols of the systems and records that a run reads."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Protocol

import numpy.typing as npt
import pandas as pd
import xarray as xr

from ..problems import BaseProblem

__all__: list[str] = [
    'Data',
    'Horizon',
]

type Data = Mapping[str, object] | pd.DataFrame | xr.Dataset | DatasetSourceProtocol
type Horizon = float | npt.ArrayLike


class ProblemRecordProtocol(Protocol):
    """A protocol of a record of a run that holds the problem it ran.

    A record such as a trajectory holds the compiled problem of its run, whose layouts name the states and parameters,
    such as the size of a population, the heading of a bird, or the price of a market.

    Read more in the user guide, under Simulate.

    See Also:
        TrajectoryResult: The record of a run that `simulate` returns.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> from skcomplex.core.engine.runtime.types import ProblemRecordProtocol
        >>> record: ProblemRecordProtocol = system.prepare().simulate(horizon=0)
        >>> record.problem.states.names
        ['population.x']
    """

    @property
    def problem(self) -> BaseProblem:
        """The compiled problem of the run."""
        ...


class DatasetSourceProtocol(Protocol):
    """A protocol of a record that converts to labelled data, such as a trajectory.

    A record such as `TrajectoryResult` turns its values over time into an `xarray.Dataset`, so the output of one run
    is the data of another, for the size of a population, the opinions of voters, or the prices of a market.

    Read more in the user guide, under Simulate.

    See Also:
        TrajectoryResult: The record of a run that `simulate` returns.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> from skcomplex.core.engine.runtime.types import DatasetSourceProtocol
        >>> record: DatasetSourceProtocol = system.prepare().simulate(horizon=1)
        >>> list(record.to_dataset().data_vars)
        ['population.x', 'growth.r', 'growth.K']
    """

    def to_dataset(self) -> xr.Dataset:
        """Return the values of the record as named variables over named dimensions.

        Returns:
            dataset:
                The labelled data.
        """
        ...


class SimulatorProtocol(Protocol):
    """A protocol of a prepared system that simulates, which a trajectory reads.

    A ready-made system or a `System` satisfies it once prepared, and `TrajectoryResult.get_member` reads the layout of
    one member from a run of no length, for an epidemic, a flock, or a market alike.

    Read more in the user guide, under Simulate.

    See Also:
        TrajectoryResult: The record whose members it lays out.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> from skcomplex.core.engine.runtime.types import SimulatorProtocol
        >>> population = Element('population', values={'x': 10.0})
        >>> system: SimulatorProtocol = System(elements=[population], interactions=[growth]).prepare()
        >>> system.simulate(horizon=0).problem.states.names
        ['population.x']
    """

    def simulate(self, horizon: float | npt.ArrayLike | None = None) -> ProblemRecordProtocol:
        """Simulate the prepared system through the times of a horizon.

        Args:
            horizon:
                The end time, or the frame times.

        Returns:
            record:
                The record of the run.
        """
        ...
