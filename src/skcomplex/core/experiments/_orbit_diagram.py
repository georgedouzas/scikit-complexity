"""Build orbit diagrams, the values an observable visits over a parameter range."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Data, Horizon
from ..errors import ValidationError
from ..types import Array
from ._replicate import _run_replicated
from ._runs import TIME_TOLERANCE, _check_count, _check_source, _run_experiment, _Scenario
from ._utils import _check_experiment, check_executor, set_verbosity
from .types import SystemSource


@dataclass(frozen=True)
class OrbitDiagramResult:
    """A result of `orbit_diagram`, the values visited for every value of a parameter.

    It holds the values a run keeps visiting after it settles, for every value of the parameter, and the period of
    each orbit, so a period of 2 means a cycle between two values and 0 an orbit that does not repeat within the kept
    values. It shows the period doubling of a population, the route to chaos of a forced pendulum, and the pulses of a
    laser.

    Read more in the user guide, under Run experiments.

    Args:
        points:
            The kept values of the observable for every value of the parameter.

        periods:
            The period of the orbit for every value of the parameter, the smallest shift after which the rounded kept
            values repeat at least once in full, or 0 when they never do, as for a chaotic orbit.

    See Also:
        orbit_diagram: Returns this result.

    Examples:
        >>> from skcomplex.core.experiments import orbit_diagram
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.systems import System
        >>> logistic = Interaction('logistic', roles={'target': 'map'}, params={'r': 3.0},
        ...     laws=lambda s: [UpdateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x))])
        >>> system = System(elements=[Element('map', values={'x': 0.2})], interactions=[logistic])
        >>> orbit_diagram(system, 'logistic__r', [2.9, 3.2], 'map.x', transient=1000, keep=20).periods.tolist()
        [1, 2]
    """

    points: list[Array]
    periods: npt.NDArray[np.int64]


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags()))
def orbit_diagram(
    system: SystemSource,
    parameter: str,
    values: Sequence[float],
    observable: str,
    *,
    transient: float,
    keep: int,
    horizon: Horizon | None = None,
    data: Data | None = None,
    decimals: int = 6,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    vectorized: bool = False,
    verbose: int = 0,
) -> OrbitDiagramResult:
    """Return the values an observable visits after a transient, per parameter value.

    It runs the system for every value of `parameter` through `horizon`, by default the `keep` frames 1 apart from
    `transient` on, and keeps the values of `observable` from `transient` on, so a settled cycle shows as the few values
    it repeats. With `vectorized`, every value runs as one member of a single simulation. It shows the period doubling
    of the logistic map of a population, the route to chaos of a forced pendulum, and the pulses of a laser.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system, or a factory of systems, such as a system class.

        parameter:
            The parameter to sweep, a name `set_params` takes such as `r` or `growth__r`, or a dotted path such as
            `logistic.r`, which runs one prepared clone.

        values:
            The values of the parameter.

        observable:
            The state or observable path whose values are kept.

        transient:
            The simulated time discarded before keeping values.

        keep:
            The number of frames kept after the transient.

        horizon:
            The frame times of every run, routed to `simulate`, or `None` for `keep` frames 1 apart from `transient` on,
            the steps of maps.

        data:
            The history routed to `prepare` of every run, such as start values, or `None` for none.

        decimals:
            The decimals the kept values are rounded to before the period of every orbit is found.

        random_state:
            The seed or the generator of stochastic runs.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor of the separate runs.

        vectorized:
            Whether to run every value as a member of one simulation of the replicated system, with `parameter` a
            dotted path such as `'logistic.r'`. It is much faster for many values, such as a scan of a map over 1200
            values in about a second.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The kept values and the period of the orbit of every value of the parameter.

    Raises:
        ValidationError:
            No value is given, or the number of kept frames is not a positive integer.

        ExperimentError:
            The system is a name.

    See Also:
        basin_stability: Gives the share of initial states per final behaviour.
        sweep: Runs a system over values of its parameters.

    Examples:
        >>> from skcomplex.core.experiments import orbit_diagram
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.systems import System
        >>> logistic = Interaction('logistic', roles={'target': 'map'}, params={'r': 3.0},
        ...     laws=lambda s: [UpdateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x))])
        >>> system = System(elements=[Element('map', values={'x': 0.2})], interactions=[logistic])
        >>> diagram = orbit_diagram(system, 'logistic__r', [2.9, 3.2], 'map.x', transient=1000, keep=20)
        >>> diagram.periods.tolist()
        [1, 2]
    """
    with set_verbosity(verbose):
        _check_experiment(orbit_diagram, _check_source(system))
        check_executor(executor)
        if not len(values):
            error_msg = 'An orbit diagram needs at least one value of the parameter.'
            raise ValidationError(error_msg)
        _check_count('keep', keep)
        times = transient + np.arange(keep, dtype=float) if horizon is None else horizon
        if vectorized:
            trajectory, _ = _run_replicated(system, {parameter: list(values)}, times, random_state)
            observed = np.asarray(trajectory.get_values(observable), dtype=np.float64)
            series = observed[np.asarray(trajectory.times) >= transient - 1e-9]
            points = [series[:, index] for index in range(len(values))]
        else:
            result = _run_experiment(
                system,
                [{parameter: value} for value in values],
                [_Scenario()],
                1,
                scoring={'points': functools.partial(_get_points, observable=observable, transient=transient)},
                horizon=times,
                data=data,
                random_state=random_state,
                executor=executor,
            )
            points = [np.asarray(series, dtype=float) for series in result['score_points']]
        periods = np.asarray([_get_period(np.round(series, decimals)) for series in points], dtype=np.int64)
        return OrbitDiagramResult(points, periods)


def _get_points(trajectory: TrajectoryResult, observable: str, transient: float) -> Array:
    """Return the values of an observable of a run from the transient on."""
    keep = np.asarray(trajectory.times) >= transient - TIME_TOLERANCE
    return np.asarray(trajectory.get_values(observable), dtype=float)[keep]


def _get_period(series: Array) -> int:
    """Return the smallest shift after which a series repeats in full, or 0."""
    for shift in range(1, len(series) // 2 + 1):
        if np.array_equal(series[shift:], series[:-shift]):
            return shift
    return 0
