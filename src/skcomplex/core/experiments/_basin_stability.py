"""Estimate the share of random initial states that end in each final behaviour."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.problems import Problem
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Data, Horizon
from ..enums import DomainKind
from ..errors import ValidationError
from ._designs import _get_rows
from ._replicate import _run_replicated
from ._runs import _check_count, _check_source, _run_experiment, _Scenario
from ._utils import _check_experiment, build_system, check_executor, get_problem, set_verbosity
from .types import Row, SystemSource

INTEGER_KINDS = (DomainKind.INTEGER, DomainKind.BOOLEAN)


@dataclass(frozen=True)
class BasinStabilityResult:
    """A result of `basin_stability`, the share of initial states per final behaviour.

    It holds the random initial states, the final behaviour each one ended in, and the share of the states that reached
    each behaviour with its standard error, such as `{'capacity': 1.0}` when every population grows to its capacity. It
    reports how often a power grid stays in step, how often a species survives, and how often a genetic switch ends on.

    Read more in the user guide, under Run experiments.

    Args:
        rows:
            The initial states, one mapping from dotted path to value per run.

        labels:
            The attractor label of every initial state.

        fractions:
            The fraction of initial states per attractor label.

        errors:
            The standard error of every fraction.

    See Also:
        basin_stability: Returns this result.

    Examples:
        >>> from skcomplex.core.experiments import BasinStabilityResult
        >>> BasinStabilityResult([], [], {'capacity': 1.0}, {'capacity': 0.0}).fractions
        {'capacity': 1.0}
    """

    rows: list[Row]
    labels: list[object]
    fractions: dict[object, float]
    errors: dict[object, float]


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags()))
def basin_stability(
    system: SystemSource,
    bounds: Mapping[str, tuple[float, float]],
    classifier: Callable[[TrajectoryResult], object],
    *,
    n: int = 500,
    horizon: Horizon | None = None,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    vectorized: bool = False,
    verbose: int = 0,
) -> BasinStabilityResult:
    """Return the share of random initial states that end in each final behaviour.

    It draws initial states at random within `bounds`, runs each one through `horizon`, and asks `classifier` which
    final behaviour the run settled into, such as a resting state or a cycle. The share of each behaviour says how well
    it withstands large disturbances. With `vectorized`, every initial state runs as one member of a single simulation.
    It measures how often a power grid stays in step after a fault, how often a population survives, and how often a
    genetic switch ends on rather than off.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system, or a factory of systems, such as a system class.

        bounds:
            A mapping from dotted state path to the `(low, high)` bounds of its initial value.

        classifier:
            A function of a trajectory that returns the label of the attractor it ends in.

        n:
            The number of initial states.

        horizon:
            The end time or the frame times of every run, routed to `simulate`, or `None` for the tuned horizon of the
            system.

        data:
            The history routed to `prepare` of every run, such as start values or drivers, or `None` for none.

        random_state:
            The seed or the generator of the initial states and the runs.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor of the separate runs.

        vectorized:
            Whether to run every initial state as a member of one simulation of the replicated system.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The initial states, their attractor labels, and the fraction and its error per attractor.

    Raises:
        ValidationError:
            No bounds are given, the number of initial states is not a positive integer, or a vectorised run does not
            compile to a general problem.

        ExperimentError:
            The system is a name.

    See Also:
        orbit_diagram: Shows the values a run visits over a range of a parameter.
        ensemble: Runs a system many times with independent random streams.

    Examples:
        >>> from skcomplex.core.experiments import basin_stability
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> bounds = {'population.x': (0.1, 10)}
        >>> basin_stability(LogisticGrowthSystem(), bounds, lambda run: 'capacity', n=5, horizon=5).fractions
        {'capacity': 1.0}
    """
    with set_verbosity(verbose):
        _check_experiment(basin_stability, _check_source(system))
        check_executor(executor)
        if not bounds:
            error_msg = 'Basin stability needs the bounds of at least one initial state.'
            raise ValidationError(error_msg)
        _check_count('n', n)
        states = get_problem(build_system(system, {})).states
        integers = [path for path in bounds if states.has(path) and states.get_entry(path).kind in INTEGER_KINDS]
        rows = _get_rows(bounds, 'random', n, random_state, integers)
        if vectorized:
            values = {path: np.asarray([row[path] for row in rows], dtype=float) for path in bounds}
            trajectory, original = _run_replicated(system, values, horizon, random_state)
            problem = get_problem(original)
            if not isinstance(problem, Problem):
                error_msg = (
                    f'A vectorised basin reads the members of a general problem, not of a {type(problem).__name__}.'
                )
                raise ValidationError(error_msg)
            labels = [classifier(trajectory.get_member(index, original)) for index in range(n)]
        else:
            result = _run_experiment(
                system,
                rows,
                [_Scenario()],
                1,
                scoring={'label': classifier},
                horizon=horizon,
                data=data,
                random_state=random_state,
                executor=executor,
            )
            labels = result['score_label'].tolist()
        fractions = {label: count / n for label, count in Counter(labels).items()}
        errors = {label: float(np.sqrt(fraction * (1 - fraction) / n)) for label, fraction in fractions.items()}
        return BasinStabilityResult(rows, labels, fractions, errors)
