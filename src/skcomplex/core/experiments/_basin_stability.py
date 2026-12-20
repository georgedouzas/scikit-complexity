"""Estimate the share of random initial states that end in each final behaviour."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from _pickle import PicklingError
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler

import numpy as np
import numpy.typing as npt

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.problems import BaseProblem, Problem
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Data, Horizon
from ..enums import DomainKind
from ..errors import ExperimentError, ValidationError
from ._designs import _get_rows
from ._replicate import _run_replicated
from ._runs import _check_count, _check_source, _find_layout, _parse_index, _run_experiment, _Scenario
from ._utils import _check_experiment, build_system, check_executor, get_problem, set_verbosity
from .types import Row, SystemSource

INTEGER_KINDS = (DomainKind.INTEGER, DomainKind.BOOLEAN)


def _get_components(problem: BaseProblem, bounds: Mapping[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Return the bounds with the range of a vector path given to each component.

    A path that is not a scalar gives its range to each of its components, named `path[i]`, or `path[i, j]` for a value
    of two axes, in C order, and an indexed path of the bounds keeps its own range.

    Args:
        problem:
            The compiled problem of the system.

        bounds:
            The `(low, high)` bounds by dotted path or name.

    Returns:
        components:
            The bounds by dotted path of a scalar, of a component, or by name.
    """
    components: dict[str, tuple[float, float]] = {}
    for path, bound in bounds.items():
        layout = _find_layout(problem, path)
        shape = () if layout is None else layout.get_entry(path).shape
        if not shape:
            components[path] = bound
            continue
        for index in np.ndindex(shape):
            component = f'{path}[{", ".join(str(item) for item in index)}]'
            components[component] = bounds.get(component, bound)
    return components


def _is_integer(problem: BaseProblem, path: str) -> bool:
    """Return whether the values of a path, or of its base path, are integers.

    Args:
        problem:
            The compiled problem of the system.

        path:
            The dotted path or name.

    Returns:
        integer:
            Whether the domain of the path holds integers or booleans.
    """
    base = _parse_index(path)[0]
    layout = _find_layout(problem, base)
    return layout is not None and layout.get_entry(base).kind in INTEGER_KINDS


def _check_picklable(classifier: Callable[[TrajectoryResult], object], executor: str | Executor) -> None:
    """Raise an error for a classifier of runs on processes that cannot be pickled.

    Args:
        classifier:
            The classifier.

        executor:
            The executor of the runs.

    Raises:
        ExperimentError:
            The runs are on processes and the classifier cannot be pickled.
    """
    if executor != 'process' and not isinstance(executor, ProcessPoolExecutor):
        return
    try:
        ForkingPickler.dumps(classifier)
    except (PicklingError, AttributeError, TypeError) as error:
        name = getattr(classifier, '__qualname__', repr(classifier))
        error_msg = (
            f'The classifier {name} cannot be pickled, so it cannot run on processes. Define it at module level, or '
            "use executor='thread'."
        )
        raise ExperimentError(error_msg) from error


def _box_label(
    classifier: Callable[[TrajectoryResult], object],
    trajectory: TrajectoryResult,
) -> npt.NDArray[np.object_]:
    """Return the label of a run boxed in an array of no axes.

    The runs thus keep it as the classifier returned it.

    Args:
        classifier:
            The classifier.

        trajectory:
            The trajectory of the run.

    Returns:
        box:
            The array of no axes that holds the label.
    """
    box = np.empty((), dtype=object)
    box[()] = classifier(trajectory)
    return box


def _check_labels(labels: list[object]) -> None:
    """Raise an error for a label that is not hashable.

    Args:
        labels:
            The labels of the runs.

    Raises:
        ValidationError:
            A label is not hashable.
    """
    for label in labels:
        try:
            hash(label)
        except TypeError as error:
            error_msg = (
                f'The classifier returned the label {label!r}, which is not hashable. Return a hashable value, such '
                'as a string, a number, or a tuple.'
            )
            raise ValidationError(error_msg) from error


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
            A mapping from dotted state path to the `(low, high)` bounds of its initial value. Every component of a
            state that is not a scalar, such as a vector or the states of the members of a group, is drawn on its own
            from the bounds of its path and recorded as `path[i]`. An indexed path, such as `bob.x[1]`, gives one
            component its own bounds, and a component no path names keeps the initial value of the system.

        classifier:
            A function of a trajectory that returns the label of the attractor it ends in.

        n:
            The number of initial states.

        horizon:
            The end time or the frame times of every run, routed to `simulate`.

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
            No bounds are given, the number of initial states is not a positive integer, an indexed path names no
            component of its state, a vectorised run does not compile to a general problem, or a label is not
            hashable.

        ExperimentError:
            The system is a name, or the runs are on processes and the classifier cannot be pickled.

    See Also:
        orbit_diagram: Shows the values a run visits over a range of a parameter.
        ensemble: Runs a system many times with independent random streams.

    Examples:
        >>> from skcomplex.core.experiments import basin_stability
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> well = Interaction('well', roles={'target': 'ball'},
        ...     laws=lambda s: [RateLaw(s.target.x, s.target.x - s.target.x**3)])
        >>> system = System(elements=[Element('ball', values={'x': 0.5})], interactions=[well])
        >>> sorted(basin_stability(system, {'ball.x': (-2, 2)}, lambda run: 'tipped', n=3, horizon=1.0).rows[0])
        ['ball.x']
    """
    with set_verbosity(verbose):
        _check_experiment(basin_stability, _check_source(system))
        check_executor(executor)
        if not bounds:
            error_msg = 'Basin stability needs the bounds of at least one initial state.'
            raise ValidationError(error_msg)
        _check_count('n', n)
        _check_picklable(classifier, executor)
        problem = get_problem(build_system(system, {}))
        components = _get_components(problem, bounds)
        integers = [path for path in components if _is_integer(problem, path)]
        rows = _get_rows(components, 'random', n, random_state, integers)
        if vectorized:
            values = {path: np.asarray([row[path] for row in rows], dtype=float) for path in components}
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
                scoring={'label': functools.partial(_box_label, classifier)},
                horizon=horizon,
                data=data,
                random_state=random_state,
                executor=executor,
            )
            labels = [box.item() for box in result['score_label']]
        _check_labels(labels)
        fractions = {label: count / n for label, count in Counter(labels).items()}
        errors = {label: float(np.sqrt(fraction * (1 - fraction) / n)) for label, fraction in fractions.items()}
        return BasinStabilityResult(rows, labels, fractions, errors)
