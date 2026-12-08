"""Run a system over rows, scenarios, and replicates, one seed per replicate."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import re
import sys
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from ..engine.problems import BaseProblem, Entry, Layout
from ..engine.runtime import TrajectoryResult
from ..errors import ExperimentError, ValidationError
from ..systems import BaseSystem
from ._utils import build_system, check_executor, get_problem, get_seeds, map_calls, simulate_system, takes_seed
from .types import Row, Scorer, Scoring, SystemSource

TIME_TOLERANCE = 1e-12
SCENARIO_SETTINGS = ('overrides', 'schedule', 'system')
INDEXED_PATH = re.compile(r'(?P<base>[^\[\]]+)\[(?P<index>[^\[\]]*)\]')


type Prepared = MutableMapping[Hashable, BaseSystem]


@dataclass(frozen=True)
class _Scenario:
    """A named variant of a system, built by `compare_scenarios`.

    `overrides` maps a name `set_params` takes, or a dotted path, to its value before the run, `schedule` holds the
    changes `(time, dotted parameter path, value)` during the run, and `system` replaces the system, or is `None`.
    """

    name: str = 'baseline'
    overrides: Mapping[str, object] | None = None
    schedule: Sequence[tuple[float, str, object]] = ()
    system: BaseSystem | None = None


@dataclass(frozen=True)
class _Task:
    """One run of an experiment, sent as it is to a worker process.

    Args:
        source:
            The system, or the factory of systems.

        row:
            The values of the run, by model parameter or dotted path.

        scenario:
            The scenario.

        random_state:
            The seed of the replicate of the run.

        until:
            The end time of the run, or `None` for the tuned end time of the system.

        dt:
            The time between frames, or `None` for the tuned one.

        scoring:
            The scorers of the run by name, or none for the last value of every observable or state.
    """

    source: SystemSource
    row: Row
    scenario: _Scenario
    random_state: int
    until: float | None
    dt: float | None
    scoring: tuple[tuple[str, Scorer], ...]


def _check_source(source: object) -> SystemSource:
    """Return the system of an experiment after checking it.

    It is a system or a factory of systems.

    Args:
        source:
            The system or the factory to check.

    Returns:
        source:
            The system, or the factory of systems.

    Raises:
        ExperimentError:
            The source is a system name, or neither a system nor a factory.
    """
    if isinstance(source, str):
        error_msg = (
            f'An experiment takes a system or a factory of systems, not the system name {source!r}. Pass an instance '
            'of the system class, such as `SIRSystem()`, or the class itself.'
        )
        raise ExperimentError(error_msg)
    if isinstance(source, BaseSystem) or callable(source):
        return source
    error_msg = f'An experiment takes a system or a factory of systems, not {source!r}.'
    raise ExperimentError(error_msg)


def _check_count(name: str, value: object) -> None:
    """Raise an error for a count of an experiment that is not a positive integer.

    An example of a count is `replicates`.

    Args:
        name:
            The name of the setting.

        value:
            The value of the setting.

    Raises:
        ValidationError:
            The value is not a positive integer.
    """
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        error_msg = f'{name} = {value!r} must be a positive integer.'
        raise ValidationError(error_msg)


def _check_scorer(name: str, scorer: object) -> Scorer:
    """Return a scorer after checking it, a path or a function of a trajectory.

    Args:
        name:
            The name of the scorer.

        scorer:
            The scorer to check.

    Returns:
        scorer:
            The scorer.

    Raises:
        ValidationError:
            The scorer is neither a path nor a function.
    """
    if isinstance(scorer, str) or callable(scorer):
        return scorer
    error_msg = (
        f'The scorer {name!r} of `scoring` is {scorer!r}. A scorer is the path of a state or an observable, whose last '
        'value it gives, or a function of a trajectory.'
    )
    raise ValidationError(error_msg)


def _check_scoring(scoring: Scoring | None) -> tuple[tuple[str, Scorer], ...]:
    """Return the scorers of an experiment by name after checking them.

    Args:
        scoring:
            A dict of scorers by name, or `None` for the last value of every observable or state.

    Returns:
        scorers:
            The pairs of name and scorer.

    Raises:
        ValidationError:
            The scoring is no dict with string names, or a scorer is neither a path nor a function.
    """
    if scoring is None:
        return ()
    if not isinstance(scoring, Mapping) or not all(isinstance(name, str) for name in scoring):
        error_msg = (
            f'`scoring` is {scoring!r}. It takes a dict of scorers by name, such as '
            "{'peak': lambda trajectory: trajectory.get_values('I.x').max()}, or `None`."
        )
        raise ValidationError(error_msg)
    return tuple((name, _check_scorer(name, scorer)) for name, scorer in scoring.items())


def _get_score(trajectory: TrajectoryResult, scorer: Scorer) -> object:
    """Return the score of a run, the last value of a path or the value of a function.

    Args:
        trajectory:
            The trajectory of the run.

        scorer:
            The path of a state or an observable, or a function of a trajectory.

    Returns:
        score:
            The score.
    """
    if callable(scorer):
        return scorer(trajectory)
    values = np.asarray(trajectory.get_values(scorer))
    return values[-1] if len(values) else np.nan


def _get_scores(trajectory: TrajectoryResult, scoring: Sequence[tuple[str, Scorer]]) -> dict[str, Any]:
    """Return the scores of a run by name.

    Without scorers, they are the last value of every observable, or of every state when the system declares none.

    Args:
        trajectory:
            The trajectory of the run.

        scoring:
            The pairs of name and scorer.

    Returns:
        scores:
            The scores by name.
    """
    if not scoring:
        problem = trajectory.problem
        paths = [
            f'{scope}/{observable.label}' if scope else observable.label for scope, observable in problem.observables
        ] or list(problem.states.names)
        scoring = [(path, path) for path in paths]
    return {name: _get_score(trajectory, scorer) for name, scorer in scoring}


def _stack(values: Sequence[object]) -> npt.NDArray[np.generic]:
    """Return the values of every run as one array.

    Scalars become a vector, arrays of one shape are stacked with one row per run, and other values are kept in an
    object vector.

    Args:
        values:
            One value per run.

    Returns:
        array:
            The array of the values.
    """
    arrays = [np.asarray(value) for value in values]
    if arrays and arrays[0].dtype != object and len({(array.shape, array.dtype.kind) for array in arrays}) == 1:
        return np.stack(arrays)
    stacked = np.empty(len(values), dtype=object)
    stacked[:] = list(values)
    return stacked


def _parse_index(path: str) -> tuple[str, tuple[int, ...] | None]:
    """Return the base path of a dotted path and its indices, or `None` for none.

    An indexed path names one component of a vector state or one member of a group, such as `bob.x[1]`, or of a
    state of two axes, such as `grid.u[2, 3]`.

    Args:
        path:
            The dotted path, with or without indices.

    Returns:
        base:
            The path without its indices.

        index:
            The indices of the component, or `None`.

    Raises:
        ValidationError:
            The indices are not integers.
    """
    if not path.endswith(']'):
        return path, None
    match = INDEXED_PATH.fullmatch(path)
    parts = [] if match is None else [part.strip() for part in match['index'].split(',')]
    if match is None or not all(part.isdigit() for part in parts):
        error_msg = (
            f'{path} is not a valid indexed path. An indexed path names one component of a state or a parameter by '
            'nonnegative integers, such as bob.x[1] or grid.u[2, 3].'
        )
        raise ValidationError(error_msg)
    return match['base'], tuple(int(part) for part in parts)


def _find_layout(problem: BaseProblem, path: str) -> Layout | None:
    """Return the layout of states or parameters that holds a path, or `None`.

    Args:
        problem:
            The compiled problem of the system.

        path:
            The dotted path, without indices.

    Returns:
        layout:
            The layout that holds the path, or `None`.
    """
    return next((layout for layout in (problem.states, problem.parameters) if layout.has(path)), None)


def _get_layout(problem: BaseProblem, path: str) -> Layout:
    """Return the layout of states or parameters that holds the base of a path.

    Args:
        problem:
            The compiled problem of the system.

        path:
            The dotted path, with or without indices.

    Returns:
        layout:
            The layout that holds the base path.

    Raises:
        ValidationError:
            The base path is neither a state nor a parameter.
    """
    layout = _find_layout(problem, _parse_index(path)[0])
    if layout is None:
        names = ', '.join([*problem.states.names, *problem.parameters.names])
        error_msg = f'{path} is neither a state nor a parameter of the system. Available paths are: {names}.'
        raise ValidationError(error_msg)
    return layout


def _check_index(path: str, entry: Entry, index: tuple[int, ...]) -> None:
    """Raise an error for indices that do not name one component of their entry.

    Args:
        path:
            The indexed path.

        entry:
            The entry of its base path.

        index:
            The indices.

    Raises:
        ValidationError:
            The number of indices is not the number of axes of the entry, or an index is out of range.
    """
    if len(index) == len(entry.shape) and all(item < size for item, size in zip(index, entry.shape, strict=True)):
        return
    error_msg = (
        f'{path} names no component of {entry.name}, of shape {entry.shape}. An indexed path takes one index per axis, '
        'each below the size of its axis, and a scalar takes none.'
    )
    raise ValidationError(error_msg)


def _get_start(
    problem: BaseProblem,
    layout: Layout,
    base: str,
    initial: Mapping[str, object],
) -> npt.NDArray[Any]:
    """Return the value a base path starts from, before its indexed components are set.

    Args:
        problem:
            The compiled problem of the system.

        layout:
            The layout that holds the base path.

        base:
            The base path.

        initial:
            The values that replace the initial values of the problem, by dotted path.

    Returns:
        start:
            The value of the base path in `initial`, else its initial value in the problem.
    """
    if base in initial and not isinstance(initial[base], str):
        return np.asarray(cast(npt.ArrayLike, initial[base]))
    vector = problem.initial_state if layout is problem.states else problem.initial_parameters
    entry, indices = layout.locate(base)
    return entry.decode(vector[indices]).reshape(entry.shape)


def _gather_indexed(
    problem: BaseProblem,
    paths: Mapping[str, object],
    initial: Mapping[str, object] | None = None,
    size: int | None = None,
) -> dict[str, Any]:
    """Return values by path, with every indexed path set into its base array.

    The array of a base path starts from its value among the paths, else from `initial`, else from the initial value
    of the problem, and every indexed path sets its component, so a component no path names keeps its start. With
    `size`, every value is a column of one value per member, and the arrays take a leading axis of `size` members.

    Args:
        problem:
            The compiled problem of the system.

        paths:
            The values by dotted path, with or without indices.

        initial:
            The values that replace the initial values of the problem, by dotted path, or `None`.

        size:
            The number of members of every column, or `None` for the values of one run.

    Returns:
        values:
            The values by dotted path without indices.

    Raises:
        ValidationError:
            An indexed path is not valid, names neither a state nor a parameter, or names no component of its base.
    """
    plain: dict[str, Any] = {path: value for path, value in paths.items() if _parse_index(path)[1] is None}
    arrays: dict[str, npt.NDArray[Any]] = {}
    for path, value in paths.items():
        base, index = _parse_index(path)
        if index is None:
            continue
        layout = _get_layout(problem, path)
        entry = layout.get_entry(base)
        _check_index(path, entry, index)
        if base not in arrays:
            start = np.asarray(plain[base] if base in plain else _get_start(problem, layout, base, initial or {}))
            shape = entry.shape if size is None else (size, *entry.shape)
            arrays[base] = np.array(np.broadcast_to(start, shape), dtype=np.result_type(start, float))
        location: tuple[Any, ...] = (..., *index)
        arrays[base][location] = value
    return {**plain, **arrays}


def _split_paths(
    problem: BaseProblem,
    paths: Mapping[str, object],
    initial: Mapping[str, object] | None = None,
) -> tuple[Row, Row]:
    """Return the values of dotted paths split into initial states and parameters.

    An indexed path, such as `bob.x[1]`, sets one component of the value of its base path, whose other components keep
    their start. The values are checked against their domains.

    Args:
        problem:
            The compiled problem of the system.

        paths:
            The values by dotted path, with or without indices.

        initial:
            The values that replace the initial values of the problem, by dotted path, or `None`.

    Returns:
        states:
            The initial values by dotted state path.

        parameters:
            The values by dotted parameter path.

    Raises:
        ValidationError:
            A path is neither a state nor a parameter, an index names no component, or a value is not in its domain.
    """
    states: Row = {}
    parameters: Row = {}
    for name, value in _gather_indexed(problem, paths, initial).items():
        layout = _get_layout(problem, name)
        kept = states if layout is problem.states else parameters
        if not layout.get_entry(name).contains(value):
            error_msg = f'{name} = {value!r} is not in its domain {layout.get_entry(name).domain}.'
            raise ValidationError(error_msg)
        kept[name] = value
    return states, parameters


def _step_function(
    initial: npt.ArrayLike,
    changes: Sequence[tuple[float, npt.ArrayLike]],
) -> Callable[[float], npt.ArrayLike]:
    """Return the step function of time of a series of changes.

    It takes the value of the last change at or before a time, else the initial value.

    Args:
        initial:
            The value before the first change.

        changes:
            The pairs of time and value, sorted by time.

    Returns:
        function:
            The step function of time.
    """

    def value_at(time: float) -> npt.ArrayLike:
        due = [value for start, value in changes if start <= time + TIME_TOLERANCE]
        return due[-1] if due else initial

    return value_at


def _schedule(
    problem: BaseProblem,
    scenario: _Scenario,
    parameters: Mapping[str, object],
) -> dict[str, Callable[[float], npt.ArrayLike]]:
    """Return every parameter a run fixes or a scenario changes as a function of time.

    `simulate` reads these functions. A parameter given by dotted path keeps its value for the whole run. Before its
    first change a scheduled parameter keeps its value, and every change holds from the first frame at or after its
    time.

    Args:
        problem:
            The compiled problem of the system.

        scenario:
            The scenario.

        parameters:
            The values of the run by dotted parameter path.

    Returns:
        schedule:
            The function of time of every parameter by dotted path.
    """
    functions = {path: _step_function(np.asarray(value), []) for path, value in parameters.items()}
    ordered = sorted(scenario.schedule, key=lambda change: change[0])
    for path in dict.fromkeys(name for _, name, _ in ordered):
        if path in parameters:
            initial = np.asarray(parameters[path])
        else:
            layout, vector = (
                (problem.states, problem.initial_state)
                if path in problem.adaptive_parameters
                else (problem.parameters, problem.initial_parameters)
            )
            try:
                entry, indices = layout.locate(path)
                initial = entry.decode(vector[indices]).reshape(entry.shape)
            except KeyError:
                initial = np.full((), np.nan)
        changes = [(time, np.asarray(value)) for time, name, value in ordered if name == path]
        functions[path] = _step_function(initial, changes)
    return functions


def _simulate_task(task: _Task, prepared: Prepared) -> TrajectoryResult:
    """Return the trajectory of one task.

    Names without a dot are parameters, set on a clone of the system with `set_params` or passed to the factory, such
    as the model parameter `r` or the nested name `growth__r`. Dotted paths of states replace initial values, and dotted
    paths of parameters keep their value for the whole run. The seed of the replicate seeds the run unless the row sets
    `random_state` itself. The runs of one structure, the source, the parameters, and the seed of a system that takes
    one, share one prepared system and differ only by dotted paths. Arrays are written
    in full in the key of a structure, so two arrays that differ never share one.

    Args:
        task:
            The task.

        prepared:
            The prepared systems of the running experiment by structure, filled as tasks prepare them.

    Returns:
        trajectory:
            The trajectory of the run.
    """
    values = {**task.row, **(task.scenario.overrides or {})}
    arguments = {name: value for name, value in values.items() if '.' not in name}
    paths = {name: value for name, value in values.items() if '.' in name}
    source = task.scenario.system if task.scenario.system is not None else task.source
    seed = None if 'random_state' in arguments else task.random_state
    system = build_system(source, arguments, seed)
    with np.printoptions(threshold=sys.maxsize):
        key = (id(source), repr(sorted(arguments.items())), seed if takes_seed(system) else None)
    if key not in prepared:
        prepared[key] = system.prepare()
    system = prepared[key]
    initial_state, schedule = None, None
    if paths or task.scenario.schedule:
        problem = get_problem(system)
        states, parameters = _split_paths(problem, paths, system.initial_state_)
        functions = _schedule(problem, task.scenario, parameters)
        initial_state = {**(system.initial_state_ or {}), **states} if states else None
        schedule = {**(system.schedule or {}), **functions} if functions else None
    return simulate_system(
        system,
        task.until,
        dt=task.dt,
        random_state=seed,
        initial_state=initial_state,
        schedule=schedule,
    )


def _run_task(task: _Task, prepared: Prepared) -> dict[str, Any]:
    """Return the scores of one task by name.

    Args:
        task:
            The task.

        prepared:
            The prepared systems of the running experiment by structure, filled as tasks prepare them.

    Returns:
        scores:
            The scores of the run by name.
    """
    return _get_scores(_simulate_task(task, prepared), task.scoring)


def _run_experiment(
    source: object,
    rows: Sequence[Row],
    scenarios: Sequence[_Scenario],
    replicates: int,
    *,
    scoring: Scoring | None,
    until: float | None,
    dt: float | None,
    random_state: int | np.random.Generator | None,
    executor: str | Executor,
) -> dict[str, Any]:
    """Return the scores of a system run once per row, scenario, and replicate.

    Every replicate has one seed, spawned from `random_state` in a fixed order, so the results do not depend on the
    executor, and every row and scenario of a replicate shares it, so they differ only through their values. The seed
    becomes the parameter `random_state` of a system that takes one. The prepared systems live for this call alone:
    serial and thread runs share them, and every worker process prepares its own.

    Args:
        source:
            The system, or the factory of systems.

        rows:
            The values of every row, by parameter name or dotted path.

        scenarios:
            The scenarios.

        replicates:
            The number of runs per row and scenario.

        scoring:
            The scorers by name, or `None` for the last value of every observable or state.

        until:
            The end time of every run, or `None` for the tuned one.

        dt:
            The time between frames, or `None` for the tuned one.

        random_state:
            The seed or the generator of the seeds of the replicates.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor.

    Returns:
        result:
            A dict of one entry per run in every value: `params`, the rows, `param_<name>` per name of the rows,
            `scenario`, `replicate`, `random_state`, the seed of the run, and `score_<name>` per scorer.

    Raises:
        ValidationError:
            The number of replicates is not a positive integer, the scoring is not valid, or the executor is unknown.

        ExperimentError:
            The worker processes stop before finishing their tasks.
    """
    system = _check_source(source)
    _check_count('replicates', replicates)
    check_executor(executor)
    scorers = _check_scoring(scoring)
    seeds = get_seeds(random_state, replicates)
    runs = [(row, scenario, replicate) for row in rows for scenario in scenarios for replicate in range(replicates)]
    tasks = [
        _Task(system, dict(row), scenario, seeds[replicate], until, dt, scorers) for row, scenario, replicate in runs
    ]
    scores = map_calls(functools.partial(_run_task, prepared={}), tasks, executor)
    result: dict[str, Any] = {'params': [task.row for task in tasks]}
    for name in dict.fromkeys(name for row in rows for name in row):
        result[f'param_{name}'] = _stack([task.row.get(name) for task in tasks])
    result['scenario'] = np.asarray([scenario.name for _, scenario, _ in runs])
    result['replicate'] = np.asarray([replicate for _, _, replicate in runs])
    result['random_state'] = np.asarray([task.random_state for task in tasks], dtype=np.uint64)
    for name in dict.fromkeys(name for score in scores for name in score):
        result[f'score_{name}'] = _stack([score.get(name, np.nan) for score in scores])
    return result
