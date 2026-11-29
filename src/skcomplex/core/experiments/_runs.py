"""Run a system over rows of values, scenarios, and replicates, one stream per run."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import sys
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, fields, is_dataclass

import numpy as np
import numpy.typing as npt

from ..components import ObservableSpec
from ..engine.problems import BaseProblemSpec
from ..engine.problems._composite_system import _CompositeSystem
from ..engine.runtime import Trajectory, compile_problem, run_problem
from ..engine.solvers import BaseSolver
from ..enums import ExecutorKind
from ..errors import ExperimentError, ValidationError
from ..systems import BaseSystem
from ._results import ExperimentResult, _RunResult
from ._utils import build_system, get_problem
from .types import AnySystem, Output, Row, SystemSource

TIME_TOLERANCE = 1e-12
SCENARIO_SETTINGS = ('overrides', 'schedule', 'system')


type Problems = MutableMapping[Hashable, tuple[BaseProblemSpec, BaseSolver] | BaseSystem]


@dataclass(frozen=True)
class _Scenario:
    """A named variant of a system, built by `compare_scenarios`.

    `overrides` maps a name `set_params` takes, or a dotted path, to its value before the run, `schedule` holds the
    changes `(time, dotted parameter path, value)` during the run, and `system` replaces the system, or is `None`.
    """

    name: str = 'baseline'
    overrides: Mapping[str, object] | None = None
    schedule: Sequence[tuple[float, str, object]] = ()
    system: AnySystem | None = None


@dataclass(frozen=True)
class _Task:
    """One run of an experiment, sent as it is to a worker process.

    Args:
        index:
            The position of the run in the experiment.

        source:
            The system, or the factory of systems.

        row:
            The values of the run, by model parameter or dotted path.

        scenario:
            The scenario.

        replicate:
            The replicate number.

        seed:
            The random stream of the run.

        until:
            The end time of the run, or `None` for the tuned end time of the system.

        dt:
            The time between frames, or `None` for the tuned one.

        solver:
            The solver, or `None` for the tuned one.

        outputs:
            The outputs to keep, or `None` for every observable or state.

        warmup:
            The simulated time before which kept series are discarded.

        observables:
            The observables of the run, or none for the tuned ones.

        analyses:
            The analyses of the run, functions of its trajectory, by their column prefix.
    """

    index: int
    source: SystemSource
    row: Row
    scenario: _Scenario
    replicate: int
    seed: np.random.SeedSequence
    until: float | None
    dt: float | None
    solver: BaseSolver | None
    outputs: Sequence[Output] | None
    warmup: float
    observables: Sequence[ObservableSpec]
    analyses: tuple[tuple[str, Callable[[Trajectory], object]], ...]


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
    if isinstance(source, BaseSystem | _CompositeSystem) or callable(source):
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


def _map_calls[Argument, Value](
    function: Callable[[Argument], Value],
    arguments: Sequence[Argument],
    executor: str | Executor,
) -> list[Value]:
    """Return the values of a function at every argument, run on an executor.

    Experiments that repeat whole fits, such as refits on noisy copies of data, run them with it.

    Args:
        function:
            The function of one argument, a module function or a partial of one for processes.

        arguments:
            The arguments, one per call.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor.

    Returns:
        values:
            The value of every call, in the order of the arguments.

    Raises:
        ValidationError:
            The executor is unknown.
    """
    if isinstance(executor, str) and executor not in ExecutorKind:
        error_msg = f"executor = {executor!r} must be 'serial', 'thread', 'process', or an executor."
        raise ValidationError(error_msg)
    if executor == 'serial':
        return [function(argument) for argument in arguments]
    if isinstance(executor, Executor):
        return list(executor.map(function, arguments))
    pool = ThreadPoolExecutor() if executor == 'thread' else ProcessPoolExecutor()
    try:
        return list(pool.map(function, arguments))
    finally:
        pool.shutdown()


def _name_analyses(
    analyses: Sequence[Callable[[Trajectory], object]] | None,
) -> tuple[tuple[str, Callable[[Trajectory], object]], ...]:
    """Return every analysis with its column prefix.

    The prefix is the name of its function, numbered when the function repeats.

    Args:
        analyses:
            The analyses, functions of a trajectory or bound analyses, or `None`.

    Returns:
        named:
            The pairs of prefix and analysis.

    Raises:
        ValidationError:
            An analysis is not callable.
    """
    for analysis in analyses or ():
        if not callable(analysis):
            error_msg = f'An analysis of an experiment is a function of a trajectory, not {analysis!r}.'
            raise ValidationError(error_msg)
    functions = [getattr(analysis, 'func', analysis) for analysis in analyses or ()]
    names = [getattr(function, '__name__', 'analysis') for function in functions]
    counts, seen = Counter(names), Counter[str]()
    prefixes = []
    for name in names:
        seen[name] += 1
        prefixes.append(f'{name}-{seen[name]}' if counts[name] > 1 else name)
    return tuple(zip(prefixes, analyses or (), strict=True))


def _split_paths(problem: BaseProblemSpec, paths: Mapping[str, object]) -> tuple[Row, Row]:
    """Return the values of dotted paths split into initial states and parameters.

    They are checked against their domains.

    Args:
        problem:
            The compiled problem of the system.

        paths:
            The values by dotted path.

    Returns:
        states:
            The initial values by dotted state path.

        parameters:
            The values by dotted parameter path.

    Raises:
        ValidationError:
            A path is neither a state nor a parameter, or a value is not in its domain.
    """
    states: Row = {}
    parameters: Row = {}
    for name, value in paths.items():
        layout, kept = (problem.states, states) if problem.states.has(name) else (problem.parameters, parameters)
        if not layout.has(name):
            names = ', '.join([*problem.states.names, *problem.parameters.names])
            error_msg = f'{name} is neither a state nor a parameter of the system. Available paths are: {names}.'
            raise ValidationError(error_msg)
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
    problem: BaseProblemSpec,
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


def _read_outputs(
    trajectory: Trajectory,
    outputs: Sequence[Output] | None,
    keep: npt.NDArray[np.bool_],
) -> tuple[dict[str, npt.NDArray[np.generic]], dict[str, object]]:
    """Return the kept series and the scalar outputs of a run.

    Args:
        trajectory:
            The trajectory of the run.

        outputs:
            The state and observable paths and the functions of a trajectory to keep, or `None` for every observable,
            or every state when the system declares none.

        keep:
            Whether every frame is kept, after the warmup.

    Returns:
        series:
            The kept series by path.

        scalars:
            The last value of every scalar series and the values of the functions, by name.
    """
    if outputs is None:
        problem = trajectory.problem
        outputs = [
            f'{scope}/{observable.label}' if scope else observable.label for scope, observable in problem.observables
        ] or list(problem.states.names)
    series, scalars = {}, {}
    for output in outputs:
        if callable(output):
            name, value = getattr(output, '__name__', 'output'), output(trajectory)
            if isinstance(value, Mapping):
                scalars.update({f'{name}.{key}': item for key, item in value.items()})
            else:
                scalars[name] = value
            continue
        array = np.asarray(trajectory.get_values(output))
        series[output] = array[keep]
        if array.ndim == 1 and array.size:
            scalars[output] = array[-1]
    return series, scalars


def _get_structure(task: _Task, arguments: Mapping[str, object]) -> tuple[int, str]:
    """Return the key of the structure of the system of a task.

    The key holds its source or scenario system, and the parameters set on its clone. Runs that share the key differ
    only by dotted paths of initial states and parameters, and by seeds, so they share one prepared system. Arrays are
    written in full, so two arrays that differ never share a key.

    Args:
        task:
            The task.

        arguments:
            The parameters of the task by name.

    Returns:
        key:
            The identity of the source or the scenario system, and the parameters written out.
    """
    source = task.scenario.system if task.scenario.system is not None else task.source
    with np.printoptions(threshold=sys.maxsize):
        return id(source), repr(sorted(arguments.items()))


def _simulate_prepared(
    task: _Task,
    system: BaseSystem,
    paths: Mapping[str, object],
    store: Problems,
    key: Hashable,
) -> Trajectory:
    """Return the trajectory of a task whose system has `prepare` and `simulate`.

    The copy of the system is prepared once per structure with the observables of the task, and every run of the
    structure simulates the prepared copy with its own initial states, dotted parameters, and seed.

    Args:
        task:
            The task.

        system:
            The copy of the system with the parameters of the task.

        paths:
            The values of the task by dotted path.

        store:
            The prepared systems of the running experiment by structure.

        key:
            The structure of the task.

    Returns:
        trajectory:
            The trajectory of the run.
    """
    prepared = store.get(key)
    if not isinstance(prepared, BaseSystem):
        prepared = system.prepare(task.observables or None)
        store[key] = prepared
    initial_state, schedule = None, None
    if paths or task.scenario.schedule:
        problem = get_problem(prepared)
        states, parameters = _split_paths(problem, paths)
        functions = _schedule(problem, task.scenario, parameters)
        initial_state = {**(prepared.initial_state or {}), **states} if states else None
        schedule = {**(prepared.schedule or {}), **functions} if functions else None
    return prepared.simulate(
        task.until,
        dt=task.dt,
        initial_state=initial_state,
        schedule=schedule,
        random_state=np.random.default_rng(task.seed),
    )


def _simulate_composite(
    task: _Task,
    system: _CompositeSystem,
    paths: Mapping[str, object],
    store: Problems,
    key: Hashable,
) -> Trajectory:
    """Return the trajectory of a task whose system runs through `simulate`.

    The system is compiled once per structure, unless it brings its own compiler, which compiles every run.

    Args:
        task:
            The task.

        system:
            The system with the parameters of the task.

        paths:
            The values of the task by dotted path.

        store:
            The compiled problems of the running experiment by structure.

        key:
            The structure of the task.

    Returns:
        trajectory:
            The trajectory of the run.
    """
    settings = system.get_run_settings()
    found = store.get(key)
    compiled = found if isinstance(found, tuple) else None
    if compiled is None:
        compiled = compile_problem(system, solver=task.solver, observables=task.observables)
        store[key] = compiled
    initial_state, schedule = None, None
    if paths or task.scenario.schedule:
        problem = compiled[0] if compiled is not None else get_problem(system)
        states, parameters = _split_paths(problem, paths)
        functions = _schedule(problem, task.scenario, parameters)
        initial_state = {**(settings['initial_state'] or {}), **states} if states else None
        schedule = {**(settings['schedule'] or {}), **functions} if functions else None
    return run_problem(
        system,
        compiled,
        until=task.until,
        dt=task.dt,
        solver=task.solver,
        observables=task.observables,
        initial_state=initial_state,
        schedule=schedule,
        random_state=np.random.default_rng(task.seed),
    )


def _simulate_task(task: _Task, problems: Problems | None) -> Trajectory:
    """Return the trajectory of one task.

    Names without a dot are parameters, set on a clone of the system with `set_params` or passed to the factory, such
    as the model parameter `r` or the nested name `growth__r`. Dotted paths of states replace initial values, and dotted
    paths of parameters keep their value for the whole run. The runs of one structure, the source and the parameters,
    share one prepared system and differ only by dotted paths and seeds.

    Args:
        task:
            The task.

        problems:
            The prepared systems and compiled problems of the running experiment by structure, or `None` to prepare
            for this run alone.

    Returns:
        trajectory:
            The trajectory of the run.
    """
    values = {**task.row, **(task.scenario.overrides or {})}
    arguments = {name: value for name, value in values.items() if '.' not in name}
    paths = {name: value for name, value in values.items() if '.' in name}
    store: Problems = {} if problems is None else problems
    source = task.scenario.system if task.scenario.system is not None else task.source
    system = build_system(source, arguments, task.solver)
    key = _get_structure(task, arguments)
    if isinstance(system, BaseSystem):
        return _simulate_prepared(task, system, paths, store, key)
    return _simulate_composite(task, system, paths, store, key)


def _run_task(task: _Task, problems: Problems | None = None) -> _RunResult:
    """Run one task and keep its outputs.

    It keeps its series and scalar outputs, and runs its analyses on its trajectory.

    Args:
        task:
            The task.

        problems:
            The prepared systems and compiled problems of the running experiment by structure, filled as tasks prepare
            them, or `None` to prepare for this run alone.

    Returns:
        result:
            The result of the run.

    Raises:
        ExperimentError:
            An analysis returns no result of an analysis.
    """
    trajectory = _simulate_task(task, problems)
    keep = trajectory.times >= task.warmup - TIME_TOLERANCE
    series, scalars = _read_outputs(trajectory, task.outputs, keep)
    for prefix, analysis in task.analyses:
        result = analysis(trajectory)
        if not is_dataclass(result):
            error_msg = f'The analysis {prefix} returned {type(result).__name__}, not the result of an analysis.'
            raise ExperimentError(error_msg)
        for field in fields(result):
            value = getattr(result, field.name)
            if value is not None:
                scalars[f'{prefix}.{field.name}'] = value
    return _RunResult(
        index=task.index,
        row=dict(task.row),
        scenario=task.scenario.name,
        replicate=task.replicate,
        seed=int(task.seed.spawn_key[-1]) if task.seed.spawn_key else 0,
        times=trajectory.times[keep],
        series=series,
        scalars=scalars,
    )


def _get_system_seed(seed: np.random.SeedSequence) -> int:
    """Return the seed of what a system draws when prepared, spawned from a run stream.

    The stream itself stays unchanged.
    """
    child = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, 0))
    return int(child.generate_state(1)[0])


def _run_experiment(
    source: object,
    rows: Sequence[Row],
    scenarios: Sequence[_Scenario],
    replicates: int,
    *,
    analyses: Sequence[Callable[[Trajectory], object]] | None,
    until: float | None,
    dt: float | None,
    solver: BaseSolver | None,
    outputs: Sequence[Output] | None,
    warmup: float,
    observables: Sequence[ObservableSpec],
    random_state: int | None,
    executor: str | Executor,
    reseeded: bool = False,
) -> ExperimentResult:
    """Run a system once per row, scenario, and replicate.

    There is one random stream per row and replicate. The streams are spawned from `random_state` in a fixed order, so
    the results do not depend on the executor, and every scenario of a row and replicate shares its stream. The compiled
    problems live for this call alone: serial and thread runs share them, and every worker process compiles its own.

    Args:
        source:
            The system, or the factory of systems.

        rows:
            The values of every row, by parameter name or dotted path.

        scenarios:
            The scenarios.

        replicates:
            The number of runs per row and scenario.

        analyses:
            The analyses of every run, or `None`.

        until:
            The end time of every run, or `None` for the tuned one.

        dt:
            The time between frames, or `None` for the tuned one.

        solver:
            The solver, or `None` for the tuned one.

        outputs:
            The outputs to keep, or `None` for every observable or state.

        warmup:
            The simulated time before which kept series are discarded.

        observables:
            The observables of every run, or none for the tuned ones.

        random_state:
            The seed of the random streams.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor.

        reseeded:
            Whether every row and replicate also sets the parameter `random_state` of the system, which seeds what it
            draws when prepared, to a seed spawned from its stream.

    Returns:
        result:
            The results of every run.

    Raises:
        ValidationError:
            The number of replicates is not a positive integer, or the executor is unknown.

        ExperimentError:
            The worker processes stop before finishing their tasks.
    """
    system = _check_source(source)
    _check_count('replicates', replicates)
    if isinstance(executor, str) and executor not in ExecutorKind:
        error_msg = f"executor = {executor!r} must be 'serial', 'thread', 'process', or an executor."
        raise ValidationError(error_msg)
    named = _name_analyses(analyses)
    seeds = np.random.SeedSequence(random_state).spawn(len(rows) * replicates)
    tasks: list[_Task] = []
    for row_index, row in enumerate(rows):
        for scenario in scenarios:
            for replicate in range(replicates):
                seed = seeds[row_index * replicates + replicate]
                values = {**row, 'random_state': _get_system_seed(seed)} if reseeded else dict(row)
                task = _Task(
                    len(tasks),
                    system,
                    values,
                    scenario,
                    replicate,
                    seed,
                    until,
                    dt,
                    solver,
                    outputs,
                    warmup,
                    tuple(observables),
                    named,
                )
                tasks.append(task)
    problems: Problems = {}
    if executor == 'serial':
        return ExperimentResult(tuple(_run_task(task, problems) for task in tasks))
    if isinstance(executor, Executor):
        pool = executor
    else:
        pool = ThreadPoolExecutor() if executor == 'thread' else ProcessPoolExecutor()
    try:
        results = tuple(pool.map(functools.partial(_run_task, problems=problems), tasks))
    except BrokenProcessPool as error:
        error_msg = (
            'The worker processes of the experiment stopped before finishing their tasks. On macOS and Windows every '
            'worker imports the main script again, so a script that runs an experiment on processes must guard it '
            "with `if __name__ == '__main__':`. Use executor='thread' or executor='serial' to run without processes."
        )
        raise ExperimentError(error_msg) from error
    finally:
        if isinstance(executor, str):
            pool.shutdown()
    return ExperimentResult(results)
