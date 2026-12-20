"""Share the small helpers of the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from typing import Any

import numpy as np
import xarray as xr
from sklearn.base import clone

from .._tags import ExperimentTags, SystemTags, Tags, check_compatible, get_tags
from ..engine.problems import BaseProblem
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Data, Horizon
from ..enums import ExecutorKind
from ..errors import ExperimentError, ValidationError
from ..systems import BaseSystem
from ..types import Array, check_random_state
from .types import Metric, SystemSource

LOGGER = logging.getLogger('skcomplex')
LEVELS = (logging.WARNING, logging.INFO, logging.DEBUG)


def build_system(
    source: SystemSource,
    arguments: Mapping[str, object],
    random_state: int | np.random.Generator | None = None,
) -> BaseSystem:
    """Return a copy of the system of a source with parameters set.

    It clones a system and sets the parameters with `set_params`, as `cross_val_score` clones an estimator, so the
    system of the user never changes, or it calls a factory with them, such as `{'r': 0.3}` for the growth rate of a
    population. A seed becomes the parameter `random_state` of a system that takes one, which seeds what it draws when
    it is built and its runs, unless the parameters set `random_state` themselves. Every experiment builds its runs
    with it, for an epidemic, a market, or a magnet alike.

    Read more in the user guide, under Run experiments.

    Args:
        source:
            The system, or the factory of systems.

        arguments:
            The parameters by name.

        random_state:
            The seed or the generator of the copy, or `None` to keep the seed of the system.

    Returns:
        system:
            The copy of the system with the parameters.

    Raises:
        ValidationError:
            A name is not a parameter of the system.

        ExperimentError:
            The factory returns no system.

    See Also:
        simulate_system: Runs the system it returns.

    Examples:
        >>> from skcomplex.core.experiments._utils import build_system
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> build_system(system, {'growth__r': 0.3}).get_params()['growth__r']
        0.3
    """
    if isinstance(source, BaseSystem):
        unknown = sorted(set(arguments) - set(source.get_params(deep=True)))
        if unknown:
            names = ', '.join(sorted(source.get_params(deep=True)))
            error_msg = (
                f'{", ".join(unknown)} is not a parameter of {type(source).__name__}. Its parameters are {names}, '
                'and dotted paths such as `growth.r` name the states and parameters of its components.'
            )
            raise ValidationError(error_msg)
        system = clone(source).set_params(**arguments)
    else:
        system = source(**arguments)
        if not isinstance(system, BaseSystem):
            error_msg = f'The factory of an experiment returns a system, not {type(system).__name__}.'
            raise ExperimentError(error_msg)
    if random_state is not None and 'random_state' not in arguments and takes_seed(system):
        system.set_params(random_state=random_state)
    return system


def takes_seed(system: BaseSystem) -> bool:
    """Return whether a system takes the parameter `random_state`.

    A system takes it when `set_params` names it, as an epidemic of random contacts does, so an experiment seeds its
    build and its runs through it. A system without it, such as a deterministic population, gets the seed of a run.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system.

    Returns:
        takes:
            Whether `set_params` takes `random_state`.

    See Also:
        build_system: Sets the seed on a system that takes one.

    Examples:
        >>> from skcomplex.core.experiments._utils import takes_seed
        >>> from skcomplex.core.systems import System
        >>> takes_seed(System())
        True
    """
    return 'random_state' in system.get_params(deep=False)


def get_seeds(random_state: int | np.random.Generator | None, n: int) -> list[int]:
    """Return the seeds of the runs of an experiment.

    They are spawned from the generator of the random state in a fixed order, so the runs are independent, a seed
    gives the same seeds every time, and they do not depend on the executor. Every experiment seeds its runs, its draws,
    and the libraries it calls with them, for an epidemic, a market, or a magnet alike.

    Read more in the user guide, under Run experiments.

    Args:
        random_state:
            The seed or the generator of the experiment, or `None` for fresh entropy.

        n:
            The number of seeds.

    Returns:
        seeds:
            The seeds, one per run.

    See Also:
        build_system: Sets a seed on a system.

    Examples:
        >>> from skcomplex.core.experiments._utils import get_seeds
        >>> get_seeds(0, 2) == get_seeds(0, 2)
        True
    """
    children = check_random_state(random_state).spawn(n)
    return [int(child.bit_generator.seed_seq.generate_state(1)[0]) for child in children]


def map_calls[Argument, Value](
    function: Callable[[Argument], Value],
    arguments: Sequence[Argument],
    executor: str | Executor,
    *,
    level: int = logging.INFO,
) -> list[Value]:
    """Return the values of a function at every argument, run on an executor.

    Every experiment runs its runs and fits through it, one after the other, on threads, or on processes, in the role
    of `n_jobs` of scikit-learn. The values keep the order of the arguments, such as the runs of an epidemic over its
    rates of infection, and the `skcomplex` logger counts the calls done out of the total as they finish.

    Read more in the user guide, under Run experiments.

    Args:
        function:
            The function of one argument, a module function or a partial of one for processes.

        arguments:
            The arguments, one per call.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor.

        level:
            The logging level of the count of calls done, such as `logging.DEBUG` for the many small calls of a fit.

    Returns:
        values:
            The value of every call, in the order of the arguments.

    Raises:
        ValidationError:
            The executor is unknown.

        ExperimentError:
            The worker processes stop before finishing their calls.

    See Also:
        check_executor: Checks the executor first.
        set_verbosity: Sets the level of the logger for an experiment.

    Examples:
        >>> from skcomplex.core.experiments._utils import map_calls
        >>> map_calls(abs, [-1, 2], 'thread')
        [1, 2]
    """
    check_executor(executor)
    values: list[Value] = []
    if executor == 'serial':
        for argument in arguments:
            values.append(function(argument))
            LOGGER.log(level, '%d of %d calls done.', len(values), len(arguments))
        return values
    pool = executor if isinstance(executor, Executor) else None
    if pool is None:
        pool = ThreadPoolExecutor() if executor == 'thread' else ProcessPoolExecutor()
    try:
        for value in pool.map(function, arguments):
            values.append(value)
            LOGGER.log(level, '%d of %d calls done.', len(values), len(arguments))
    except BrokenProcessPool as error:
        error_msg = (
            'The worker processes of the experiment stopped before finishing their tasks. On macOS and Windows every '
            'worker imports the main script again, so a script that runs an experiment on processes must guard it '
            "with `if __name__ == '__main__':`. Use executor='thread' or executor='serial' to run without processes."
        )
        raise ExperimentError(error_msg) from error
    finally:
        if not isinstance(executor, Executor):
            pool.shutdown()
    return values


@contextmanager
def set_verbosity(verbose: int) -> Iterator[None]:
    """Set the level of the `skcomplex` logger for an experiment, then restore it.

    It reads `verbose` as the experiments of scikit-learn do: 0 keeps warnings only, 1 shows progress, such as the runs
    of a sweep done out of the total, and 2 or more shows details too. When the logger has no handler, it adds one
    that writes to standard error for the call. Every experiment runs inside it, for an epidemic or a market alike.

    Read more in the user guide, under Run experiments.

    Args:
        verbose:
            The level of the messages, a nonnegative integer.

    Yields:
        nothing:
            Nothing, the logger keeps the level while the block runs.

    Raises:
        ValidationError:
            The level is not a nonnegative integer.

    See Also:
        map_calls: Logs the calls done out of the total.

    Examples:
        >>> import logging
        >>> from skcomplex.core.experiments._utils import set_verbosity
        >>> with set_verbosity(1):
        ...     logging.getLogger('skcomplex').level == logging.INFO
        True
    """
    if isinstance(verbose, bool) or not isinstance(verbose, int | np.integer) or verbose < 0:
        error_msg = f'verbose = {verbose!r} must be a nonnegative integer.'
        raise ValidationError(error_msg)
    level = LOGGER.level
    handler = logging.StreamHandler() if verbose and not LOGGER.handlers else None
    LOGGER.setLevel(LEVELS[min(int(verbose), len(LEVELS) - 1)])
    if handler is not None:
        LOGGER.addHandler(handler)
    try:
        yield
    finally:
        LOGGER.setLevel(level)
        if handler is not None:
            LOGGER.removeHandler(handler)


def check_executor(executor: object) -> None:
    """Raise an error for an executor that is unknown.

    An executor is `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor, such as a pool that runs
    the runs of an epidemic on processes. Experiments check it before they build any run.

    Read more in the user guide, under Run experiments.

    Args:
        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor.

    Raises:
        ValidationError:
            The executor is unknown.

    See Also:
        map_calls: Runs calls on the executor.

    Examples:
        >>> from skcomplex.core.experiments._utils import check_executor
        >>> check_executor('thread') is None
        True
    """
    if not isinstance(executor, Executor) and executor not in ExecutorKind:
        error_msg = f"executor = {executor!r} must be 'serial', 'thread', 'process', or an executor."
        raise ValidationError(error_msg)


def get_method_params(
    experiment: str,
    method: str,
    method_params: Mapping[str, object] | None,
    defaults: Mapping[str, Mapping[str, object]],
) -> dict[str, Any]:
    """Return the settings of a method of an experiment, with its defaults.

    A method takes its settings in `method_params`, as a solver takes those of its method, such as the number of chains
    of MCMC in `calibrate`. Every experiment with methods reads them through it, for an epidemic or a market alike.

    Read more in the user guide, under Run experiments.

    Args:
        experiment:
            The name of the experiment, which the messages name.

        method:
            The method.

        method_params:
            The settings given by name, or `None` for the defaults.

        defaults:
            The default settings of every method by name.

    Returns:
        settings:
            The settings of the method by name.

    Raises:
        ValidationError:
            The method is unknown, or a setting is not one of the method.

    See Also:
        check_executor: Checks the executor of an experiment.

    Examples:
        >>> from skcomplex.core.experiments._utils import get_method_params
        >>> get_method_params('sensitivity', 'sobol', {'n_samples': 64}, {'sobol': {'n_samples': 1024}})
        {'n_samples': 64}
    """
    if method not in defaults:
        error_msg = f'{experiment} has method={method!r}. Use one of {", ".join(map(repr, defaults))}.'
        raise ValidationError(error_msg)
    given = dict(method_params or {})
    unknown = sorted(set(given) - set(defaults[method]))
    if unknown:
        allowed = ', '.join(defaults[method]) or 'none'
        error_msg = (
            f'{experiment} has the setting {", ".join(unknown)} in `method_params`, which the method {method!r} does '
            f'not take. Its settings are {allowed}.'
        )
        raise ValidationError(error_msg)
    return {**defaults[method], **given}


def get_metrics(
    experiment: str,
    scoring: Mapping[str, Metric] | None,
    defaults: Mapping[str, Metric],
) -> Mapping[str, Metric]:
    """Return the metrics of an experiment by name, after checking them.

    A metric is a function of the observed and the predicted values, such as `r2_score` of scikit-learn, and `scoring`
    names every metric, as `scoring` of `cross_validate` does. The experiments that fit a system read them, such as a
    calibration of an epidemic to case counts or the identification of a flow from its series.

    Read more in the user guide, under Calibrate.

    Args:
        experiment:
            The name of the experiment, which the messages name.

        scoring:
            The metrics by name, or `None` for the defaults.

        defaults:
            The default metrics by name.

    Returns:
        metrics:
            The metrics by name.

    Raises:
        ValidationError:
            The scoring is no dict of functions by name.

    See Also:
        get_method_params: Returns the settings of a method of an experiment.

    Examples:
        >>> from sklearn.metrics import r2_score
        >>> from skcomplex.core.experiments._utils import get_metrics
        >>> list(get_metrics('calibrate', None, {'r2': r2_score}))
        ['r2']
    """
    if scoring is None:
        return defaults
    if not isinstance(scoring, Mapping) or not all(
        isinstance(name, str) and callable(metric) for name, metric in scoring.items()
    ):
        error_msg = (
            f'{experiment} has scoring={scoring!r}. It takes a dict of metrics by name, functions of the observed and '
            f'the predicted values such as `sklearn.metrics.r2_score`, or `None` for {", ".join(defaults)}.'
        )
        raise ValidationError(error_msg)
    return scoring


def get_problem(system: BaseSystem) -> BaseProblem:
    """Return the compiled problem of a system.

    It prepares the system when it is not prepared yet and returns the problem `prepare` compiled, whose layouts name
    the states and the parameters, such as the growth rate of a population. Experiments read it to find the values they
    set, for an epidemic, a reaction, or a market alike.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system.

    Returns:
        problem:
            The compiled problem.

    See Also:
        build_system: Returns the copy of a system with parameters set.

    Examples:
        >>> from skcomplex.core.experiments._utils import get_problem
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> get_problem(system).backend
        'numpy'
    """
    prepared = system if hasattr(system, 'system_') else system.prepare()
    return prepared.system_._problem


def prepare_system(system: BaseSystem, data: Data | None) -> BaseSystem:
    """Return a prepared copy of a system with the history of a run.

    The first call prepares the system and compiles it, and every call returns a shallow copy that takes the data
    without compiling again, so the runs of an experiment that vary only start values or drivers share one problem, for
    an epidemic, a market, or a magnet alike.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system.

        data:
            The history of the run, start values, drivers, and observations, or `None` for none.

    Returns:
        prepared:
            The prepared copy of the system with the data.

    See Also:
        simulate_system: Runs the prepared system.

    Examples:
        >>> from skcomplex.core.experiments._utils import prepare_system
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> prepare_system(system, {'population.x': 5.0}).initial_state_
        {'population.x': 5.0}
    """
    prepared = system if hasattr(system, 'system_') else system.prepare()
    copied = copy.copy(prepared)
    copied._set_history(data)
    return copied


def get_compared(system: BaseSystem, dataset: xr.Dataset) -> dict[str, tuple[Array, Array]]:
    """Return the series the data compare with a prepared system, by path.

    The bindings the system resolved when it was prepared with the data name the variables with the role compare, such
    as the observed sizes of a population or the counts of an epidemic, and the series keep the times at which they hold
    values.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system prepared with the data.

        dataset:
            The data, as `as_dataset` returns them.

    Returns:
        series:
            The observed `(times, values)` by path.

    See Also:
        prepare_system: Returns the prepared copy of a system with data.

    Examples:
        >>> from skcomplex.core.experiments._utils import get_compared, prepare_system
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System, as_dataset
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> dataset = as_dataset({'population.x': ([0.0, 1.0], [2.0, 3.0])})
        >>> list(get_compared(prepare_system(system, dataset), dataset))
        ['population.x']
    """
    series = {}
    for name, (target, role) in system.bindings_.items():
        if role != 'compare' or target.startswith('solver/'):
            continue
        times, values = system._get_series(dataset[name])
        kept = np.isfinite(times)
        series[target] = (times[kept], np.asarray(values[kept], dtype=float))
    return series


def simulate_system(
    system: BaseSystem,
    horizon: Horizon | None = None,
    *,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    replay: TrajectoryResult | None = None,
) -> TrajectoryResult:
    """Return one run of a system.

    It prepares the system the first time it runs and reuses it later, then simulates it through the horizon, such as
    five units of time of a growing population. The seed of the run is the seed `build_system` gave the system, which a
    system that does not take `random_state` yet receives here. Every experiment runs its systems through it, for an
    epidemic, a market, or a magnet alike.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system.

        horizon:
            The end time or the frame times.

        data:
            The drivers of the run over the horizon, or `None` for none.

        random_state:
            The seed or the generator of the run, or `None` for the seed of the system.

        replay:
            A trajectory whose recorded draws the run replays, or `None`.

    Returns:
        trajectory:
            The trajectory of the run.

    See Also:
        build_system: Returns the copy of a system with parameters set.

    Examples:
        >>> from skcomplex.core.experiments._utils import simulate_system
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> float(simulate_system(system, 5.0).times[-1])
        5.0
    """
    prepared = system if hasattr(system, 'system_') else system.prepare()
    return prepared._simulate(
        horizon,
        data=data,
        random_state=prepared.random_state if random_state is None else random_state,
        replay=replay,
    )


def _get_system_tags(system: BaseSystem) -> SystemTags:
    """Return the tags of a system, from a prepared copy when its laws are unknown.

    Args:
        system:
            The system.

    Returns:
        tags:
            Its system tags, with the kinds of its laws and its randomness.
    """
    held = system.get_tags().system_tags
    if held is None or held.laws is None or held.randomness is None:
        held = clone(system).prepare().get_tags().system_tags
    return held or SystemTags(laws=None, law_forms=None, randomness=None)


def _check_experiment(experiment: Callable[..., object], source: SystemSource) -> None:
    """Raise an error for a system that does not fit the tags an experiment carries.

    A solver that draws random numbers whatever laws it solves gives randomness to any system. A system that the
    experiment builds from a factory is built with its default arguments.

    Args:
        experiment:
            The experiment function, which carries its tags.

        source:
            The system or the factory of systems.

    Raises:
        TagError:
            The system does not fit, named in the message.
    """
    needs = get_tags(experiment).experiment_tags
    if needs is None or needs == ExperimentTags():
        return
    system = build_system(source, {})
    solver = system._get_chosen_solver()
    drawn = solver.get_tags().solver_tags if solver is not None else None
    if needs.randomness == 'stochastic' and drawn is not None and drawn.draws:
        return
    check_compatible(experiment, Tags('system', system_tags=_get_system_tags(system)))
