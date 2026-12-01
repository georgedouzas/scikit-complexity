"""Share the small helpers of the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from .._tags import ExperimentTags, SystemTags, Tags, check_compatible, get_tags
from ..engine.problems import BaseProblem
from ..engine.runtime import TrajectoryResult
from ..engine.solvers import BaseSolver
from ..enums import ExecutorKind
from ..errors import ExperimentError, ValidationError
from ..systems import BaseSystem
from .types import SystemSource


def build_system(
    source: SystemSource,
    arguments: Mapping[str, object],
    random_state: int | None = None,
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
            The seed of the copy, or `None` to keep the seed of the system.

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
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> build_system(LogisticGrowthSystem(), {'r': 0.3}).r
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
        >>> from skcomplex.systems.biology.epidemiology import SIRSystem
        >>> takes_seed(SIRSystem())
        True
    """
    return 'random_state' in system.get_params(deep=False)


def get_seeds(random_state: int | None, n: int) -> list[int]:
    """Return the seeds of the runs of an experiment.

    They are spawned from `np.random.SeedSequence(random_state)` in a fixed order, so the runs are independent, a seed
    gives the same seeds every time, and they do not depend on the executor. Every experiment seeds its runs, its draws,
    and the libraries it calls with them, for an epidemic, a market, or a magnet alike.

    Read more in the user guide, under Run experiments.

    Args:
        random_state:
            The seed of the experiment, or `None` for fresh entropy.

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
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(random_state).spawn(n)]


def map_calls[Argument, Value](
    function: Callable[[Argument], Value],
    arguments: Sequence[Argument],
    executor: str | Executor,
) -> list[Value]:
    """Return the values of a function at every argument, run on an executor.

    Every experiment runs its runs and fits through it, one after the other, on threads, or on processes, in the role
    of `n_jobs` of scikit-learn. The values keep the order of the arguments, such as the runs of an epidemic over its
    rates of infection.

    Read more in the user guide, under Run experiments.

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

        ExperimentError:
            The worker processes stop before finishing their calls.

    See Also:
        check_executor: Checks the executor first.

    Examples:
        >>> from skcomplex.core.experiments._utils import map_calls
        >>> map_calls(abs, [-1, 2], 'thread')
        [1, 2]
    """
    check_executor(executor)
    if executor == 'serial':
        return [function(argument) for argument in arguments]
    pool = executor if isinstance(executor, Executor) else None
    if pool is None:
        pool = ThreadPoolExecutor() if executor == 'thread' else ProcessPoolExecutor()
    try:
        return list(pool.map(function, arguments))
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
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> get_problem(LogisticGrowthSystem()).backend
        'numpy'
    """
    prepared = system if hasattr(system, 'system_') else system.prepare()
    return prepared.system_._problem


def simulate_system(
    system: BaseSystem,
    until: float | None,
    *,
    dt: float | None = None,
    random_state: int | None = None,
    initial_state: Mapping[str, object] | None = None,
    schedule: Mapping[str, Callable[[float], npt.ArrayLike]] | None = None,
    replay: TrajectoryResult | None = None,
) -> TrajectoryResult:
    """Return one run of a system.

    It prepares the system the first time it runs and reuses it later, then simulates it to `until`, such as five units
    of time of a growing population. The seed of the run is the seed `build_system` gave the system, which a system
    that does not take `random_state` yet receives here. Every experiment runs its systems through it, for an epidemic,
    a market, or a magnet alike.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system.

        until:
            The end time, or `None` for the tuned one.

        dt:
            The time between frames, or `None` for the tuned one.

        random_state:
            The seed of the run, or `None` for the seed of the system.

        initial_state:
            The initial values by dotted state path, or `None` for those of the system.

        schedule:
            The functions of time of parameters by dotted path, or `None` for those of the system.

        replay:
            A trajectory whose recorded draws the run replays, or `None`.

    Returns:
        trajectory:
            The trajectory of the run.

    See Also:
        build_system: Returns the copy of a system with parameters set.

    Examples:
        >>> from skcomplex.core.experiments._utils import simulate_system
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> float(simulate_system(LogisticGrowthSystem(), until=5.0).times[-1])
        5.0
    """
    prepared = system if hasattr(system, 'system_') else system.prepare()
    return prepared._simulate(
        until,
        dt=dt,
        initial_state=initial_state,
        schedule=schedule,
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
    drawn = system.solver.get_tags().solver_tags if isinstance(system.solver, BaseSolver) else None
    if needs.randomness == 'stochastic' and drawn is not None and drawn.draws:
        return
    check_compatible(experiment, Tags('system', system_tags=_get_system_tags(system)))
