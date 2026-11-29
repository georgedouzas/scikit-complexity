"""Run the scenarios of a system with shared random streams."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

from ..components import ObservableSpec
from ..engine.runtime import Trajectory
from ..engine.solvers import BaseSolver
from ..errors import ValidationError
from ._results import ExperimentResult
from ._runs import SCENARIO_SETTINGS, _run_experiment, _Scenario
from .types import Output, SystemSource


def compare_scenarios(
    system: SystemSource,
    scenarios: Mapping[str, Mapping[str, object]],
    *,
    replicates: int = 1,
    analyses: Sequence[Callable[[Trajectory], object]] | None = None,
    until: float | None = None,
    dt: float | None = None,
    solver: BaseSolver | None = None,
    outputs: Sequence[Output] | None = None,
    warmup: float = 0.0,
    observables: Sequence[ObservableSpec] = (),
    random_state: int | None = None,
    executor: str | Executor = 'serial',
) -> ExperimentResult:
    """Return the runs of every scenario of a system.

    It runs every scenario on a copy of the system, `replicates` times, and every scenario of a replicate draws the
    same random numbers, so the scenarios differ only through what they change. A scenario overrides values before the
    run, changes parameters at given times, or replaces the system. It compares early and late lockdowns of an
    epidemic, paths of emissions of a climate model, and tax policies of an economy.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system, whose clones take parameters through `set_params`, or a factory of systems, such as a
            system class, which takes them as keyword arguments.

        scenarios:
            The scenarios to compare, a dict of the settings of every scenario by name, such as
            `{'baseline': {}, 'distancing': {'overrides': {'beta': 0.0001}}}`. A scenario takes `overrides`, a mapping
            from a name `set_params` takes, such as `beta` or `growth__r`, or a dotted path, to the value it takes
            before the run, `schedule`, the changes during the run as `(time, dotted parameter path, value)`, applied
            from the first frame at or after their time, and `system`, a system that replaces the one the factory
            builds, for structural changes.

        replicates:
            The number of runs per scenario.

        analyses:
            The analyses of every run, functions of a trajectory that return a frozen result, such as analysis
            functions bound with `bind_analysis`, or `None`. Every field of a result that is set becomes the output
            `<function name>.<field>`, numbered `-1`, `-2`, ... when several analyses share a function.

        until:
            The end time of every run, or `None` for the tuned end time of the system.

        dt:
            The time between frames, or `None` for the tuned one.

        solver:
            The solver, or `None` for the tuned one.

        outputs:
            The state and observable paths to keep as series, whose last values are scalar outputs, and functions of
            a trajectory that return a scalar or a mapping of scalars. `None` keeps every observable, or every state
            when the system declares none.

        warmup:
            The simulated time before which kept series are discarded.

        observables:
            The observables of every run, or none for the tuned ones.

        random_state:
            The seed of the random streams, one per row and replicate.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor, in the role of `n_jobs`.

    Returns:
        result:
            The results of every run, one tidy row per run with the name of its scenario.

    Raises:
        ValidationError:
            No scenario is given, the settings of a scenario are no dict or have an unknown key, or a setting is
            not valid.

        ExperimentError:
            The system is a name, or the worker processes stop before finishing.

    See Also:
        sweep: Runs a system over values of its parameters.

    Examples:
        >>> from skcomplex.core.experiments import compare_scenarios
        >>> from skcomplex.systems.biology.epidemiology import SIRSystem
        >>> scenarios = {'baseline': {}, 'distancing': {'overrides': {'beta': 0.0001}}}
        >>> result = compare_scenarios(SIRSystem(), scenarios, until=50, outputs=['I.x'])
        >>> [row['scenario'] for row in result.rows]
        ['baseline', 'distancing']
    """
    return _run_experiment(
        system,
        [{}],
        _get_scenarios(scenarios),
        replicates,
        analyses=analyses,
        until=until,
        dt=dt,
        solver=solver,
        outputs=outputs,
        warmup=warmup,
        observables=observables,
        random_state=random_state,
        executor=executor,
    )


def _get_scenarios(scenarios: Mapping[str, Mapping[str, object]]) -> list[_Scenario]:
    """Return the scenarios from the dict of their settings by name.

    It raises an error for no dict, no scenario, a name that is no string, or settings that are no dict or have an
    unknown key.
    """
    if not isinstance(scenarios, Mapping) or not scenarios:
        error_msg = (
            f"compare_scenarios takes `scenarios`, a nonempty dict of the settings of every scenario by name, such as "
            f"{{'baseline': {{}}}}, not {scenarios!r}."
        )
        raise ValidationError(error_msg)
    built = []
    for name, settings in scenarios.items():
        if not isinstance(name, str) or not isinstance(settings, Mapping):
            error_msg = (
                f'compare_scenarios has the scenario {name!r} in `scenarios` with the settings {settings!r}. Give a '
                'dict of the settings by a name.'
            )
            raise ValidationError(error_msg)
        unknown = [key for key in settings if key not in SCENARIO_SETTINGS]
        if unknown:
            error_msg = (
                f'compare_scenarios has the unknown key {unknown[0]!r} in the scenario {name!r} of `scenarios`. A '
                f'scenario takes {", ".join(SCENARIO_SETTINGS)}.'
            )
            raise ValidationError(error_msg)
        given: dict[str, Any] = dict(settings)
        built.append(_Scenario(name, **given))
    return built
