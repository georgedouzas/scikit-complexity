"""Run the scenarios of a system with shared seeds."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from concurrent.futures import Executor
from typing import Any

import numpy as np

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data, Horizon
from ..errors import ValidationError
from ._runs import SCENARIO_SETTINGS, _check_source, _run_experiment, _Scenario
from ._utils import _check_experiment, set_verbosity
from .types import Scoring, SystemSource


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags()))
def compare_scenarios(
    system: SystemSource,
    scenarios: Mapping[str, Mapping[str, object]],
    *,
    replicates: int = 1,
    scoring: Scoring | None = None,
    horizon: Horizon | None = None,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> dict[str, Any]:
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
            before the run, with dotted paths of states as start data, `data`, the drivers of the run routed to
            `simulate`, such as `{'harvest.effort': ([0.0, 50.0], [1.0, 0.5])}`, which take their value from the first
            frame at or after their time, and `system`, a system that replaces the one the factory builds, for
            structural changes.

        replicates:
            The number of runs per scenario.

        scoring:
            The scorers of every run by name, as `scoring` of `cross_validate`. A scorer is the path of a state or an
            observable, whose last value it gives, or a function of a trajectory that returns a number or an array,
            such as `{'peak': lambda trajectory: trajectory.get_values('I.x').max()}`. `None` scores the last value of
            every observable, or of every state when the system declares none, by its path.

        horizon:
            The end time or the frame times of every run, routed to `simulate`.

        data:
            The history routed to `prepare` of every run, such as start values or drivers, or `None` for none.

        random_state:
            The seed or the generator of the seeds of the replicates. Every scenario of a replicate runs with its seed,
            which becomes the parameter `random_state` of a system that takes one.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor, in the role of `n_jobs`.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            A dict with one entry per run in every value, as `cross_validate` returns: `params`, `scenario`, the name
            of the scenario of the run, `replicate`, `random_state`, the seed of the run, and `score_<name>` per
            scorer.

    Raises:
        ValidationError:
            No scenario is given, the settings of a scenario are no dict or have an unknown key, or a setting is
            not valid.

        ExperimentError:
            The system is a name, or the worker processes stop before finishing.

    See Also:
        sweep: Runs a system over values of its parameters.

    Examples:
        >>> from skcomplex.experiments import compare_scenarios
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> infection = Interaction('infection', roles={'S': 'S', 'I': 'I'}, params={'beta': 0.001}, laws=lambda s: [
        ...     DynamicLaw(target=s.S.x, rate=-s.beta * s.S.x * s.I.x), DynamicLaw(target=s.I.x,
        ...     rate=s.beta * s.S.x * s.I.x)])
        >>> elements = [Element('S', values={'x': 990.0}), Element('I', values={'x': 10.0})]
        >>> system = System(elements=elements, interactions=[infection])
        >>> scenarios = {'baseline': {}, 'distancing': {'overrides': {'infection__beta': 0.0001}}}
        >>> result = compare_scenarios(system, scenarios, horizon=50, scoring={'infected': 'I.x'})
        >>> result['scenario'].tolist()
        ['baseline', 'distancing']
    """
    with set_verbosity(verbose):
        _check_experiment(compare_scenarios, _check_source(system))
        return _run_experiment(
            system,
            [{}],
            _get_scenarios(scenarios),
            replicates,
            scoring=scoring,
            horizon=horizon,
            data=data,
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
