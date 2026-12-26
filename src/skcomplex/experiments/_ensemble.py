"""Run a system many times with independent seeds."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from concurrent.futures import Executor
from typing import Any

import numpy as np

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data, Horizon
from ._runs import _check_source, _run_experiment, _Scenario
from ._utils import _check_experiment, set_verbosity
from .types import Scoring, SystemSource


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags(randomness='stochastic')))
def ensemble(
    system: SystemSource,
    *,
    replicates: int = 10,
    scoring: Scoring | None = None,
    horizon: Horizon | None = None,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> dict[str, Any]:
    """Return the runs of a system with independent seeds.

    It runs a random system `replicates` times, each with its own seed spawned from `random_state`, so the runs are
    independent and repeatable, and the result holds one entry per run. The seed becomes the param `random_state` of
    the copy of the system, which seeds what it draws when it is built and its run. A system with no randomness and a
    solver that draws nothing gives the same run every time and raises an error. It estimates the spread of the
    outcomes of an epidemic, of a weather forecast, and of the wealth of traders in a market.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system, whose clones take params through `set_params`, or a factory of systems, such as a
            system class, which takes them as keyword arguments.

        replicates:
            The number of runs.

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
            The seed or the generator of the seeds of the runs.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor, in the role of `n_jobs`.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            A dict with one entry per run in every value, as `cross_validate` returns: `params`, `scenario`,
            `replicate`, `random_state`, the seed of the run, and `score_<name>` per scorer.

    Raises:
        ValidationError:
            The number of runs is not a positive integer, or a setting is not valid.

        ExperimentError:
            The system is a name, or the worker processes stop before finishing.

        TagError:
            The system has the randomness `deterministic` and the solver does not draw.

    See Also:
        sweep: Runs a system over values of its params.
        compare_scenarios: Runs named variants of a system with shared seeds.

    Examples:
        >>> from skcomplex.experiments import ensemble
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> death = Interaction('death', roles={'target': 'population'}, constants={'d': 0.1},
        ...     laws=lambda s: [DynamicLaw(
        ...         jumps={'jump': {'frequency': s.d * s.target.x, 'change': {s.target.x: -1}}})])
        >>> system = System(elements=[Element('population', values={'x': 100})], interactions=[death])
        >>> result = ensemble(system, replicates=3, horizon=10, random_state=0)
        >>> result['replicate'].tolist()
        [0, 1, 2]
    """
    with set_verbosity(verbose):
        _check_experiment(ensemble, _check_source(system))
        return _run_experiment(
            system,
            [{}],
            [_Scenario()],
            replicates,
            scoring=scoring,
            horizon=horizon,
            data=data,
            random_state=random_state,
            executor=executor,
        )
