"""Run a system over values of its parameters and initial states."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data, Horizon
from ._designs import _get_rows
from ._runs import _run_experiment, _Scenario
from ._utils import _check_experiment, set_verbosity
from .types import Bounds, Scoring, SystemSource


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags()))
def sweep(
    system: SystemSource,
    parameters: Bounds | Sequence[Mapping[str, object]],
    *,
    design: str = 'grid',
    n: int = 64,
    replicates: int = 1,
    scoring: Scoring | None = None,
    horizon: Horizon | None = None,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> dict[str, Any]:
    """Return the runs of a system over rows of values.

    It runs a copy of the system for every row of values, as `validation_curve` of scikit-learn does, such as
    `sweep(system, {'r': [0.5, 1.0]})` for two growth rates. A name without a dot, such as `r` or the nested
    `growth__r`, is set with `set_params` and the copy is prepared again, and a dotted path, such as `population.x`,
    sets a value of a component on one prepared copy. The rows come from a grid or a random design, and the system
    passed in is left unchanged. It maps the change of state of a magnet over temperature, the final size of an epidemic
    over its rate of infection, and the clusters of opinions over the confidence of the voters.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system, whose clones take parameters through `set_params`, or a factory of systems, such as a
            system class, which takes them as keyword arguments.

        parameters:
            What the design reads by name, or the rows to run.

        design:
            The design of the rows. `'grid'` runs every combination of a sequence of values per name, the last name
            varying fastest. `'random'` draws `n` samples, uniform within a pair `(low, high)` or from a SciPy
            distribution. `'latin_hypercube'` draws `n` samples with one in every stratum of every name. `'sobol'`
            takes `n` points of a scrambled Sobol sequence, best with `n` a power of 2. A sequence of rows, each a
            mapping from name to value, runs as it is.

        n:
            The number of rows of a sampled design.

        replicates:
            The number of runs per row, each with its own seed.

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
            The seed or the generator of the design and of the seeds of the replicates. Every row of a replicate runs
            with its seed, which becomes the parameter `random_state` of a system that takes one, so the rows differ
            only through their values.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor, in the role of `n_jobs`.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            A dict with one entry per run in every value, as `cross_validate` returns: `params`, the rows,
            `param_<name>` per name of the rows, `scenario`, `replicate`, `random_state`, the seed of the run, and
            `score_<name>` per scorer. `pandas.DataFrame(result)` reads it as a table when every score is a number.

    Raises:
        ValidationError:
            The design is unknown, the values do not fit it, a name is no parameter of the system and no state or
            parameter of a component, or a setting is not valid.

        ExperimentError:
            The system is a name, or the worker processes stop before finishing.

    See Also:
        ensemble: Runs a system many times with independent random streams.
        sensitivity: Ranks the inputs of a system by their effect on an output.

    Examples:
        >>> from skcomplex.core.experiments import sweep
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> result = sweep(system, {'growth__r': [0.5, 1.0]}, horizon=5, scoring={'size': 'population.x'})
        >>> result['param_growth__r'].tolist(), bool(result['score_size'][1] > result['score_size'][0])
        ([0.5, 1.0], True)
    """
    with set_verbosity(verbose):
        _check_experiment(sweep, system)
        rows = _get_rows(parameters, design, n, random_state)
        return _run_experiment(
            system,
            rows,
            [_Scenario()],
            replicates,
            scoring=scoring,
            horizon=horizon,
            data=data,
            random_state=random_state,
            executor=executor,
        )
