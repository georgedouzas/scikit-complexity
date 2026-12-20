"""Rank the inputs of a system by their effect on an output."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data, Horizon
from ..errors import ValidationError
from ..extras import load_extra
from ..types import Array
from ._designs import _get_sensitivity_rows
from ._runs import _check_count, _check_scorer, _check_source, _run_experiment, _Scenario
from ._utils import _check_experiment, get_method_params, set_verbosity
from .types import Bounds, Scorer, SystemSource

METHOD_PARAMS: dict[str, dict[str, object]] = {
    'oat': {},
    'morris': {'n_trajectories': 10},
    'sobol': {'n_samples': 1024},
}


@dataclass(frozen=True)
class SensitivityResult:
    """A result of `sensitivity`, the effect of each input on a scalar output.

    It holds the inputs and the output of every run, the effects the method measures, and the inputs ranked from the
    most to the least influential, such as `'growth.K'` first when the capacity sets the final size. It ranks the rates
    of an epidemic by their effect on its peak, the inputs of a climate model by their effect on warming, and the costs
    of a supply chain by their effect on profit.

    Read more in the user guide, under Run experiments.

    Args:
        names:
            The inputs, names `set_params` takes or dotted paths.

        inputs:
            The values of the inputs of every run, one column per input.

        outputs:
            The output of every run.

        ranking:
            The inputs from the most to the least influential, by `effects`, `mu_star`, or `total_order`.

        effects:
            The one-at-a-time effect of every input, for `'oat'`.

        mu_star:
            The mean absolute elementary effect of every input, for `'morris'`.

        mu_star_conf:
            The confidence interval of `mu_star`, for `'morris'`.

        sigma:
            The standard deviation of the elementary effects of every input, for `'morris'`.

        first_order:
            The first-order Sobol index of every input, for `'sobol'`.

        first_order_conf:
            The confidence interval of `first_order`, for `'sobol'`.

        total_order:
            The total Sobol index of every input, for `'sobol'`.

        total_order_conf:
            The confidence interval of `total_order`, for `'sobol'`.

    See Also:
        sensitivity: Returns this result.

    Examples:
        >>> from skcomplex.core.experiments import sensitivity
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> bounds = {'growth.r': (0.1, 1.0), 'growth.K': (50, 150)}
        >>> sensitivity(system, bounds, scoring='population.x', method='oat', horizon=20).ranking[0]
        'growth.K'
    """

    names: list[str]
    inputs: Array
    outputs: Array
    ranking: list[str]
    effects: dict[str, float] | None = None
    mu_star: dict[str, float] | None = None
    mu_star_conf: dict[str, float] | None = None
    sigma: dict[str, float] | None = None
    first_order: dict[str, float] | None = None
    first_order_conf: dict[str, float] | None = None
    total_order: dict[str, float] | None = None
    total_order_conf: dict[str, float] | None = None


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags(), extras=frozenset({'inference'})))
def sensitivity(
    system: SystemSource,
    bounds: Bounds,
    *,
    scoring: Scorer,
    method: str = 'sobol',
    method_params: Mapping[str, object] | None = None,
    horizon: Horizon | None = None,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> SensitivityResult:
    """Return the sensitivity of a score of a system to its inputs, with SALib.

    It varies the inputs within `bounds`, runs the system once per row of the design of the method, as `sweep` does, and
    measures how much each input moves the score of every run. One at a time moves each input alone, Morris averages
    many such moves, and Sobol splits the variance of the output among the inputs. It ranks the rates of an epidemic by
    their effect on its peak, the inputs of a climate model by their effect on warming, and the costs of a supply chain
    by their effect on profit.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The system, whose clones take parameters through `set_params`, or a factory of systems, such as a
            system class, which takes them as keyword arguments.

        bounds:
            A pair `(low, high)` per input, a name `set_params` takes or a dotted path of a state or a parameter of a
            component.

        scoring:
            The scorer of every run, as `scoring` of `validation_curve`: the path of a state or an observable, whose
            last value it gives, or a function of a trajectory that returns a number.

        method:
            `'oat'` moves every input from its lower to its upper bound with the others at their midpoints.
            `'morris'` runs Morris trajectories on four levels and gives the elementary effects. `'sobol'` runs the
            sample of Saltelli and gives the first-order and total Sobol indices.

        method_params:
            The settings of the method, or `None` for its defaults: `n_trajectories`, the number of Morris
            trajectories, 10 by default, and `n_samples`, the number of base points of Saltelli's sample, 1024 by
            default and best a power of 2.

        horizon:
            The end time or the frame times of every run, routed to `simulate`.

        data:
            The history routed to `prepare` of every run, such as start values or drivers, or `None` for none.

        random_state:
            The seed or the generator of the design, of the runs, and of the bootstrap confidence intervals.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The inputs of every run, the outputs, the indices of the method, and the ranking of the inputs.

    Raises:
        MissingExtraError:
            The method is `'morris'` or `'sobol'` and the extra `inference` is not installed.

        ValidationError:
            The method or a setting of it is unknown, the scorer is neither a path nor a function of numbers, a bound
            is not a pair, or an input is no parameter of the system and no state or parameter of a component.

    See Also:
        sweep: Runs a system over values of its parameters.

    Examples:
        >>> from skcomplex.core.experiments import sensitivity
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> bounds = {'growth.r': (0.1, 1.0), 'growth.K': (50, 150)}
        >>> result = sensitivity(system, bounds, scoring='population.x', method='oat', horizon=20)
        >>> result.ranking[0]
        'growth.K'
    """
    with set_verbosity(verbose):
        _check_experiment(sensitivity, _check_source(system))
        settings = get_method_params('sensitivity', method, method_params, METHOD_PARAMS)
        for name, count in settings.items():
            _check_count(name, count)
        rows = _get_sensitivity_rows(bounds, method, next(iter(settings.values()), 0), random_state)
        result = _run_experiment(
            system,
            rows,
            [_Scenario()],
            1,
            scoring={'score': _check_scorer('score', scoring)},
            horizon=horizon,
            data=data,
            random_state=random_state,
            executor=executor,
        )
        names = list(bounds)
        inputs = np.asarray([[row[name] for name in names] for row in rows], dtype=float)
        outputs = np.asarray(result['score_score'], dtype=float)
        if outputs.ndim != 1:
            error_msg = f'The scorer of sensitivity gives one number per run, not values of shape {outputs.shape[1:]}.'
            raise ValidationError(error_msg)
        problem = {'num_vars': len(names), 'names': names}
        if method == 'oat':
            effects = dict(zip(names, map(float, outputs[1::2] - outputs[0::2]), strict=True))
            return SensitivityResult(names, inputs, outputs, _rank(names, effects), effects=effects)
        if method == 'morris':
            morris = load_extra('SALib.analyze.morris', 'inference', 'sensitivity')
            indices = morris.analyze(problem, inputs, outputs, seed=random_state)
            mu_star = _by_name(names, indices['mu_star'])
            return SensitivityResult(
                names,
                inputs,
                outputs,
                _rank(names, mu_star),
                mu_star=mu_star,
                mu_star_conf=_by_name(names, indices['mu_star_conf']),
                sigma=_by_name(names, indices['sigma']),
            )
        sobol = load_extra('SALib.analyze.sobol', 'inference', 'sensitivity')
        indices = sobol.analyze(problem, outputs, calc_second_order=False, seed=random_state)
        total_order = _by_name(names, indices['ST'])
        return SensitivityResult(
            names,
            inputs,
            outputs,
            _rank(names, total_order),
            first_order=_by_name(names, indices['S1']),
            first_order_conf=_by_name(names, indices['S1_conf']),
            total_order=total_order,
            total_order_conf=_by_name(names, indices['ST_conf']),
        )


def _by_name(names: list[str], values: Array) -> dict[str, float]:
    """Return the values of the inputs by name."""
    return dict(zip(names, map(float, values), strict=True))


def _rank(names: list[str], values: dict[str, float]) -> list[str]:
    """Return the inputs from the largest to the smallest absolute value."""
    return sorted(names, key=lambda name: -abs(values[name]))
