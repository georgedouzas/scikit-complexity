"""Check the credible intervals of calibration on data simulated from prior draws."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from .._tags import ExperimentTags, Tags, carry_tags
from ..enums import CalibrationMethodKind
from ..errors import ValidationError
from ..types import Array, check_random_state
from ._calibration import LOSSES, CalibrationResult, _check_priors, _get_scalar_states, calibrate
from ._runs import _check_count, _check_source
from ._utils import (
    _check_experiment,
    build_system,
    check_executor,
    get_seeds,
    map_calls,
    set_verbosity,
    simulate_system,
)
from .types import Bounds, SystemSource

POSTERIOR_METHODS = (CalibrationMethodKind.ABC_SMC, CalibrationMethodKind.MCMC, CalibrationMethodKind.VARIATIONAL)


@dataclass(frozen=True)
class CoverageResult:
    """A result of `posterior_coverage`, how often the intervals hold the true values.

    It holds, for every level and parameter, the share of the simulated data sets whose central interval holds the true
    value, such as 0.9 for a level of 0.9 when the intervals are right. It also holds the rank of every true value among
    its samples, which is uniform for a sound method. It checks the intervals of the rates of an epidemic, the constants
    of a reaction, and the parameters of a climate model.

    Read more in the user guide, under Calibrate.

    Args:
        levels:
            The levels of the central credible intervals.

        coverage:
            The share of the data sets whose interval holds the true value, by level and parameter.

        ranks:
            The weighted share of the samples below the true value, one per data set, by parameter.

        truths:
            The true value of every data set, by parameter.

        results:
            The calibration of every data set, each with its fitted system unprepared.

    See Also:
        posterior_coverage: Returns this result.

    Examples:
        >>> from skcomplex.core.experiments import CoverageResult
        >>> CoverageResult((0.9,), {0.9: {'r': 0.85}}, {}, {}, ()).coverage[0.9]['r']
        0.85
    """

    levels: tuple[float, ...]
    coverage: dict[float, dict[str, float]]
    ranks: dict[str, Array]
    truths: dict[str, Array]
    results: tuple[CalibrationResult, ...]


def _interval(values: Array, weights: Array, level: float) -> tuple[float, float]:
    """Return the central interval of a level of weighted samples."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / np.sum(weights)
    tail = (1 - level) / 2
    ordered = values[order]
    low = ordered[min(int(np.searchsorted(cumulative, tail)), ordered.size - 1)]
    high = ordered[min(int(np.searchsorted(cumulative, 1 - tail)), ordered.size - 1)]
    return float(low), float(high)


def _calibrate_truth(
    draw: tuple[dict[str, float], int],
    *,
    source: SystemSource,
    bounds: Bounds,
    times: Array,
    paths: Sequence[str] | None,
    noise: float,
    method: str,
    method_params: Mapping[str, object] | None,
    loss: str,
    verbose: int,
) -> CalibrationResult:
    """Return the calibration of data simulated at one true parameter vector.

    The draw is the true parameter vector and the seed of its data, its noise, and its calibration, whose seeds it
    spawns. The result holds its fitted system unprepared, since a prepared system holds generated code that does not
    cross to the process that collects the results.
    """
    truth, seed = draw
    run_seed, noise_seed, calibration_seed = get_seeds(seed, 3)
    system = build_system(source, truth, run_seed)
    trajectory = simulate_system(system, times, random_state=run_seed)
    names = list(paths) if paths is not None else list(_get_scalar_states(trajectory))
    rng = np.random.default_rng(noise_seed)
    data = {}
    for path in names:
        values = np.interp(times, trajectory.times, np.asarray(trajectory.get_values(path), dtype=float))
        data[path] = (times, values + noise * rng.standard_normal(times.size))
    result = calibrate(
        source,
        data,
        bounds,
        method=method,
        method_params=method_params,
        loss=loss,
        random_state=calibration_seed,
        verbose=verbose,
    )
    return replace(result, system=clone(result.system))


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags(), extras=frozenset({'inference'})))
def posterior_coverage(
    system: SystemSource,
    bounds: Bounds,
    times: npt.ArrayLike,
    *,
    paths: Sequence[str] | None = None,
    method: str = 'mcmc',
    method_params: Mapping[str, object] | None = None,
    loss: str = 'likelihood',
    n: int = 40,
    levels: Sequence[float] = (0.5, 0.9),
    noise: float = 0.0,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> CoverageResult:
    """Return how often the intervals of a sampling calibration hold the true values.

    It draws `n` sets of true parameters from the priors that `bounds` give, simulates noisy data from each, calibrates
    every data set, and counts how often the central interval of every level holds the true value. A sound method covers
    the truth with its 90% interval in 90% of the data sets. It also ranks every true value among its samples, the check
    of Talts et al. (2018). It is run before trusting a calibration of an epidemic, a climate model, or a chemical
    reaction on real data.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system, or a factory of systems.

        bounds:
            A pair `(low, high)` or a SciPy prior per model parameter, as `calibrate` takes them.

        times:
            The times of the simulated data.

        paths:
            The state or observable paths of the data, or `None` for every scalar state.

        method:
            `'abc_smc'`, `'mcmc'`, or `'variational'`.

        method_params:
            The settings of the method of every calibration, as `calibrate` takes them, or `None` for its defaults.

        loss:
            The loss of the method.

        n:
            The number of true parameter vectors.

        levels:
            The levels of the central credible intervals, between 0 and 1.

        noise:
            The standard deviation of the Gaussian noise added to the simulated data.

        random_state:
            The seed or the generator of the true values, and of the seeds of the runs, the noise, and the calibrations.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor that runs the calibrations. MCMC
            and variational calibration run numpyro, whose effect handlers are global, so they do not run on threads.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The coverage by level and parameter, the ranks, the true values, and the calibrations.

    Raises:
        MissingExtraError:
            The extra `inference` is not installed.

        ValidationError:
            The method is not a posterior method, the loss does not fit it, a level is not between 0 and 1, `n` is not
            a positive integer, or the executor is unknown or runs numpyro on threads.

        ExperimentError:
            The system is a name.

    See Also:
        calibrate: Fits the parameters of a system to data.

    Examples:
        >>> from skcomplex.core.experiments import posterior_coverage
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> settings = dict(method='variational', method_params={'n_samples': 100, 'n_steps': 300}, n=3, noise=5.0)
        >>> result = posterior_coverage(system, {'growth__r': (0.5, 1.0)}, list(range(11)), **settings)
        >>> result.ranks['growth__r'].shape
        (3,)
    """
    with set_verbosity(verbose):
        source = _check_source(system)
        _check_experiment(posterior_coverage, source)
        if method not in POSTERIOR_METHODS:
            error_msg = (
                f'Posterior coverage calibrates by a posterior method. Use one of {", ".join(POSTERIOR_METHODS)}.'
            )
            raise ValidationError(error_msg)
        if loss not in LOSSES[method] or loss == 'events':
            allowed = ', '.join(item for item in LOSSES[method] if item != 'events')
            error_msg = f'Posterior coverage with the method {method!r} takes the losses {allowed}.'
            raise ValidationError(error_msg)
        _check_count('n', n)
        checked = tuple(float(level) for level in levels)
        if not checked or any(not 0 < level < 1 for level in checked):
            error_msg = f'The levels of posterior coverage must lie between 0 and 1, not {tuple(levels)!r}.'
            raise ValidationError(error_msg)
        check_executor(executor)
        if (executor == 'thread' or isinstance(executor, ThreadPoolExecutor)) and method != 'abc_smc':
            error_msg = (
                f'The method {method!r} runs numpyro, whose effect handlers are global, so it cannot run on threads. '
                "Use executor='process' or executor='serial'."
            )
            raise ValidationError(error_msg)
        priors = _check_priors(bounds)
        rng = check_random_state(random_state)
        draws = {name: np.asarray(prior.rvs(size=n, random_state=rng), dtype=float) for name, prior in priors.items()}
        truths = [{name: float(values[index]) for name, values in draws.items()} for index in range(n)]
        seeds = get_seeds(random_state, n)
        task = functools.partial(
            _calibrate_truth,
            source=source,
            bounds=bounds,
            times=np.asarray(times, dtype=float),
            paths=paths,
            noise=noise,
            method=method,
            method_params=method_params,
            loss=loss,
            verbose=verbose,
        )
        results = tuple(map_calls(task, list(zip(truths, seeds, strict=True)), executor))
        coverage: dict[float, dict[str, float]] = {level: {} for level in checked}
        ranks: dict[str, Array] = {}
        for name in priors:
            pairs = [((result.samples or {})[name], np.asarray(result.weights)) for result in results]
            values = [truth[name] for truth in truths]
            below = [np.sum(weights[samples < value]) for (samples, weights), value in zip(pairs, values, strict=True)]
            ranks[name] = np.asarray(below) / np.asarray([np.sum(weights) for _, weights in pairs])
            for level in checked:
                intervals = [_interval(samples, weights, level) for samples, weights in pairs]
                inside = [low <= value <= high for (low, high), value in zip(intervals, values, strict=True)]
                coverage[level][name] = float(np.mean(inside))
        return CoverageResult(checked, coverage, ranks, draws, results)
