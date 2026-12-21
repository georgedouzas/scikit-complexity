"""Tell which model parameters of a system its data determine."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np
import xarray as xr

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data
from ..errors import ValidationError
from ..extras import load_extra
from ..systems import as_dataset
from ..types import Array, check_random_state
from ._calibration import _CalibrationObjective, _check_priors, _check_settings, _get_observations, calibrate
from ._runs import _check_count, _check_source
from ._utils import (
    _check_experiment,
    build_system,
    check_executor,
    get_method_params,
    get_seeds,
    map_calls,
    prepare_system,
    set_verbosity,
)
from .types import Bounds, SystemSource

METHOD_PARAMS: dict[str, dict[str, object]] = {
    'profile': {'level': 0.95, 'n_starts': 5},
    'refits': {'noise': (0.01,), 'n_copies': 100},
}
WEAK_FACTOR = 10.0
VERDICTS = ('strong', 'weak', 'none')
OPTIMIZER = 'L-BFGS-B'
FD_STEP = 1e-5


@dataclass(frozen=True)
class IdentifiabilityResult:
    """A result of `identifiability`, the best fit and a verdict per parameter.

    It holds the best fit and whether the data pin down each parameter, such as `{'r': 'strong'}`. A profile also holds
    the profile and the interval of every parameter, with the verdicts `'identifiable'` and `'not identifiable'`. Refits
    hold the average error of every parameter per level of noise, with the verdicts `'strong'`, `'weak'`, and `'none'`.
    It tells whether case counts fix the rates of an epidemic, counts fix the capacity of a population, and blood
    samples fix the clearance of a drug.

    Read more in the user guide, under Calibrate.

    Args:
        estimates:
            The best-fit value of every parameter.

        verdicts:
            The verdict of every parameter.

        profiles:
            The values of the profiled parameter and the likelihood ratio along its profile, by parameter, or `None`
            for refits.

        intervals:
            The `(low, high)` likelihood-ratio interval of every parameter, with `nan` for a side that reaches its
            bound, or `None` for refits.

        errors:
            The average relative error of every parameter by noise level, or `None` for a profile.

    See Also:
        identifiability: Returns this result.

    Examples:
        >>> from skcomplex.core.experiments import IdentifiabilityResult
        >>> IdentifiabilityResult({'r': 0.5}, {'r': 'strong'}, None, None, {'r': {0.01: 0.004}}).verdicts
        {'r': 'strong'}
    """

    estimates: dict[str, float]
    verdicts: dict[str, str]
    profiles: dict[str, tuple[Array, Array]] | None
    intervals: dict[str, tuple[float, float]] | None
    errors: dict[str, dict[float, float]] | None


def _get_interval(values: Array, ratios: Array, threshold: float) -> tuple[float, float]:
    """Return the interval where the likelihood ratio of a profile stays high.

    The ratio stays at or above the threshold inside it. Each end is interpolated linearly between the two profile
    points around the crossing, and an end whose side of the profile never falls below the threshold is `nan`.
    """
    order = np.argsort(values)
    values, ratios = values[order], ratios[order]
    best = int(np.argmax(ratios))
    ends = []
    for side in (np.arange(best, -1, -1), np.arange(best, values.size)):
        below = np.flatnonzero(ratios[side] < threshold)
        if below.size == 0:
            ends.append(float('nan'))
            continue
        outer, inner = side[below[0]], side[below[0] - 1]
        share = (ratios[inner] - threshold) / (ratios[inner] - ratios[outer])
        ends.append(float(values[inner] + share * (values[outer] - values[inner])))
    return ends[0], ends[1]


def _get_profiles(
    objective: _CalibrationObjective,
    level: float,
    n_starts: int,
    random_state: int | np.random.Generator | None,
) -> IdentifiabilityResult:
    """Return the profile likelihood of every parameter with pyPESTO.

    Every parameter also gets its interval and its verdict. The best fit is the best of `n_starts` local fits of the
    negative Gaussian log-likelihood with finite-difference gradients. pyPESTO works on the bounds scaled to the unit
    box, so its steps and differences are shares of the range of every parameter. The start points are drawn from
    `random_state` and given to pyPESTO as guesses, so it draws none from the global NumPy random state.
    """
    pypesto = load_extra('pypesto', 'inference', 'identifiability')
    optimize = load_extra('pypesto.optimize', 'inference', 'identifiability')
    profiling = load_extra('pypesto.profile', 'inference', 'identifiability')
    low, high = objective.box
    width = high - low
    function = pypesto.Objective(fun=lambda unit: -objective.log_likelihood(low + unit * width))
    gradient = pypesto.objective.FD(function, delta_fun=FD_STEP)
    starts = check_random_state(random_state).random((n_starts, low.size))
    problem = pypesto.Problem(
        gradient,
        np.zeros(low.size),
        np.ones(low.size),
        x_guesses=starts,
        x_names=objective.names,
    )
    optimizer = optimize.ScipyOptimizer(method=OPTIMIZER)
    threshold = float(profiling.chi2_quantile_to_ratio(level))
    options = profiling.ProfileOptions(ratio_min=threshold / 2)
    result = optimize.minimize(problem, optimizer, n_starts=n_starts, progress_bar=False)
    result = profiling.parameter_profile(problem, result, optimizer, profile_options=options, progress_bar=False)
    best = low + np.asarray(result.optimize_result[0].x, dtype=float) * width
    profiles, intervals, verdicts = {}, {}, {}
    for index, (name, profile) in enumerate(zip(objective.names, result.profile_result.list[0], strict=True)):
        values = low[index] + np.asarray(profile.x_path[index], dtype=float) * width[index]
        ratios = np.asarray(profile.ratio_path, dtype=float)
        profiles[name] = (values, ratios)
        intervals[name] = _get_interval(values, ratios, threshold)
        verdicts[name] = 'not identifiable' if np.isnan(intervals[name]).any() else 'identifiable'
    estimates = dict(zip(objective.names, map(float, best), strict=True))
    return IdentifiabilityResult(estimates, verdicts, profiles, intervals, None)


def _get_verdict(error: float, level: float) -> str:
    """Return the verdict of an average relative error at a noise level.

    The thresholds are those of Liyanage et al. (2025).
    """
    if error <= level:
        return VERDICTS[0]
    if error <= WEAK_FACTOR * level:
        return VERDICTS[1]
    return VERDICTS[2]


def _get_refits(
    source: SystemSource,
    data: Data,
    bounds: Bounds,
    *,
    noise: Sequence[float],
    n_copies: int,
    random_state: int | np.random.Generator | None,
    executor: str | Executor,
    verbose: int,
) -> IdentifiabilityResult:
    """Return the average relative errors of refits to noisy copies of the best fit.

    It also returns the verdicts. Every copy adds Gaussian noise of a relative level to the values the best fit
    simulates at the data times, and is refitted from the best fit. A parameter takes its worst verdict over the levels.
    """
    fit_seed, noise_seed = get_seeds(random_state, 2)
    best = calibrate(source, data, bounds, random_state=fit_seed, verbose=verbose)
    series, observed = _get_observations(source, data, 'likelihood')
    dataset = observed if observed is not None else xr.Dataset()
    compared = {
        target: name
        for name, (target, role) in prepare_system(build_system(source, {}), dataset).bindings_.items()
        if role == 'compare'
    }
    others = dataset.drop_vars(list(compared.values()))
    rng = np.random.default_rng(noise_seed)
    fit = functools.partial(
        calibrate,
        source,
        bounds=bounds,
        method_params={'initial': best.estimates},
        random_state=fit_seed,
        verbose=verbose,
    )
    errors: dict[str, dict[float, float]] = {name: {} for name in best.estimates}
    verdicts = dict.fromkeys(best.estimates, VERDICTS[0])
    for level in noise:
        copies = [
            xr.merge(
                [
                    others,
                    as_dataset(
                        {
                            compared[path]: (
                                times,
                                best.simulated[path] * (1 + level * rng.standard_normal(times.size)),
                            )
                            for path, (times, _) in series.items()
                        },
                    ),
                ],
            )
            for _ in range(n_copies)
        ]
        fits = map_calls(fit, copies, executor)
        for name, value in best.estimates.items():
            relative = [abs(result.estimates[name] - value) / abs(value) for result in fits]
            errors[name][level] = float(np.mean(relative))
            verdict = _get_verdict(errors[name][level], level)
            verdicts[name] = max(verdicts[name], verdict, key=VERDICTS.index)
    return IdentifiabilityResult(best.estimates, verdicts, None, None, errors)


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags(), extras=frozenset({'inference'})))
def identifiability(
    system: SystemSource,
    data: Data,
    bounds: Bounds,
    *,
    method: str = 'profile',
    method_params: Mapping[str, object] | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> IdentifiabilityResult:
    """Return which model parameters of a system the observed time series determine.

    A calibration returns estimates even when the data cannot pin them down, and this function tells whether they do. A
    profile fixes each parameter at values around the best fit and fits the others again, and the parameter is
    identifiable when the fit worsens enough on both sides within its bounds. Refits add noise to the best run, fit
    again, and judge each parameter by how far its estimates stray. It tells whether counts fix the growth rate and
    capacity of a population, whether case counts fix the rates of an epidemic, and whether blood samples fix the
    clearance of a drug.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system, whose clones take the parameters through `set_params`, or a factory of systems.

        data:
            The observations and forcing, any input `as_dataset` takes, such as a mapping from state or observable
            path to its observed `(times, values)`.

        bounds:
            A mapping from model parameter to its `(low, high)` bounds or its SciPy prior, as `calibrate` takes them.
            The profiles stop at the bounds.

        method:
            `'profile'` or `'refits'`. A profile, with pyPESTO, takes the best of `n_starts` local fits of the
            Gaussian likelihood, then fixes each parameter on both sides of it and fits the others again until the
            likelihood ratio falls below the threshold of `level` or the bound is reached. A parameter is
            `'identifiable'` when both ends of its interval lie inside its bounds. Refits, after Liyanage et al.
            (2025), add noise at every level of `noise` to `n_copies` copies of the best run and fit each again. A
            parameter is `'strong'` when its average relative error is at most the level, `'weak'` when it is at most
            ten times the level, and `'none'` above, taking its worst verdict over the levels.

        method_params:
            The settings of the method, or `None` for its defaults. A profile takes `level`, the confidence level of
            its likelihood-ratio intervals between 0 and 1, 0.95 by default, and `n_starts`, the number of local fits
            whose best is the best fit, 5 by default. Refits take `noise`, the relative noise levels such as 0.01 for
            1% of every value, `(0.01,)` by default, and `n_copies`, the number of noisy copies per level, 100 by
            default.

        random_state:
            The seed or the generator of the seeds of the start points, the runs, and the noise.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor that runs the refits.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The best fit, the verdicts, and the profiles and intervals or the relative errors.

    Raises:
        MissingExtraError:
            The method is `'profile'` and the extra `inference` is not installed.

        ValidationError:
            The method or a setting of it is unknown, the level is not between 0 and 1, a noise level is not positive,
            a count is not a positive integer, there is no data, the executor is unknown, or a bound is not valid.

        ExperimentError:
            The system is a name.

    See Also:
        calibrate: Fits the parameters of a system to data.

    Examples:
        >>> from skcomplex.core.experiments import identifiability
        >>> from sklearn.base import clone
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> run = clone(system).set_params(growth__r=0.5).prepare().simulate(horizon=list(range(21)))
        >>> data = {'population.x': (run.times, run.get_values('population.x'))}
        >>> bounds = {'growth__r': (0.1, 2), 'growth__K': (50, 500)}
        >>> identifiability(system, data, bounds, method_params={'n_starts': 1}).verdicts
        {'growth__r': 'identifiable', 'growth__K': 'identifiable'}
    """
    with set_verbosity(verbose):
        source = _check_source(system)
        _check_experiment(identifiability, source)
        settings = get_method_params('identifiability', method, method_params, METHOD_PARAMS)
        check_executor(executor)
        _check_settings('local', 'likelihood', data, bounds, 1)
        seed, run_seed = get_seeds(random_state, 2)
        if method == 'refits':
            noise = settings['noise']
            if not noise or any(not float(item) > 0 for item in noise):
                error_msg = f'identifiability has the noise levels {tuple(noise)!r}. They must be positive.'
                raise ValidationError(error_msg)
            _check_count('n_copies', settings['n_copies'])
            return _get_refits(
                source,
                data,
                bounds,
                noise=tuple(float(item) for item in noise),
                n_copies=settings['n_copies'],
                random_state=seed,
                executor=executor,
                verbose=verbose,
            )
        if not 0 < settings['level'] < 1:
            error_msg = f'identifiability has level={settings["level"]!r}. It must lie between 0 and 1.'
            raise ValidationError(error_msg)
        _check_count('n_starts', settings['n_starts'])
        series, dataset = _get_observations(source, data, 'likelihood')
        objective = _CalibrationObjective(source, series, _check_priors(bounds), data=dataset, seeds=[run_seed])
        return _get_profiles(objective, settings['level'], settings['n_starts'], seed)
