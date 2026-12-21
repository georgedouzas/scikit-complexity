"""Fit the model parameters of a system to observed time series."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import contextlib
import copy
import functools
import logging
import os
import tempfile
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np
import numpy.typing as npt
import xarray as xr
from scipy import stats
from scipy.optimize import least_squares, minimize
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.backends import JaxBackend
from ..engine.compile._pass_compiler import PassCompiler
from ..engine.problems import Problem
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Data
from ..enums import CalibrationMethodKind, FormKind, LossKind
from ..errors import SkcomplexError, ValidationError
from ..extras import load_extra
from ..systems import BaseSystem, as_dataset
from ..types import Array, check_random_state
from ._designs import _check_bounds
from ._runs import _check_count, _check_source
from ._utils import (
    LOGGER,
    _check_experiment,
    _get_system_tags,
    build_system,
    check_executor,
    get_compared,
    get_method_params,
    get_metrics,
    get_seeds,
    map_calls,
    prepare_system,
    set_verbosity,
    simulate_system,
)
from .types import Bounds, Metric, SystemSource

LOSSES: dict[str, tuple[LossKind, ...]] = {
    CalibrationMethodKind.LOCAL: (LossKind.SQUARES, LossKind.LIKELIHOOD, LossKind.EVENTS),
    CalibrationMethodKind.GLOBAL: (LossKind.SQUARES, LossKind.LIKELIHOOD, LossKind.EVENTS),
    CalibrationMethodKind.ABC_SMC: (LossKind.SQUARES,),
    CalibrationMethodKind.MCMC: (LossKind.LIKELIHOOD, LossKind.EVENTS),
    CalibrationMethodKind.VARIATIONAL: (LossKind.LIKELIHOOD, LossKind.SQUARES),
}
METHOD_PARAMS: dict[str, dict[str, object]] = {
    CalibrationMethodKind.LOCAL: {'initial': None},
    CalibrationMethodKind.GLOBAL: {'n_trials': 200},
    CalibrationMethodKind.ABC_SMC: {'n_samples': 1000, 'max_simulations': 20000, 'summary': None},
    CalibrationMethodKind.MCMC: {'n_samples': 1000, 'n_chains': 4},
    CalibrationMethodKind.VARIATIONAL: {'n_samples': 1000, 'n_steps': 2000},
}
COUNTS = ('n_trials', 'n_samples', 'max_simulations', 'n_chains', 'n_steps')
SCORING: dict[str, Callable[[Array, Array], float]] = {
    'r2': r2_score,
    'rmse': root_mean_squared_error,
    'mae': mean_absolute_error,
    'mape': mean_absolute_percentage_error,
}
CENTRAL = (0.0005, 0.9995)
PRIOR_FAMILIES = ('uniform', 'norm', 'lognorm', 'truncnorm', 'beta', 'gamma', 'expon')
PREDICTIVE_DRAWS = 200
PREDICTIVE_QUANTILES = (0.05, 0.5, 0.95)
RHAT_LIMIT = 1.05
LEARNING_RATE = 0.01
SEED_LIMIT = 2**32
MAX_RUNS_KEPT = 256
RUNS_LOCK = threading.Lock()
KEPT_RUNS: weakref.WeakKeyDictionary[object, dict[tuple[bytes, int], dict[str, Array]]] = weakref.WeakKeyDictionary()


type Series = dict[str, tuple[Array, Array]]
type Summary = Callable[[Mapping[str, Array]], npt.ArrayLike]


def _load_inference(module: str) -> ModuleType:
    """Return a module of the extra `inference` that a method of calibration runs on.

    Args:
        module:
            The dotted name of the module, such as `'numpyro'`.

    Returns:
        module:
            The imported module.

    Raises:
        MissingExtraError:
            The extra `inference` is not installed.
    """
    return load_extra(module, 'inference', 'calibrate')


@dataclass(frozen=True)
class CalibrationResult:
    """A result of `calibrate`, the fitted parameters and system, with measures of fit.

    It holds the system with the fitted parameters, the estimates, and the scores of how well the runs match the data,
    such as `r2`, the share of the variation of the data the fit explains. A method that samples the likely values also
    holds the samples, their weights, its own checks, and a band of simulated series around the data. It reports the
    fitted rates of an epidemic, the constants of a reaction, and the growth of a firm.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system with the fitted model parameters.

        estimates:
            The fitted value of every parameter, the posterior median for the posterior methods.

        scores:
            The score of every metric of `scoring` by name, from the observed and the simulated values of all data
            points, such as `r2`, `rmse`, `mae`, and `mape` by default.

        covariance:
            The covariance of the estimates, from the Jacobian of the residuals for a point fit and from the weighted
            samples for a posterior method, or `None` when it is singular or there are no residuals.

        simulated:
            The simulated values at the data times, by path.

        success:
            Whether the method converged, such as the optimiser of a point fit, the split R-hat of every parameter of
            MCMC, or a finite loss of variational calibration.

        samples:
            The samples of every parameter of a posterior method, or `None` for a point fit.

        weights:
            The normalised weights of the samples, or `None` for a point fit.

        diagnostics:
            The diagnostics of the method, such as the tolerances and acceptance rates of ABC-SMC, the split R-hat and
            effective sample sizes of MCMC, or the loss history of variational calibration.

        predictive_check:
            The function that runs the draws of the predictive check, or `None` for a point fit.

    Attributes:
        predictive:
            The 5%, 50%, and 95% quantiles of the simulated series of posterior draws at the data times by path, under
            `q05`, `q50`, and `q95`, and the share of observed points inside the band under `coverage`, or `None` for
            a point fit. Its draws run when it is first read.

    See Also:
        calibrate: Returns this result.
        IndividualCalibrationResult: Holds one calibration per individual.

    Examples:
        >>> from skcomplex.core.experiments import calibrate
        >>> from sklearn.base import clone
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> trajectory = clone(system).set_params(growth__r=0.5).prepare().simulate(horizon=list(range(21)))
        >>> data = {'population.x': (trajectory.times, trajectory.get_values('population.x'))}
        >>> round(calibrate(system, data, {'growth__r': (0.1, 2.0)}).scores['r2'], 3)
        1.0
    """

    system: BaseSystem
    estimates: dict[str, float]
    scores: dict[str, float]
    covariance: Array | None
    simulated: dict[str, Array]
    success: bool
    samples: dict[str, Array] | None = None
    weights: Array | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)
    predictive_check: Callable[[], dict[str, object]] | None = field(default=None, repr=False, compare=False)

    @functools.cached_property
    def predictive(self) -> dict[str, object] | None:
        """Return the predictive check of the posterior.

        Its draws run the first time it is read.

        It runs up to 200 more simulations, so a calibration whose check nobody reads does not pay for them.
        """
        return None if self.predictive_check is None else self.predictive_check()


class _CalibrationObjective:
    """Objective of a calibration, which every method searches or samples.

    It builds the candidate system of a parameter vector, simulates it at the data times, and scores it by residuals,
    the Gaussian log-likelihood with an unknown variance, the log-probability of recorded draws, and the log prior. It
    also gives the summaries that ABC-SMC compares.

    Args:
        source:
            The system or the factory of systems.

        series:
            The observed `(times, values)` by path, those the data compare.

        priors:
            The prior of every parameter, a frozen SciPy distribution.

        data:
            The data every candidate is prepared with, which drive it and give its start values, or `None` for none.

        seeds:
            The seeds of the runs averaged per evaluation, fixed so the loss is smooth in the parameters.

        random_state:
            The seed of the recorded run that the event likelihood replays.

        recorded:
            The trajectory recorded with its draws that the event likelihood replays, or `None`.

        summary:
            The function from series by path to summary statistics, or `None` for the concatenated series.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor of the runs of an evaluation.

    A candidate is a function of its parameter vector and its seed, so the values of a run are kept by both and a run
    asked for again, such as the estimate that a local fit, its covariance, and its result each evaluate, or the same
    point that a finite difference gradient evaluates twice, is not built, compiled, and simulated again.
    """

    def __init__(
        self,
        source: SystemSource,
        series: Series,
        priors: Mapping[str, stats.rv_continuous],
        *,
        data: xr.Dataset | None = None,
        seeds: Sequence[int] = (0,),
        random_state: int | np.random.Generator | None = None,
        recorded: TrajectoryResult | None = None,
        summary: Summary | None = None,
        executor: str | Executor = 'serial',
    ) -> None:
        self.source = source
        self.series = series
        self.priors = priors
        self.data = data
        self.seeds = seeds
        self.random_state = random_state
        self.recorded = recorded
        self.summary = summary
        self.executor = executor

    @property
    def names(self) -> list[str]:
        """Names of the parameters, in the order of parameter vectors."""
        return list(self.priors)

    @property
    def observed(self) -> Array:
        """Observed values of every path, concatenated."""
        return np.concatenate([values for _, values in self.series.values()])

    @property
    def box(self) -> tuple[Array, Array]:
        """Lower and upper bounds of point fits.

        They are the pair of a uniform prior and the central 99.9% of any other prior.
        """
        quantiles = [(0.0, 1.0) if prior.dist.name == 'uniform' else CENTRAL for prior in self.priors.values()]
        low = np.asarray([prior.ppf(lower) for prior, (lower, _) in zip(self.priors.values(), quantiles, strict=True)])
        high = np.asarray([prior.ppf(upper) for prior, (_, upper) in zip(self.priors.values(), quantiles, strict=True)])
        return low.astype(float), high.astype(float)

    @property
    def times(self) -> Array:
        """Times of every observed value, sorted and unique."""
        return np.unique(np.concatenate([times for times, _ in self.series.values()]))

    def build(
        self,
        values: Sequence[float] | Array,
        random_state: int | np.random.Generator | None = None,
    ) -> BaseSystem:
        """Return the candidate of a parameter vector and a seed, prepared with the data."""
        system = build_system(self.source, dict(zip(self.names, map(float, values), strict=True)), random_state)
        return prepare_system(system, self.data)

    def simulate(self, values: Sequence[float] | Array, seeds: Sequence[int] | None = None) -> dict[str, Array]:
        """Return the simulated values at the data times by path, averaged over runs.

        The candidate runs once per seed, by default the fixed seeds of the replicates, on the executor.
        """
        run = functools.partial(self._simulate_seeded, values)
        runs = map_calls(run, self.seeds if seeds is None else seeds, self.executor, level=logging.DEBUG)
        return {path: np.mean([run[path] for run in runs], axis=0) for path in self.series}

    def _simulate_seeded(self, values: Sequence[float] | Array, seed: int) -> dict[str, Array]:
        """Return the values of one seeded run of a candidate at the data times.

        The values are kept by the exact bits of the parameter vector and the seed, so a run asked for again is reused.
        The kept runs live outside the objective, in `KEPT_RUNS`, so an objective sent to a worker process carries none,
        and they go once the objective does.
        """
        key = (np.asarray(values, dtype=float).tobytes(), int(seed))
        with RUNS_LOCK:
            kept = KEPT_RUNS.get(self, {}).get(key)
        if kept is not None:
            return {path: value.copy() for path, value in kept.items()}
        trajectory = simulate_system(self.build(values, seed), self.times, random_state=seed)
        run = self._get_at_times(trajectory)
        with RUNS_LOCK:
            runs = KEPT_RUNS.setdefault(self, {})
            if len(runs) >= MAX_RUNS_KEPT:
                del runs[next(iter(runs))]
            runs[key] = {path: value.copy() for path, value in run.items()}
        return run

    def _get_at_times(self, trajectory: TrajectoryResult) -> dict[str, Array]:
        """Return the values of a trajectory interpolated at the data times by path."""
        return {
            path: np.interp(times, trajectory.times, np.asarray(trajectory.get_values(path), dtype=float))
            for path, (times, _) in self.series.items()
        }

    def _replay(self, values: Sequence[float] | Array) -> TrajectoryResult:
        """Return the replay of the recorded draws under a parameter vector."""
        recorded = self.recorded
        if recorded is None:
            error_msg = 'The event likelihood needs a trajectory recorded with its draws.'
            raise ValidationError(error_msg)
        return simulate_system(
            self.build(values, self.random_state),
            np.asarray(recorded.times, dtype=float),
            random_state=self.random_state,
            replay=recorded,
        )

    def get_replayed(self, values: Sequence[float] | Array) -> dict[str, Array]:
        """Return the replayed values at the data times by path."""
        return self._get_at_times(self._replay(values))

    def get_residuals(self, values: Sequence[float] | Array) -> Array:
        """Return the simulated minus the observed values of every path, concatenated."""
        simulated = self.simulate(values)
        return np.concatenate([simulated[path] - observed for path, (_, observed) in self.series.items()])

    def log_likelihood(self, values: Sequence[float] | Array) -> float:
        """Return the Gaussian log-likelihood with the variance profiled out.

        It is exact up to a constant.
        """
        residuals = self.get_residuals(values)
        return float(-0.5 * residuals.size * np.log(np.sum(residuals**2)))

    def get_event_log_likelihood(self, values: Sequence[float] | Array) -> float:
        """Return the log-probability of the recorded draws replayed under parameters.

        A replay whose draws do not match the recording, such as a group that grows otherwise, has probability 0.
        """
        try:
            probability = self._replay(values).log_probability
        except ValidationError:
            return -np.inf
        return -np.inf if probability is None else float(probability)

    def get_loss(self, values: Sequence[float] | Array, loss: str) -> float:
        """Return the loss of a parameter vector to minimise.

        It is half the sum of squares, the negative Gaussian log-likelihood, or the negative event log-likelihood.
        """
        if loss == 'squares':
            return float(0.5 * np.sum(self.get_residuals(values) ** 2))
        if loss == 'likelihood':
            return -self.log_likelihood(values)
        return -self.get_event_log_likelihood(values)

    def get_summaries(self, simulated: Mapping[str, Array]) -> Array:
        """Return the summary statistics of series by path."""
        if self.summary is None:
            return np.concatenate([np.asarray(simulated[path], dtype=float) for path in self.series])
        return np.atleast_1d(np.asarray(self.summary(simulated), dtype=float))

    def _get_compiled(self, values: Sequence[float] | Array) -> tuple[Problem, Callable[..., object]]:
        """Return the JAX problem of the candidate of a parameter vector, and its function.

        Args:
            values:
                The parameter vector.

        Returns:
            compiled:
                The problem and the pure JAX function of its form.

        Raises:
            ValidationError:
                The candidate has no JAX form, draws a discrete draw without a temperature, or is neither a discrete
                map nor ordinary differential equations.
        """
        backend = JaxBackend()
        try:
            prepared = self.build(values).prepare().system_
            composite = prepared._get_composite() if isinstance(prepared, BaseSystem) else prepared
            compiler = PassCompiler(backend=backend).prepare(composite)
            problem = compiler.apply().problem_
        except SkcomplexError as error:
            error_msg = f'The system has no differentiable run on JAX: {error}'
            raise ValidationError(error_msg) from error
        stops = [issue.text for issue in compiler.report_.issues if issue.code == 'not-differentiable']
        if stops:
            error_msg = f'The system has no differentiable run on JAX: {" ".join(stops)}'
            raise ValidationError(error_msg)
        if not isinstance(problem, Problem) or problem.form not in (FormKind.ODE, FormKind.DISCRETE):
            error_msg = f'Differentiable runs unroll maps and ordinary differential equations, not a {problem.form}.'
            raise ValidationError(error_msg)
        return problem, backend.traced_

    def get_traced(self) -> Callable[..., Array]:
        """Return the JAX function from a parameter vector to the simulated data values.

        The values at the data times are concatenated.

        The function `predict(theta, key=None)` takes a JAX key when the system draws, which draws its uniform and
        normal values.

        The system is compiled on JAX at the medians of the priors and at small steps of every parameter, and the
        initial states and the parameter vector of its problem must be affine in the model parameters, as they are
        when model parameters set values of components.

        Returns:
            predict:
                The function from a parameter vector, and a JAX key for a system that draws, to the simulated values.

        Raises:
            MissingExtraError:
                The extra `inference` is not installed.

            ValidationError:
                The problem changes its structure or is not affine in a model parameter, or a path is not a state.
        """
        jnp = load_extra('jax.numpy', 'inference', 'calibrate')
        center = np.asarray([float(prior.median()) for prior in self.priors.values()])
        problem, function = self._get_compiled(center)
        columns = []
        for index, name in enumerate(self.names):
            step = 1e-3 * max(1.0, abs(center[index]))
            slopes = []
            for factor in (1.0, 2.0):
                shifted = center.copy()
                shifted[index] += factor * step
                other = self._get_compiled(shifted)[0]
                if other.initial_state.size != problem.initial_state.size or (
                    other.initial_parameters.size != problem.initial_parameters.size
                ):
                    error_msg = f'The model parameter {name} changes the structure of the system.'
                    raise ValidationError(error_msg)
                changed = np.concatenate([other.initial_state - problem.initial_state, other.initial_parameters])
                base = np.concatenate([np.zeros(problem.initial_state.size), problem.initial_parameters])
                slopes.append((changed - base) / (factor * step))
            if not np.allclose(slopes[0], slopes[1], rtol=1e-6, atol=1e-9):
                error_msg = f'Differentiable runs need values of components that are affine in {name}.'
                raise ValidationError(error_msg)
            columns.append(slopes[0])
        jacobian = np.stack(columns, axis=1)
        start = np.concatenate([problem.initial_state, problem.initial_parameters])
        size = problem.initial_state.size
        times = np.unique(np.concatenate([times for times, _ in self.series.values()]))
        run = JaxBackend.unroll(function, problem.form, times, throw=False, draws=problem.draws)
        reads = []
        for path, (path_times, _) in self.series.items():
            if not problem.states.has(path):
                error_msg = f'Differentiable runs read states, and {path} is not a state of the system.'
                raise ValidationError(error_msg)
            indices = np.arange(problem.states.size)[problem.states.locate(path)[1]]
            reads.append((np.searchsorted(times, path_times), indices))

        def predict(theta: Array, key: Array | None = None) -> Array:
            vector = jnp.asarray(start) + jnp.asarray(jacobian) @ (theta - jnp.asarray(center))
            states = jnp.asarray(run(vector[:size], vector[size:], key))
            return jnp.concatenate([states[rows][:, indices].ravel() for rows, indices in reads])

        return predict

    def get_predictive(
        self,
        samples: Array,
        weights: Array,
        loss: str,
        random_state: int,
    ) -> dict[str, object]:
        """Return the quantiles of simulated series of posterior draws, and their coverage.

        The quantiles are taken at the data times.

        At most 200 draws are chosen by the weights and run with seeds of their own. For the Gaussian likelihood every
        draw also adds observation noise of the variance its residuals give.
        """
        if not self.series:
            empty: dict[str, Array] = {}
            return {'q05': empty, 'q50': empty, 'q95': empty, 'coverage': float('nan')}
        rng = check_random_state(random_state)
        chosen = rng.choice(len(samples), size=min(len(samples), PREDICTIVE_DRAWS), p=weights)
        observed = self.observed
        runs = []
        for row, seed in zip(samples[chosen], get_seeds(random_state, len(chosen)), strict=True):
            simulated = self.simulate(row, [seed])
            values = np.concatenate([simulated[path] for path in self.series])
            if loss == 'likelihood':
                values = values + rng.normal(0.0, np.sqrt(np.mean((values - observed) ** 2)), values.size)
            runs.append(values)
        quantiles = np.quantile(np.asarray(runs), PREDICTIVE_QUANTILES, axis=0)
        cuts = np.cumsum([0, *(values.size for _, values in self.series.values())])
        bands = {
            key: {path: quantiles[row, cuts[index] : cuts[index + 1]] for index, path in enumerate(self.series)}
            for row, key in enumerate(('q05', 'q50', 'q95'))
        }
        inside = (observed >= quantiles[0]) & (observed <= quantiles[2])
        return {**bands, 'coverage': float(np.mean(inside))}

    def get_covariance(self, estimate: Array, loss: str) -> Array | None:
        """Return the covariance of point estimates from the Jacobian of the residuals.

        It is `None` for the event likelihood, which has no residuals, and when the Jacobian is singular.
        """
        if loss == 'events':
            return None
        low, high = self.box
        fit = least_squares(self.get_residuals, np.clip(estimate, low, high), bounds=(low, high), max_nfev=1)
        jacobian, final = fit.jac, self.get_residuals(estimate)
        dof = max(final.size - len(self.names), 1)
        try:
            return np.asarray(np.linalg.inv(jacobian.T @ jacobian) * float(np.sum(final**2)) / dof)
        except np.linalg.LinAlgError:
            return None


def _check_priors(bounds: Bounds) -> dict[str, stats.rv_continuous]:
    """Return the prior of every parameter from its bounds.

    A pair `(low, high)` is the uniform prior on it, and a SciPy distribution is the prior itself.

    Args:
        bounds:
            The pair or the SciPy distribution of every parameter by name.

    Returns:
        priors:
            The SciPy distribution of every parameter by name.

    Raises:
        ValidationError:
            A bound is neither a pair nor a SciPy distribution, or a pair is not increasing.
    """
    priors = {}
    for name, bound in _check_bounds(bounds).items():
        if isinstance(bound, Sequence):
            low, high = (float(item) for item in bound)
            if not high > low:
                error_msg = f'The bounds of {name} must be a pair (low, high) with low < high, not {bound!r}.'
                raise ValidationError(error_msg)
            priors[name] = stats.uniform(low, high - low)
        else:
            priors[name] = bound
    return priors


def _check_settings(method: str, loss: str, data: object, bounds: Bounds, replicates: int) -> None:
    """Raise an error for an invalid method, loss, data, replicates, or bounds."""
    if method not in CalibrationMethodKind:
        error_msg = f'Unknown method {method!r}. Use one of {", ".join(CalibrationMethodKind)}.'
        raise ValidationError(error_msg)
    if loss not in LOSSES[method]:
        start = f'Unknown loss {loss!r}.' if loss not in LossKind else f'The method {method!r} does not take {loss!r}.'
        error_msg = f'{start} The method {method!r} takes the losses {", ".join(LOSSES[method])}.'
        raise ValidationError(error_msg)
    if loss == 'events' and not (isinstance(data, TrajectoryResult) and data.draws is not None):
        error_msg = 'The loss events takes a trajectory recorded with `simulate(..., record_draws=True)` as data.'
        raise ValidationError(error_msg)
    if loss != 'events' and data is None:
        error_msg = 'Calibration needs at least one observed series.'
        raise ValidationError(error_msg)
    _check_count('replicates', replicates)
    dotted = sorted(name for name in bounds if '.' in name)
    if dotted:
        error_msg = (
            f'Calibration fits parameters of the system, which `set_params` takes, not the dotted paths '
            f'{", ".join(dotted)}.'
        )
        raise ValidationError(error_msg)


def _get_scalar_states(trajectory: TrajectoryResult) -> Series:
    """Return the series of every scalar state of a trajectory at its frames, by path."""
    states = trajectory.problem.states
    return {
        name: (np.asarray(trajectory.times, dtype=float), np.asarray(trajectory.get_values(name), dtype=float))
        for name in states.names
        if states.get_entry(name).size == 1
    }


def _get_observations(
    source: SystemSource,
    data: Data | TrajectoryResult,
    loss: str,
) -> tuple[Series, xr.Dataset | None]:
    """Return the observed series by path and the data of every candidate.

    A trajectory recorded for the loss `'events'` gives its scalar states at its frames. Other data bind to the system
    as `prepare` binds them, and the variables they compare are the observed series.

    Args:
        source:
            The system or the factory of systems.

        data:
            The observed data, or the trajectory recorded for the loss `'events'`.

        loss:
            The loss of the calibration.

    Returns:
        observations:
            The observed `(times, values)` by path, and the data every candidate is prepared with, or `None` for a
            recorded trajectory.

    Raises:
        ValidationError:
            The data compare no variable of the system.
    """
    if loss == 'events' and isinstance(data, TrajectoryResult):
        return _get_scalar_states(data), None
    dataset = as_dataset(data)
    series = get_compared(prepare_system(build_system(source, {}), dataset), dataset)
    if not series:
        error_msg = (
            'Calibration needs at least one observed series, a state or observable of the system over `time` in the '
            'data, or a variable bound with the role compare.'
        )
        raise ValidationError(error_msg)
    return series, dataset


def _fit_local(objective: _CalibrationObjective, loss: str, start: Array) -> tuple[Array, bool]:
    """Return the local SciPy fit of a loss from a start, and whether it converged.

    The optimiser works in units of the box, from 0 at its lower bound to 1 at its upper one, so parameters of very
    different sizes, such as a rate of `1e-10` and one of `0.1`, take steps of the same size.
    """
    low, high = objective.box
    span = np.where(high > low, high - low, 1.0)
    unit = np.clip((np.asarray(start, dtype=float) - low) / span, 0.0, 1.0)
    bounds = [(0.0, 1.0)] * len(unit)

    def scaled(values: Array) -> Array:
        return low + np.asarray(values, dtype=float) * span

    if loss == 'squares':
        fit = least_squares(lambda values: objective.get_residuals(scaled(values)), unit, bounds=(0.0, 1.0))
        return scaled(fit.x), bool(fit.success)
    if loss == 'likelihood':
        count = objective.observed.size
        fit = minimize(
            lambda values: 0.5 * count * np.log(np.sum(objective.get_residuals(scaled(values)) ** 2)),
            unit,
            bounds=bounds,
        )
    else:
        fit = minimize(
            lambda values: min(objective.get_loss(scaled(values), loss), np.finfo(float).max),
            unit,
            bounds=bounds,
            method='Nelder-Mead',
        )
    return scaled(fit.x), bool(fit.success)


def _fit_global(objective: _CalibrationObjective, loss: str, n_trials: int, random_state: int) -> Array:
    """Return the best of `n_trials` losses chosen by a Parzen estimator.

    The estimator is a seeded tree-structured Parzen estimator. Optuna logs every trial through its own logger, whose
    level `optuna.logging.set_verbosity` sets.
    """
    optuna = _load_inference('optuna')
    low, high = objective.box
    names = objective.names

    def evaluate(values: list[float]) -> float:
        return min(objective.get_loss(values, loss), np.finfo(float).max)

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(
        lambda trial: evaluate(
            [trial.suggest_float(name, lower, upper) for name, lower, upper in zip(names, low, high, strict=True)],
        ),
        n_trials=n_trials,
    )
    return np.asarray([study.best_params[name] for name in names], dtype=float)


def _numpyro_prior(name: str, prior: stats.rv_continuous) -> object:
    """Return the numpyro distribution of a SciPy prior.

    The families are uniform, normal, and truncated normal with any location and scale, log-normal, gamma, and
    exponential with a scale, and the standard beta distribution.

    Args:
        name:
            The name of the parameter.

        prior:
            The SciPy distribution of its prior.

    Returns:
        distribution:
            The numpyro distribution.

    Raises:
        MissingExtraError:
            The extra `inference` is not installed.

        ValidationError:
            The family has no numpyro distribution here, or it has a location or scale numpyro does not take.
    """
    dist = _load_inference('numpyro.distributions')
    family = prior.dist.name
    if family not in PRIOR_FAMILIES:
        error_msg = (
            f'The prior of {name} is a SciPy {family} distribution, which MCMC and variational calibration do not '
            f'take. Use one of {", ".join(PRIOR_FAMILIES)}, or a pair (low, high).'
        )
        raise ValidationError(error_msg)
    names = [item.strip() for item in (prior.dist.shapes or '').split(',') if item.strip()]
    arguments = list(prior.args)
    shapes = [*arguments[: len(names)], *(prior.kwds[item] for item in names[len(arguments) :])]
    loc = arguments[len(names)] if len(arguments) > len(names) else prior.kwds.get('loc', 0.0)
    scale = arguments[len(names) + 1] if len(arguments) > len(names) + 1 else prior.kwds.get('scale', 1.0)
    loc, scale = float(loc), float(scale)
    if family in {'lognorm', 'gamma', 'expon', 'beta'} and loc != 0:
        error_msg = f'The prior of {name} is a SciPy {family} distribution with a location, which numpyro lacks.'
        raise ValidationError(error_msg)
    if family == 'beta' and scale != 1:
        error_msg = f'The prior of {name} is a SciPy beta distribution with a scale, which numpyro does not take.'
        raise ValidationError(error_msg)
    distributions: dict[str, Callable[[], object]] = {
        'uniform': lambda: dist.Uniform(loc, loc + scale),
        'norm': lambda: dist.Normal(loc, scale),
        'lognorm': lambda: dist.LogNormal(np.log(scale), shapes[0]),
        'truncnorm': lambda: dist.TruncatedNormal(
            loc,
            scale,
            low=loc + shapes[0] * scale,
            high=loc + shapes[1] * scale,
        ),
        'beta': lambda: dist.Beta(shapes[0], shapes[1]),
        'gamma': lambda: dist.Gamma(shapes[0], 1 / scale),
        'expon': lambda: dist.Exponential(1 / scale),
    }
    return distributions[family]()


def _weighted_median(values: Array, weights: Array) -> float:
    """Return the weighted median of values."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def _get_abc_sampler(pyabc: ModuleType, executor: str | Executor, stack: contextlib.ExitStack) -> object:
    """Return the sampler of ABC-SMC on an executor.

    It runs one candidate after the other for `'serial'`.

    A pool made here closes with the stack, and the sampler keeps as many candidates in flight as the pool has workers.

    Args:
        pyabc:
            The module of pyabc.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor of the candidates.

        stack:
            The stack that closes a pool made here.

    Returns:
        sampler:
            The sampler of pyabc.
    """
    if executor == 'serial':
        return pyabc.sampler.SingleCoreSampler()
    if isinstance(executor, Executor):
        pool = executor
    else:
        pool = stack.enter_context(ThreadPoolExecutor() if executor == 'thread' else ProcessPoolExecutor())
    workers = getattr(pool, '_max_workers', None) or os.cpu_count() or 1
    return pyabc.sampler.ConcurrentFutureSampler(cfuture_executor=pool, client_max_jobs=workers)


def _fit_abc(
    objective: _CalibrationObjective,
    n_samples: int,
    max_simulations: int,
    random_state: int,
) -> tuple[Array, Array, dict[str, object]]:
    """Return the weighted samples of ABC-SMC with pyabc and its generations.

    Each generation gives its tolerance and acceptance.

    The runs of the model are seeded from the random state. pyabc draws its particles from the global NumPy random
    state, which is left to the user, so a run repeats only when the user seeds NumPy. Its history lives in a temporary
    SQLite file. With an executor other than `'serial'` the candidates run on it, each with its runs one after the
    other and a seed of its own from the entropy of its worker, since pyabc reseeds every job, so such a run does not
    repeat.
    """
    pyabc = _load_inference('pyabc')
    names = objective.names
    priors = pyabc.Distribution(
        **{name: pyabc.RV(prior.dist.name, *prior.args, **prior.kwds) for name, prior in objective.priors.items()},
    )
    rng = check_random_state(random_state)
    parallel = objective.executor != 'serial'
    runs = copy.copy(objective)
    runs.executor = 'serial'

    def model(parameters: Mapping[str, float]) -> dict[str, float]:
        seed = int((np.random.default_rng() if parallel else rng).integers(SEED_LIMIT))
        summaries = runs.get_summaries(runs.simulate([parameters[name] for name in names], [seed]))
        return {f's{index}': float(value) for index, value in enumerate(summaries)}

    observed = objective.get_summaries({path: values for path, (_, values) in objective.series.items()})
    with contextlib.ExitStack() as stack:
        abc = pyabc.ABCSMC(
            model,
            priors,
            pyabc.AdaptivePNormDistance(p=2),
            population_size=n_samples,
            sampler=_get_abc_sampler(pyabc, objective.executor, stack),
        )
        with tempfile.TemporaryDirectory() as directory:
            database = f'sqlite:///{Path(directory) / "abc.db"}'
            abc.new(database, {f's{index}': float(value) for index, value in enumerate(observed)})
            history = abc.run(minimum_epsilon=0.0, max_total_nr_simulations=max_simulations)
            frame, weights = history.get_distribution(m=0, t=history.max_t)
            populations = history.get_all_populations()
    populations = populations[populations['t'] >= 0]
    diagnostics: dict[str, object] = {
        'epsilons': np.asarray(populations['epsilon'], dtype=float),
        'acceptance_rates': np.asarray(populations['particles'] / populations['samples'], dtype=float),
        'simulations': int(populations['samples'].sum()),
        'summaries': observed.size,
    }
    samples = np.asarray(frame[names], dtype=float)
    return samples, np.asarray(weights, dtype=float) / np.sum(weights), diagnostics


def _chain_diagnostics(draws: Mapping[str, Array], names: list[str]) -> tuple[Array, dict[str, object], bool]:
    """Return the samples of chains by row, their R-hat, sample sizes, and convergence.

    The R-hat is split and the sample sizes are effective.
    """
    diagnostics = _load_inference('numpyro.diagnostics')
    rhat = {name: float(diagnostics.split_gelman_rubin(np.asarray(draws[name]))) for name in names}
    ess = {name: float(diagnostics.effective_sample_size(np.asarray(draws[name]))) for name in names}
    samples = np.stack([np.asarray(draws[name], dtype=float).reshape(-1) for name in names], axis=1)
    success = all(value < RHAT_LIMIT for value in rhat.values())
    return samples, {'rhat': rhat, 'ess': ess}, success


def _fit_mcmc(
    objective: _CalibrationObjective,
    loss: str,
    n_samples: int,
    n_chains: int,
    random_state: int,
) -> tuple[Array, dict[str, object], bool]:
    """Return the samples of MCMC with numpyro, their diagnostics, and convergence.

    A deterministic differentiable system with the Gaussian likelihood runs NUTS on its JAX run. Every other system runs
    the affine invariant ensemble sampler, with the log-likelihood evaluated on the host, and at least two walkers per
    parameter and two more. The host returns the log-likelihood in single precision, since XLA may run the callback on a
    thread of its own, where the double precision that `jax.enable_x64` sets for the calling thread does not hold.
    """
    jax, jnp = _load_inference('jax'), _load_inference('jax.numpy')
    numpyro, infer = _load_inference('numpyro'), _load_inference('numpyro.infer')
    names = objective.names
    priors = [_numpyro_prior(name, prior) for name, prior in objective.priors.items()]
    count = objective.observed.size if objective.series else 0
    tags = _get_system_tags(objective.build([float(prior.median()) for prior in objective.priors.values()]))
    differentiable = loss == 'likelihood' and tags.differentiable and tags.randomness == 'deterministic'
    with jax.enable_x64(True):
        if differentiable:
            predict, observed = objective.get_traced(), jnp.asarray(objective.observed)

            def model() -> None:
                theta = jnp.stack([numpyro.sample(name, prior) for name, prior in zip(names, priors, strict=True)])
                residuals = predict(theta) - observed
                numpyro.factor('likelihood', -0.5 * count * jnp.log(jnp.sum(residuals**2)))

            sampler, walkers, method = infer.NUTS(model), n_chains, 'sequential'
        else:
            evaluate = objective.log_likelihood if loss == 'likelihood' else objective.get_event_log_likelihood

            def host(theta: Array) -> npt.NDArray[np.float32]:
                return np.asarray(evaluate(np.asarray(theta, dtype=float)), dtype=np.float32)

            def model() -> None:
                theta = jnp.stack([numpyro.sample(name, prior) for name, prior in zip(names, priors, strict=True)])
                shape = jax.ShapeDtypeStruct((), jnp.float32)
                numpyro.factor('likelihood', jax.pure_callback(host, shape, theta, vmap_method='sequential'))

            sampler, walkers, method = infer.AIES(model), max(n_chains, 2 * len(names) + 2), 'vectorized'
        mcmc = infer.MCMC(
            sampler,
            num_warmup=n_samples,
            num_samples=n_samples,
            num_chains=walkers,
            chain_method=method,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(random_state))
        draws = mcmc.get_samples(group_by_chain=True)
    samples, diagnostics, success = _chain_diagnostics(draws, names)
    diagnostics['sampler'] = 'nuts' if differentiable else 'aies'
    return samples, diagnostics, success


def _fit_variational(
    objective: _CalibrationObjective,
    loss: str,
    n_samples: int,
    n_steps: int,
    random_state: int,
) -> tuple[Array, dict[str, object], bool]:
    """Return draws of a variational posterior fitted by numpyro SVI, and its losses.

    The fit goes through the JAX run of the system.

    The guide is a multivariate normal on the unconstrained parameters, fitted by Adam. The model adds the negative
    loss, the Gaussian log-likelihood or the negative sum of squares, so the ELBO is the expected loss plus the
    divergence from the prior. A system that draws runs with a fresh JAX key at every step of the fit, so the ELBO also
    averages over the draws.
    """
    jax, jnp = _load_inference('jax'), _load_inference('jax.numpy')
    numpyro, infer, optax = _load_inference('numpyro'), _load_inference('numpyro.infer'), _load_inference('optax')
    autoguide = _load_inference('numpyro.infer.autoguide')
    names = objective.names
    priors = [_numpyro_prior(name, prior) for name, prior in objective.priors.items()]
    count = objective.observed.size
    with jax.enable_x64(True):
        predict, observed = objective.get_traced(), jnp.asarray(objective.observed)

        def model() -> None:
            theta = jnp.stack([numpyro.sample(name, prior) for name, prior in zip(names, priors, strict=True)])
            squares = jnp.sum((predict(theta, numpyro.prng_key()) - observed) ** 2)
            score = -0.5 * count * jnp.log(squares) if loss == 'likelihood' else -squares
            numpyro.factor('loss', score)

        guide = autoguide.AutoMultivariateNormal(model)
        optimizer = _load_inference('numpyro.optim').optax_to_numpyro(optax.adam(LEARNING_RATE))
        key, drawing = jax.random.split(jax.random.PRNGKey(random_state))
        fit = infer.SVI(model, guide, optimizer, infer.Trace_ELBO()).run(key, n_steps, progress_bar=False)
        draws = guide.sample_posterior(drawing, fit.params, sample_shape=(n_samples,))
    losses = np.asarray(fit.losses, dtype=float)
    samples = np.stack([np.asarray(draws[name], dtype=float) for name in names], axis=1)
    return samples, {'losses': losses}, bool(np.isfinite(losses[-1]))


def _check_differentiable(objective: _CalibrationObjective) -> None:
    """Raise an error for variational calibration without the tag `differentiable`."""
    system = objective.build([float(prior.median()) for prior in objective.priors.values()])
    if not _get_system_tags(system).differentiable:
        others = ', '.join(method for method in CalibrationMethodKind if method != CalibrationMethodKind.VARIATIONAL)
        error_msg = (
            f'Variational calibration differentiates runs, but {type(system).__name__} does not hold the tag '
            f'differentiable. Use one of the methods {others}, which do not need it.'
        )
        raise ValidationError(error_msg)


def _posterior_result(
    objective: _CalibrationObjective,
    loss: str,
    samples: Array,
    weights: Array,
    *,
    scoring: Mapping[str, Metric],
    diagnostics: dict[str, object],
    success: bool,
    random_state: int,
) -> CalibrationResult:
    """Return the result of a posterior method with its medians and covariance.

    It also holds the predictive check, which runs when it is first read.
    """
    estimate = np.asarray([_weighted_median(column, weights) for column in samples.T])
    covariance = np.atleast_2d(np.cov(samples.T, aweights=weights)) if len(samples) > 1 else None
    predictive = functools.partial(objective.get_predictive, samples, weights, loss, random_state)
    return _result(
        objective,
        estimate,
        covariance,
        success,
        scoring=scoring,
        samples={name: samples[:, index] for index, name in enumerate(objective.names)},
        weights=weights,
        diagnostics=diagnostics,
        predictive=predictive,
    )


def _result(
    objective: _CalibrationObjective,
    estimate: Array,
    covariance: Array | None,
    success: bool,
    *,
    scoring: Mapping[str, Metric],
    samples: dict[str, Array] | None = None,
    weights: Array | None = None,
    diagnostics: dict[str, object] | None = None,
    predictive: Callable[[], dict[str, object]] | None = None,
) -> CalibrationResult:
    """Return the result of a calibration at an estimate, with its scores.

    The scores are `nan` when there is no data point, as for a calibration on recorded draws of no scalar state.
    """
    simulated = objective.get_replayed(estimate) if objective.recorded is not None else objective.simulate(estimate)
    predicted = np.concatenate([simulated[path] for path in objective.series] or [np.zeros(0)])
    observed = objective.observed if objective.series else np.zeros(0)
    scores = {
        name: float(metric(observed, predicted)) if observed.size else float('nan') for name, metric in scoring.items()
    }
    return CalibrationResult(
        system=objective.build(estimate),
        estimates=dict(zip(objective.names, map(float, estimate), strict=True)),
        scores=scores,
        covariance=covariance,
        simulated=simulated,
        success=success,
        samples=samples,
        weights=weights,
        diagnostics=diagnostics or {},
        predictive_check=predictive,
    )


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags(), extras=frozenset({'inference'})))
def calibrate(
    system: SystemSource,
    data: Data | TrajectoryResult,
    bounds: Bounds,
    *,
    method: str = 'local',
    method_params: Mapping[str, object] | None = None,
    loss: str = 'squares',
    scoring: Mapping[str, Metric] | None = None,
    replicates: int = 1,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> CalibrationResult:
    """Return the fit of the model parameters of a system to observed time series.

    It searches the parameters within `bounds` for the run that best matches `data`, observed series such as the times
    and values of `'population.x'`, and returns a copy of the system with them. Every candidate is prepared with the
    data, so forcing in the data drives it and start values start it, runs through the data times, and is scored on the
    variables the data compare. A random system averages `replicates` runs with fixed seeds. A point method returns one
    estimate, and a method that samples the likely values returns their median with the samples. The scores of the fit
    compare the observed values with those the estimate simulates, as `scoring` of scikit-learn does. It fits the rates
    of an epidemic to case counts, the constants of a reaction to measured concentrations, and a predator and prey model
    to the pelts traded by trappers.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system, whose clones take the parameters through `set_params`, or a factory of systems, such as
            a system class, which takes them as keyword arguments.

        data:
            The observations and forcing, any input `as_dataset` takes, such as a mapping from state or observable
            path to its observed `(times, values)`, or a trajectory recorded with its draws for the loss `'events'`.
            States and observables over time compare, parameters drive, and `bindings` of the system change the roles.

        bounds:
            A mapping from a parameter of the system, such as `r` or the nested `growth__r`, to its `(low, high)` bounds
            or its SciPy prior. A pair reads as a uniform prior, and a point fit searches the pair or the central
            99.9% of the prior.

        method:
            How to search or sample. `'local'` is a local SciPy fit, with the covariance from the Jacobian of the
            residuals. `'global'` keeps the best of `n_trials` evaluations chosen by the seeded tree-structured Parzen
            estimator of Optuna, which copes with the rough losses of random runs. `'abc_smc'` samples by approximate
            Bayesian computation with pyabc, comparing summaries of every run with the observed ones, and stops after
            `max_simulations` runs. pyabc draws its particles from the global NumPy random state, so a run of ABC-SMC
            repeats only when the user seeds NumPy. `'mcmc'` draws `n_chains` chains of `n_samples` with numpyro, by
            NUTS through JAX for a system tagged `differentiable` with the Gaussian likelihood, and by an ensemble
            sampler otherwise. `'variational'` fits a normal posterior by numpyro over `n_steps` steps through JAX. A
            sampling method returns the samples, their medians as the estimates, and a check of at most 200 simulated
            draws at the data times.

        method_params:
            The settings of the method, or `None` for its defaults. `'local'` takes `initial`, the starting values of
            the parameters, `None` for the medians of their priors. `'global'` takes `n_trials`, 200 by default.
            `'abc_smc'` takes `n_samples`, the size of a population, 1000 by default, `max_simulations`, 20000 by
            default, and `summary`, the function from simulated or observed series by path to the summary statistics
            it compares, `None` for the concatenated series. `'mcmc'` takes `n_samples` per chain, 1000 by default,
            and `n_chains`, 4 by default. `'variational'` takes `n_samples`, the draws of the fitted posterior, 1000 by
            default, and `n_steps`, 2000 by default.

        loss:
            What scores a candidate, as the method allows. `'squares'` sums the squared gaps, `'likelihood'` is the
            Gaussian likelihood with an unknown variance, and `'events'` is the log-probability of the draws of a
            trajectory recorded with `simulate(..., record_draws=True)`, replayed under every candidate with
            `random_state`, the seed of the recorded run.

        scoring:
            The metrics of the fit by name, functions of the observed and the simulated values such as those of
            `sklearn.metrics`, or `None` for `r2_score`, `root_mean_squared_error`, `mean_absolute_error`, and
            `mean_absolute_percentage_error` as `r2`, `rmse`, `mae`, and `mape`.

        replicates:
            The number of runs averaged per evaluation.

        random_state:
            The seed or the generator of the seeds of the runs and of the method.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor of the runs of every evaluation
            and of the predictive check, and of the candidates of `'abc_smc'`, which then do not repeat.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The fitted system, the estimates, and the scores of the fit.

    Raises:
        MissingExtraError:
            The method is not `'local'` and the extra `inference` is not installed.

        ValidationError:
            The method, a setting of it, or the loss is unknown or they do not fit, there is no data, the replicates
            are bad, the scoring is no dict of metrics, the executor is unknown, or a bound is neither a pair nor a
            SciPy distribution or has a dotted path.

        ExperimentError:
            The system is a name.

    See Also:
        calibrate_individuals: Fits each individual to its own data.
        identifiability: Tells which parameters the data determine.
        posterior_coverage: Checks the intervals of a method that samples.

    Examples:
        >>> from skcomplex.core.experiments import calibrate
        >>> from sklearn.base import clone
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> trajectory = clone(system).set_params(growth__r=0.5).prepare().simulate(horizon=list(range(21)))
        >>> data = {'population.x': (trajectory.times, trajectory.get_values('population.x'))}
        >>> round(calibrate(system, data, {'growth__r': (0.1, 2.0)}).estimates['growth__r'], 2)
        0.5
    """
    with set_verbosity(verbose):
        _check_experiment(calibrate, _check_source(system))
        _check_settings(method, loss, data, bounds, replicates)
        settings = get_method_params('calibrate', method, method_params, METHOD_PARAMS)
        for name in COUNTS:
            if name in settings:
                _check_count(name, settings[name])
        metrics = get_metrics('calibrate', scoring, SCORING)
        check_executor(executor)
        priors = _check_priors(bounds)
        LOGGER.info('calibrate fits %s with the method %r.', ', '.join(priors), method)
        *seeds, method_seed, predictive_seed = get_seeds(random_state, replicates + 2)
        series, dataset = _get_observations(system, data, loss)
        objective = _CalibrationObjective(
            system,
            series,
            priors,
            data=dataset,
            seeds=seeds,
            random_state=random_state,
            recorded=data if loss == 'events' and isinstance(data, TrajectoryResult) else None,
            summary=settings.get('summary'),
            executor=executor,
        )
        if method == 'variational':
            _check_differentiable(objective)
        if method in {'mcmc', 'variational'}:
            for name, prior in priors.items():
                _numpyro_prior(name, prior)
        if method in {'abc_smc', 'mcmc', 'variational'}:
            if method == 'abc_smc':
                samples, weights, diagnostics = _fit_abc(
                    objective,
                    settings['n_samples'],
                    settings['max_simulations'],
                    method_seed,
                )
                success = True
            elif method == 'mcmc':
                samples, diagnostics, success = _fit_mcmc(
                    objective,
                    loss,
                    settings['n_samples'],
                    settings['n_chains'],
                    method_seed,
                )
                weights = np.full(len(samples), 1 / len(samples))
            else:
                samples, diagnostics, success = _fit_variational(
                    objective,
                    loss,
                    settings['n_samples'],
                    settings['n_steps'],
                    method_seed,
                )
                weights = np.full(len(samples), 1 / len(samples))
            return _posterior_result(
                objective,
                loss,
                samples,
                weights,
                scoring=metrics,
                diagnostics=diagnostics,
                success=success,
                random_state=predictive_seed,
            )
        if method == 'global':
            estimate = _fit_global(objective, loss, settings['n_trials'], method_seed)
            return _result(objective, estimate, objective.get_covariance(estimate, loss), True, scoring=metrics)
        start = np.asarray(
            [(settings['initial'] or {}).get(name, float(prior.median())) for name, prior in priors.items()],
            dtype=float,
        )
        estimate, success = _fit_local(objective, loss, start)
        return _result(objective, estimate, objective.get_covariance(estimate, loss), success, scoring=metrics)
