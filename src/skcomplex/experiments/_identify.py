"""Identify a system from series by SINDy, DMD, or a reservoir."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import keyword
import math
import re
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import xarray as xr
from sage.all__sagemath_symbolics import Expression, RealSet
from sklearn.base import TransformerMixin, clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from .._tags import ExperimentTags, Tags, carry_tags, check_compatible
from ..components.laws import DynamicLaw
from ..engine._utils import vector
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Data
from ..errors import ValidationError
from ..extras import load_extra
from ..systems import Element, Interaction, System, as_dataset
from ..types import Array, Call, ComplexArray
from ._utils import LOGGER, get_method_params, get_metrics, get_seeds, set_verbosity
from .types import Metric, ReservoirNodeProtocol

METHOD_PARAMS: dict[str, dict[str, object]] = {
    'sindy': {'degree': 2, 'threshold': 0.1, 'alpha': 0.05, 'discrete': False},
    'dmd': {'rank': None, 'dictionary': None, 'inputs': None},
    'reservoir': {
        'kind': 'next_generation',
        'delay': 2,
        'order': 2,
        'units': 300,
        'spectral_radius': 0.9,
        'leak': 1.0,
        'input_scaling': 0.5,
        'ridge': 1e-4,
        'standardize': True,
        'warmup': None,
    },
}
RESERVOIR_KINDS = ('next_generation', 'echo_state')
SCORING: dict[str, Metric] = {'r2': r2_score, 'rmse': root_mean_squared_error, 'mae': mean_absolute_error}
STEP_TOLERANCE = 1e-6
DIFFERENCE_POINTS = 3
MAP_POINTS = 2
ECHO_STATE_WARMUP = 100
SMALL_EXPONENT = 1e-12
RESERVED_NAMES = frozenset({'label', 'states', 'constants', 'n_members', 'space', 'on', 'bounds'})


class _SurrogateElement(Element):
    """Element of an identified system, with inputs bounded by the samples.

    Every input keeps to its range in the samples.
    """

    def __init__(
        self,
        label: str,
        *,
        states: Mapping[str, object] | None = None,
        constants: Mapping[str, object] | None = None,
        bounds: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(label, states=states, constants=constants)
        self.bounds = bounds

    def _get_hints(self) -> dict[str, object]:
        """Return the allowed values of every input, its range in the samples.

        The range is a closed interval. The argument `bounds` describes the values, so it is no value itself.
        """
        return {name: Annotated[float, RealSet.closed(*bounds)] for name, bounds in (self.bounds or {}).items()}


class _ReservoirStep:
    """Map of the variables and the memory of a reservoir over one sample."""

    def __init__(
        self,
        kind: str,
        node: ReservoirNodeProtocol,
        readout: ReservoirNodeProtocol,
        mean: Array,
        scale: Array,
    ) -> None:
        self.kind = kind
        self.node = node
        self.readout = readout
        self.mean = mean
        self.scale = scale

    def _set_memory(self, memory: Array) -> None:
        """Set the memory of the node."""
        if self.kind == 'next_generation':
            store = self.node.state['store']
            self.node.state = {**self.node.state, 'store': np.asarray(memory, dtype=float).reshape(store.shape)}
            return
        self.node.state = {'out': np.asarray(memory, dtype=float).copy()}

    def get_memory(self) -> Array:
        """Return the memory of the node as a flat array.

        It is the window of past inputs or the activities of the units.
        """
        if self.kind == 'next_generation':
            return np.asarray(self.node.state['store'], dtype=float).ravel()
        return np.asarray(self.node.state['out'], dtype=float).ravel()

    def initialize(self, variables: Array) -> None:
        """Initialize the node for the variables and clear its memory."""
        if not self.node.initialized:
            self.node.initialize(variables[None, :])
        self._set_memory(np.zeros_like(self.get_memory()))

    def get_features(self, values: Array) -> Array:
        """Return the features of the node driven by series of the variables."""
        return np.asarray(self.node.run((values - self.mean) / self.scale), dtype=float)

    def get_increments(self, features: Array) -> Array:
        """Return the increments the readout predicts from features."""
        if not len(features):
            return np.zeros((0, len(self.scale)))
        return np.asarray(self.readout.run(features), dtype=float) * self.scale

    def evaluate(self, t: float, *values: float) -> Array:
        """Return the variables and the memory one sample later, applying the readout once.

        Args:
            t:
                The time, which the map does not read.

            *values:
                The variables, then the memory.

        Returns:
            constants:
                The variables, then the memory, one sample later.
        """
        del t
        size = len(self.mean)
        variables = np.asarray(values[:size], dtype=float)
        self._set_memory(np.asarray(values[size:], dtype=float))
        features = np.asarray(self.node.step((variables - self.mean) / self.scale), dtype=np.float64)
        following = variables + np.asarray(self.readout.step(features), dtype=float) * self.scale
        return np.concatenate([following, self.get_memory()])


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags(), extras=frozenset({'learning'})))
def identify(
    data: Data | Sequence[Data],
    *,
    method: str = 'sindy',
    method_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    scoring: Mapping[str, Metric] | None = None,
    validation: float = 0.2,
    label: str = 'surrogate',
    random_state: int | np.random.Generator | None = None,
    verbose: int = 0,
) -> dict[str, Any]:
    """Return the system identified from series, with its scores.

    It fits a model of the change of the variables over one sample to the leading share of every run and scores its
    one-step predictions on the share held out at the end, as `cross_validate` of scikit-learn fits and scores an
    estimator. The model is a `System` of one element, labelled `label`, and one interaction whose laws are the fitted
    ones, so `result['system'].prepare().simulate(...)` runs it like a hand-written system. It finds the equations of a
    fluid flow, the modes of brain activity, and a model of a power demand from series alone.

    Read more in the user guide, under Analyse.

    Args:
        data:
            The series of one run, any input `as_dataset` takes, such as a trajectory, its dataset, or a mapping from
            variable to `(times, values)`, or a list of them for several runs. The spacing of the samples is that of
            the `time` coordinate, which must be even.

        method:
            How to identify the system. `'sindy'` is the sparse identification of nonlinear dynamics of PySINDy, which
            writes the rate of every variable as a sum of few monomials of the variables, such as `x' = -2 x`, and
            gives a system of rate laws that starts at the first sample of the first run. With `discrete=True` it
            writes the next sample of every variable as such a sum of the current sample, such as
            `x_(t+1) = 3.7 x_t - 3.7 x_t^2`, and gives a system of update laws that steps once per sample. `'dmd'` is
            the exact dynamic mode decomposition of PyDMD, which fits `g(t + dt) = A g(t) + B u(t)` and gives a system
            of the rate law `dg/dt = L g + M u` with the same map over one sample, starting at the first sample of the
            first run.
            `'reservoir'` fits the ridge readout of a reservoir of ReservoirPy from features of the recent past of the
            variables to their change over one sample, and gives a system of an update law that steps once per sample,
            holds the memory of the reservoir as states, and starts at the last sample of the last run, so a run of it
            is the forecast.

        method_params:
            The settings of the method, or `None` for its defaults. `'sindy'` takes `degree`, the highest degree of
            the monomials, 2 by default, `threshold`, the smallest kept coefficient, 0.1 by default, `alpha`, the
            ridge penalty, 0.05 by default, and `discrete`, whether it fits a map of one sample rather than rates,
            false by default. The threshold drops every coefficient below it in absolute value, so the default 0.1
            drops the damping terms of 0.1 of the examples of Brunton et al. (2016), and a smaller threshold keeps
            them. `'dmd'` takes `rank`, the rank of the truncated singular value
            decomposition, a number of modes, 0 for the optimal hard threshold, a share of the energy below 1, or
            `None` by default for every singular value, `dictionary`, a scikit-learn transformer that computes the
            observables `g` from the variables, such as `PolynomialFeatures(2)`, which is extended DMD, or `None` by
            default, and `inputs`, the variables that are control inputs `u`, each a constant of the element bounded
            by its range in the samples, or `None` by default. `'reservoir'` takes `kind`, `'next_generation'` by
            default for the variables at `delay` consecutive samples and their monomials of degree `order`, both 2 by
            default, or `'echo_state'` for `units` leaky tanh units, 300 by default, with random recurrent weights of
            spectral radius `spectral_radius`, 0.9 by default, leak rate `leak`, 1 by default, and input scale
            `input_scaling`, 0.5 by default. It also takes `ridge`, the penalty of the readout, 1e-4 by default,
            `standardize`, whether the reservoir reads standardized variables, true by default, and `warmup`, the first
            samples of every run left out of the fit while the memory fills, `None` by default for `delay` or 100.

        variables:
            The variables of the data, or `None` for every scalar state of a trajectory and every variable of other
            data. The inputs of `'dmd'` join them when they are not listed.

        scoring:
            The metrics of the one-step predictions on the held-out samples by name, functions of the observed and the
            predicted values such as those of `sklearn.metrics`, or `None` for `r2_score`, `root_mean_squared_error`,
            and `mean_absolute_error` as `r2`, `rmse`, and `mae`. The values are the rates for `'sindy'`, estimated
            by finite differences, the next samples for `'sindy'` with `discrete=True`, and the changes over one
            sample for the other methods.

        validation:
            The share of the samples of every run held out at its end for the scores, from 0 to below 1. With 0 every
            sample is fitted and the scores are NaN.

        label:
            The label of the element of the identified system. The interaction is labelled `<label>_dynamics`.

        random_state:
            The seed of the random weights of an echo state network.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            A dict, as `cross_validate` returns. `system` is the identified system, `labels` the variables or
            observables its states hold, `states` the names of the states of its element, and `score_<name>` the
            score of every metric. `'sindy'` adds `features`, the candidate monomials, and `coefficients`, one row
            per state and one column per monomial. `'dmd'` adds the continuous `eigenvalues` `ln(mu) / dt` of the
            eigenvalues `mu` of `A`, the `modes`, one column per mode, their `amplitudes` at the last sample, the
            matrices `generator` `L`, `input_generator` `M`, `operator` `A`, and `input_matrix` `B`, the fitted
            `dictionary`, and `inputs`, the names of the constants that hold the inputs. `'reservoir'` adds the
            fitted ReservoirPy `node` and its ridge `readout`, and the `mean` and `scale` that standardize the
            variables.

    Raises:
        MissingExtraError:
            The extra `learning` is not installed.

        ValidationError:
            The method, a setting, the scoring, the validation share, or `verbose` is not valid, no run is given, a run
            has no even times, the runs differ in variables or step, an input is not a variable, or no training sample
            is left after the warmup.

        TagError:
            The system behind a trajectory does not fit the tags of the experiment.

    See Also:
        calibrate: Fits the constants of a known system to series.

    Examples:
        >>> from itertools import accumulate
        >>> from skcomplex.experiments import identify
        >>> logistic = list(accumulate(range(299), lambda x, _: 3.7 * x * (1 - x), initial=0.3))
        >>> result = identify({'x': (list(range(300)), logistic)}, method_params={'discrete': True})
        >>> result['features'][1:], result['coefficients'][0, 1:].round(3).tolist()
        (['x', 'x^2'], [3.7, -3.7])
    """
    with set_verbosity(verbose):
        settings = get_method_params('identify', method, method_params, METHOD_PARAMS)
        metrics = get_metrics('identify', scoring, SCORING)
        _check_validation(validation)
        runs = _get_runs(data)
        for run in runs:
            if isinstance(run, TrajectoryResult):
                check_compatible(identify, run.problem.system)
        if method == 'dmd':
            inputs = list(settings['inputs'] or ())
            added = [name for name in inputs if name not in (variables or ())]
            variables = None if variables is None else [*variables, *added]
        series, labels, step = _read_series(runs, variables, method)
        LOGGER.info('identify fits %r to %d runs of %d variables.', method, len(series), len(labels))
        if method == 'sindy':
            result, observed, predicted = _identify_sparse(
                series,
                labels,
                step,
                validation=validation,
                label=label,
                settings=settings,
            )
        elif method == 'dmd':
            result, observed, predicted = _identify_modes(
                series,
                labels,
                step,
                validation=validation,
                label=label,
                settings=settings,
            )
        else:
            seed = get_seeds(random_state, 1)[0]
            result, observed, predicted = _identify_reservoir(
                series,
                labels,
                validation=validation,
                label=label,
                settings=settings,
                random_state=seed,
            )
        for name, metric in metrics.items():
            score = float(metric(observed, predicted)) if len(observed) else math.nan
            result[f'score_{name}'] = score
            LOGGER.info('identify scores %s = %.6g on the held-out samples.', name, score)
        return result


def _check_validation(validation: float) -> None:
    """Raise an error for a validation share outside `[0, 1)`."""
    if not 0.0 <= validation < 1.0:
        error_msg = f'The validation share must lie in [0, 1), but got {validation}.'
        raise ValidationError(error_msg)


def _get_runs(data: Data | Sequence[Data]) -> list[TrajectoryResult | xr.Dataset]:
    """Return the runs of the data, each a trajectory or a dataset.

    A list or a tuple holds several runs, and any other data is one run.
    """
    items = list(data) if isinstance(data, list | tuple) else [data]
    return [item if isinstance(item, TrajectoryResult) else as_dataset(item) for item in items]


def _get_step(times: Array, labels: list[str], index: int, method: str) -> float:
    """Return the even spacing of the times of a run.

    Args:
        times:
            The times of the samples of the run.

        labels:
            The labels of the values of the run, named in the error.

        index:
            The position of the run among the runs, named in the error.

        method:
            The method of the identification, named in the error.

    Returns:
        step:
            The time between two samples of the run.

    Raises:
        ValidationError:
            The run has fewer than two samples or uneven times, named with the method.
    """
    steps = np.diff(times)
    if steps.size == 0 or not np.allclose(steps, steps[0], rtol=STEP_TOLERANCE, atol=0.0):
        error_msg = (
            f'The run {index} of {labels} is not sampled at even times with at least two samples, which the method '
            f'{method!r} needs. Give data at evenly spaced times, such as a run simulated with `horizon=np.arange(n) '
            '* step`.'
        )
        raise ValidationError(error_msg)
    return float(steps[0])


def _read_run(
    run: TrajectoryResult | xr.Dataset,
    variables: Sequence[str] | None,
    index: int,
    method: str,
) -> tuple[Array, list[str], float]:
    """Return the values of a run, their labels, and the time between samples.

    A vector variable gives one column per component, labelled `name[i]`.

    Args:
        run:
            The run, a trajectory or a dataset.

        variables:
            The variables of the run, or `None` for every scalar state of a trajectory and every variable of a
            dataset.

        index:
            The position of the run among the runs, named in the errors.

        method:
            The method of the identification, named in the errors.

    Returns:
        read:
            The values of the run, one column per label, their labels, and the time between samples.

    Raises:
        ValidationError:
            The data have no `time` coordinate, lack a variable, or are not sampled at even times.
    """
    columns, labels = [], []
    if isinstance(run, TrajectoryResult):
        states = run.problem.states
        names = list(variables) if variables is not None else [n for n in states.names if states.get_entry(n).size == 1]
        times = np.asarray(run.times, dtype=float)
        read = [np.asarray(run.get_values(name), dtype=float) for name in names]
    else:
        if 'time' not in run.coords:
            error_msg = (
                f'The run {index} has no `time` coordinate. Give its values over time, such as `(times, values)`.'
            )
            raise ValidationError(error_msg)
        names = list(variables) if variables is not None else [str(name) for name in run.data_vars]
        missing = [name for name in names if name not in run.data_vars]
        if missing:
            error_msg = (
                f'The run {index} has no variable {", ".join(missing)}. It has {", ".join(map(str, run.data_vars))}.'
            )
            raise ValidationError(error_msg)
        times = np.asarray(run['time'].values, dtype=float)
        read = [np.asarray(run[name].transpose('time', ...).values, dtype=float) for name in names]
    for name, array in zip(names, read, strict=True):
        values = array.reshape(len(times), -1)
        columns.append(values)
        labels.extend([name] if values.shape[1] == 1 else [f'{name}[{column}]' for column in range(values.shape[1])])
    return np.concatenate(columns, axis=1), labels, _get_step(times, labels, index, method)


def _read_series(
    runs: Sequence[TrajectoryResult | xr.Dataset],
    variables: Sequence[str] | None,
    method: str,
) -> tuple[list[Array], list[str], float]:
    """Return the values of every run, their labels, and the step.

    Args:
        runs:
            The runs, each a trajectory or a dataset.

        variables:
            The variables of every run, or `None` for every scalar state of a trajectory and every variable of a
            dataset.

        method:
            The method of the identification, named in the errors.

    Returns:
        read:
            The values of every run, their labels, and the time between samples.

    Raises:
        ValidationError:
            No run is given, or the runs differ in variables or step.
    """
    read = [_read_run(run, variables, index, method) for index, run in enumerate(runs)]
    if not read:
        error_msg = 'No series is given. Pass a trajectory, a dataset, or a list of them.'
        raise ValidationError(error_msg)
    labels, steps = read[0][1], [step for _, _, step in read]
    if any(found != labels for _, found, _ in read) or not np.allclose(steps, steps[0], rtol=STEP_TOLERANCE):
        error_msg = (
            f'The series have the variables {[found for _, found, _ in read]} and the steps {steps}. Give series of '
            'the same variables sampled at the same step.'
        )
        raise ValidationError(error_msg)
    return [values for values, _, _ in read], labels, steps[0]


def _split(series: list[Array], validation: float) -> tuple[list[Array], list[Array]]:
    """Return the leading training and trailing held-out samples of every series.

    The held-out samples start at the last training sample, so they hold the pairs of the held-out share.
    """
    cuts = [len(values) - math.floor(validation * (len(values) - 1)) for values in series]
    training = [values[:cut] for values, cut in zip(series, cuts, strict=True)]
    return training, [values[cut - 1 :] for values, cut in zip(series, cuts, strict=True)]


def _join(parts: Sequence[npt.ArrayLike], columns: int) -> Array:
    """Return the rows of every array as one array, with no row when none has one."""
    rows = [np.asarray(part, dtype=float).reshape(-1, columns) for part in parts]
    return np.concatenate(rows) if rows else np.zeros((0, columns))


def _identifier(text: str) -> str:
    """Return a valid state name made from a label.

    It is neither a keyword nor a name an element reserves.
    """
    cleaned = re.sub(r'\W+', '_', text).strip('_') or 'v'
    cleaned = f'v_{cleaned}' if cleaned[0].isdigit() else cleaned
    return f'{cleaned}_' if keyword.iskeyword(cleaned) or cleaned in RESERVED_NAMES else cleaned


def _state_names(labels: Sequence[str]) -> list[str]:
    """Return distinct state names of the variables.

    A name is the end of a dotted label, or the whole label when those clash.
    """
    short = [_identifier(label.rpartition('.')[2]) for label in labels]
    if len(set(short)) == len(short):
        return short
    full = [_identifier(label) for label in labels]
    return full if len(set(full)) == len(full) else [f'{name}_{index}' for index, name in enumerate(full)]


def _symbols_of(s: SimpleNamespace, names: Sequence[str]) -> list[Expression]:
    """Return the symbols of the named states of the namespace of an element, in order."""
    return [getattr(s, name) for name in names]


def _get_element_laws(
    s: SimpleNamespace,
    *,
    label: str,
    laws: Callable[[SimpleNamespace], list[DynamicLaw]],
) -> list[DynamicLaw]:
    """Return the laws of the namespace of one element, read by its label."""
    return laws(s.get_value(label))


def _build_system(
    label: str,
    initial: Mapping[str, float],
    laws: Callable[[SimpleNamespace], list[DynamicLaw]],
    inputs: Mapping[str, tuple[float, tuple[float, float]]] | None = None,
) -> System:
    """Return the system of one element and the interaction of its laws.

    Args:
        label:
            The label of the element. The interaction is labelled `<label>_dynamics`.

        initial:
            The initial value of every state, by state name.

        laws:
            The function that returns the laws from the namespace of the interaction, whose `target` is the element.

        inputs:
            The initial value and the range of every control input by name, or `None`.

    Returns:
        system:
            The system, whose time follows from its laws, continuous for rates and discrete for updates.
    """
    controls = {name: value for name, (value, _) in (inputs or {}).items()}
    bounds = {name: bounds for name, (_, bounds) in (inputs or {}).items()}
    element = _SurrogateElement(label, states=dict(initial), constants=controls or None, bounds=bounds)
    interaction = Interaction(f'{label}_dynamics', laws=functools.partial(_get_element_laws, label=label, laws=laws))
    return System(components=[element, interaction])


def _identify_sparse(
    series: list[Array],
    labels: list[str],
    dt: float,
    *,
    validation: float,
    label: str,
    settings: Mapping[str, Any],
) -> tuple[dict[str, Any], Array, Array]:
    """Return the result of SINDy, and the held-out observed and predicted rates."""
    states = _state_names(labels)
    training, held = _split(series, validation)
    sindy = load_extra('pysindy', 'learning', 'identify')
    discrete = bool(settings['discrete'])
    fitted = (sindy.DiscreteSINDy if discrete else sindy.SINDy)(
        optimizer=sindy.STLSQ(threshold=settings['threshold'], alpha=settings['alpha']),
        feature_library=sindy.PolynomialLibrary(degree=settings['degree']),
    ).fit(training, t=dt, feature_names=states)
    coefficients = np.asarray(fitted.coefficients(), dtype=float)
    powers = np.asarray(fitted.feature_library.powers_, dtype=int)
    system = _build_system(
        label,
        dict(zip(states, map(float, series[0][0]), strict=True)),
        _get_sparse_laws(states, coefficients, powers, 'update' if discrete else 'rate'),
    )
    if discrete:
        pairs = [values for values in held if len(values) >= MAP_POINTS]
        observed = _join([values[1:] for values in pairs], len(states))
        predicted = _join([fitted.predict(values[:-1]) for values in pairs], len(states))
    else:
        usable = [values for values in held if len(values) >= DIFFERENCE_POINTS]
        observed = _join([fitted.differentiation_method(values, dt) for values in usable], len(states))
        predicted = _join([fitted.predict(values) for values in usable], len(states))
    result = {
        'system': system,
        'labels': labels,
        'states': states,
        'features': [str(name) for name in fitted.get_feature_names()],
        'coefficients': coefficients,
    }
    return result, observed, predicted


def _get_sparse_laws(
    names: Sequence[str],
    coefficients: Array,
    powers: npt.NDArray[np.int_],
    field: str = 'rate',
) -> Callable[[SimpleNamespace], list[DynamicLaw]]:
    """Return the function that gives one rate law, or update law of a map, per state.

    Every law is the sum of the monomials of nonzero coefficients.
    """

    def laws(element: SimpleNamespace) -> list[DynamicLaw]:
        """Return the sparse laws."""
        symbols = _symbols_of(element, names)
        terms = [
            np.prod([item ** int(power) for item, power in zip(symbols, row, strict=True) if power], initial=1)
            for row in powers
        ]
        rates = [
            sum(float(value) * term for value, term in zip(row, terms, strict=True) if value) for row in coefficients
        ]
        return [DynamicLaw(target=item, **{field: rate}) for item, rate in zip(symbols, rates, strict=True)]

    return laws


def _identify_modes(
    series: list[Array],
    labels: list[str],
    dt: float,
    *,
    validation: float,
    label: str,
    settings: Mapping[str, Any],
) -> tuple[dict[str, Any], Array, Array]:
    """Return the result of DMD, and the held-out observed and predicted changes."""
    inputs = list(settings['inputs'] or ())
    missing = sorted(set(inputs) - set(labels))
    if missing:
        error_msg = f'The inputs {missing} are not variables of the series, which are {labels}.'
        raise ValidationError(error_msg)
    kept = [index for index, name in enumerate(labels) if name not in inputs]
    columns = [labels.index(name) for name in inputs]
    variables = [values[:, kept] for values in series]
    controls = [values[:, columns] for values in series]
    dictionary = settings['dictionary']
    fitted = None if dictionary is None else clone(dictionary).fit(np.concatenate(variables))
    lifted, lifted_labels, states = _lift(variables, [labels[index] for index in kept], fitted)
    training, held = _split(lifted, validation)
    driven, driven_held = _split(controls, validation)
    before = np.concatenate([values[:-1] for values in training]).T
    after = np.concatenate([values[1:] for values in training]).T
    applied = np.concatenate([values[:-1] for values in driven]).T
    operator, input_matrix, modes, multipliers = _fit_operators(before, after, applied, settings['rank'])
    eigenvalues: ComplexArray = np.asarray(np.log(multipliers) / dt, dtype=complex)
    generator = np.real(modes @ np.diag(eigenvalues) @ np.linalg.pinv(modes))
    input_generator = _get_input_generator(modes, multipliers, eigenvalues, input_matrix, dt)
    names = [f'{name}_input' if name in states else name for name in _state_names(inputs)]
    joined = np.concatenate(controls)
    declared = {
        name: (float(controls[0][0, index]), (float(joined[:, index].min()), float(joined[:, index].max())))
        for index, name in enumerate(names)
    }
    system = _build_system(
        label,
        dict(zip(states, map(float, lifted[0][0]), strict=True)),
        _get_linear_laws(states, names, np.hstack([generator, input_generator])),
        declared,
    )
    change = operator - np.eye(len(operator))
    observed = _join([np.diff(values, axis=0) for values in held], len(states))
    predicted = _join(
        [
            values[:-1] @ change.T + applied_held[:-1] @ input_matrix.T
            for values, applied_held in zip(held, driven_held, strict=True)
        ],
        len(states),
    )
    last_state = np.asarray(lifted[-1][-1], dtype=complex)
    result = {
        'system': system,
        'labels': lifted_labels,
        'states': states,
        'eigenvalues': eigenvalues,
        'modes': modes,
        'amplitudes': np.linalg.lstsq(modes, last_state, rcond=None)[0],
        'generator': generator,
        'input_generator': input_generator,
        'operator': operator,
        'input_matrix': input_matrix,
        'dictionary': fitted,
        'inputs': names,
    }
    return result, observed, predicted


def _lift(
    series: list[Array],
    labels: list[str],
    fitted: TransformerMixin | None,
) -> tuple[list[Array], list[str], list[str]]:
    """Return the series, labels, and state names of the observables.

    Without a dictionary, the observables are the variables.
    """
    names = _state_names(labels)
    if fitted is None:
        return series, labels, names
    lifted = [np.asarray(fitted.transform(values), dtype=float) for values in series]
    found = [str(name) for name in fitted.get_feature_names_out(labels)]
    return lifted, found, _state_names([str(name) for name in fitted.get_feature_names_out(names)])


def _fit_operators(
    before: Array,
    after: Array,
    controls: Array,
    rank: float | None,
) -> tuple[Array, Array, ComplexArray, ComplexArray]:
    """Return the matrices `A` and `B`, the modes, and the eigenvalues of PyDMD.

    Args:
        before:
            The states before every pair of samples, one column per pair.

        after:
            The states after every pair of samples, one column per pair.

        controls:
            The inputs of every pair of samples, one column per pair and one row per input.

        rank:
            The rank of the truncated singular value decomposition, or `None` to keep every singular value.

    Returns:
        operators:
            The matrices `A` and `B`, the modes, and the eigenvalues of `A`.
    """
    svd_rank = -1 if rank is None else rank
    pydmd = load_extra('pydmd', 'learning', 'identify')
    if not len(controls):
        fitted = pydmd.DMD(svd_rank=svd_rank, exact=True).fit(before, after)
        modes = np.asarray(fitted.modes, dtype=complex)
        eigenvalues = np.asarray(fitted.eigs, dtype=complex)
        operator = np.real(modes @ np.diag(eigenvalues) @ np.linalg.pinv(modes))
        return operator, np.zeros((len(before), 0)), modes, eigenvalues
    rank_with_inputs = svd_rank + len(controls) if svd_rank >= 1 else svd_rank
    fitted = pydmd.DMDc(svd_rank=svd_rank, svd_rank_omega=rank_with_inputs, lag=before.shape[1])
    fitted.fit(np.hstack([before, after]), controls)
    basis = np.asarray(fitted.basis)
    operator = np.real(basis @ np.asarray(fitted.operator.as_numpy_array) @ basis.conj().T)
    modes = np.asarray(fitted.modes, dtype=complex)
    return operator, np.real(np.asarray(fitted.B)), modes, np.asarray(fitted.eigs, dtype=complex)


def _get_input_generator(
    modes: ComplexArray,
    multipliers: ComplexArray,
    eigenvalues: ComplexArray,
    input_matrix: Array,
    dt: float,
) -> Array:
    """Return the matrix `M` of the rate law that gives the matrix `B`.

    The flow of the rate law over a sample under a held input gives `B`.
    """
    slow = np.abs(eigenvalues) * dt < SMALL_EXPONENT
    safe = np.where(slow, 1.0, eigenvalues)
    weights = np.where(slow, dt, (multipliers - 1.0) / safe)
    integral = np.real(modes @ np.diag(weights) @ np.linalg.pinv(modes))
    return np.linalg.lstsq(integral, input_matrix, rcond=None)[0]


def _get_linear_laws(
    names: Sequence[str],
    inputs: Sequence[str],
    matrix: Array,
) -> Callable[[SimpleNamespace], list[DynamicLaw]]:
    """Return the function that gives the rate law `dg/dt = L g + M u`."""

    def laws(element: SimpleNamespace) -> list[DynamicLaw]:
        """Return the matrix rate law."""
        symbols = _symbols_of(element, names)
        read = [*symbols, *_symbols_of(element, inputs)]
        rows = [sum(float(value) * item for value, item in zip(row, read, strict=True) if value) for row in matrix]
        return [DynamicLaw(target=vector(symbols), rate=vector(rows))]

    return laws


def _identify_reservoir(
    series: list[Array],
    labels: list[str],
    *,
    validation: float,
    label: str,
    settings: Mapping[str, Any],
    random_state: int,
) -> tuple[dict[str, Any], Array, Array]:
    """Return the result of a reservoir, and its held-out changes and predictions.

    Args:
        series:
            The values of every run, one column per label.

        labels:
            The labels of the columns of the values.

        validation:
            The share of the samples of every run held out at its end.

        label:
            The label of the identified system.

        settings:
            The settings of the reservoir, such as its kind, its size, and its warmup.

        random_state:
            The seed of the random weights of an echo state network.

    Returns:
        identified:
            The result of the reservoir by name, the held-out changes of the values, and their predictions.

    Raises:
        ValidationError:
            The kind of reservoir is unknown, or no training sample is left after the warmup.
    """
    kind = settings['kind']
    if kind not in RESERVOIR_KINDS:
        error_msg = f'The reservoir kind {kind!r} is unknown. Choose one of {RESERVOIR_KINDS}.'
        raise ValidationError(error_msg)
    nodes = load_extra('reservoirpy.nodes', 'learning', 'identify')
    if kind == 'next_generation':
        node = nodes.NVAR(delay=settings['delay'], order=settings['order'], strides=1)
    else:
        node = nodes.Reservoir(
            units=settings['units'],
            sr=settings['spectral_radius'],
            lr=settings['leak'],
            input_scaling=settings['input_scaling'],
            seed=random_state,
        )
    training, _ = _split(series, validation)
    joined = np.concatenate(training)
    deviation = joined.std(axis=0)
    standardize = settings['standardize']
    step = _ReservoirStep(
        kind,
        node,
        nodes.Ridge(ridge=settings['ridge']),
        joined.mean(axis=0) if standardize else np.zeros(joined.shape[1]),
        np.where(deviation > 0, deviation, 1.0) if standardize else np.ones(joined.shape[1]),
    )
    default_warmup = settings['delay'] if kind == 'next_generation' else ECHO_STATE_WARMUP
    skipped = default_warmup if settings['warmup'] is None else settings['warmup']
    features = []
    for values in series:
        step.initialize(values[0])
        features.append(step.get_features(values[:-1]))
    cuts = [len(values) - 1 for values in training]
    inputs = [found[skipped:cut] for found, cut in zip(features, cuts, strict=True)]
    targets = [np.diff(values, axis=0)[skipped:] for values in training]
    if not sum(len(item) for item in inputs):
        error_msg = f'No training sample is left after the warmup of {skipped} samples. Give longer series.'
        raise ValidationError(error_msg)
    step.readout.fit(np.concatenate(inputs), np.concatenate(targets) / step.scale)
    observed = _join(
        [np.diff(values, axis=0)[cut:] for values, cut in zip(series, cuts, strict=True)],
        len(labels),
    )
    predicted = _join(
        [step.get_increments(found[cut:]) for found, cut in zip(features, cuts, strict=True)],
        len(labels),
    )
    memory = step.get_memory()
    states = _state_names([*labels, *(f'memory[{index}]' for index in range(len(memory)))])
    last_state = [*map(float, series[-1][-1]), *map(float, memory)]
    system = _build_system(label, dict(zip(states, last_state, strict=True)), _get_reservoir_laws(states, step))
    result = {
        'system': system,
        'labels': labels,
        'states': states,
        'node': step.node,
        'readout': step.readout,
        'mean': step.mean,
        'scale': step.scale,
    }
    return result, observed, predicted


def _get_reservoir_laws(names: Sequence[str], step: _ReservoirStep) -> Callable[[SimpleNamespace], list[DynamicLaw]]:
    """Return the function that gives the update law of every state.

    The law calls the reservoir map once.
    """

    def laws(element: SimpleNamespace) -> list[DynamicLaw]:
        """Return the update law."""
        symbols = _symbols_of(element, names)
        return [DynamicLaw(target=vector(symbols), update=Call(step.evaluate, tuple(symbols)))]

    return laws
