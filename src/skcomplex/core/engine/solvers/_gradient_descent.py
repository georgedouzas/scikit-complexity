"""Define the gradient descent solver."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..._tags import SolverTags, Tags
from ...enums import FormKind, OptimizerKind
from ...errors import SolverError, ValidationError
from ...types import Array, Observable
from ..backends import JaxBackend
from ..problems._learning_problem import OPTIMIZERS, SETTING_DOMAINS, SOLVER_PATH, LearningProblem
from ..types import TracedArray
from ._base import BaseSolver
from ._structure_state import StructureState

DATA_KEYS = ('values', 'weights', 'times')
MIN_DIMENSIONS = 2
PRECISIONS = ('float64', 'float32')


type Batch = tuple[tuple[TracedArray, ...], TracedArray]
type Unroll = Callable[[TracedArray, tuple[TracedArray, ...]], TracedArray]


class GradientDescentSolver(BaseSolver[LearningProblem]):
    """A solver that trains the parameters of a nested system by gradient steps.

    A system that has this solver trains its nested system `system` instead of running laws of its own. Every unit of
    time is one epoch on JAX and Optax. The solver shuffles the sequences of the dataset, splits them into batches, and
    for every batch runs the nested system over each sequence, writing the values of the dataset into its parameters
    before every inner step. The loss is the weighted mean of the loss observable over the steps, its gradient comes
    from `jax.value_and_grad`, and an Optax optimizer updates the trained parameters. Backpropagation through time stops
    every `truncation` steps. The settings of the optimizer are parameters of the learning problem, such as
    `solver.learning_rate`, so a schedule of `simulate` changes them between epochs. The mean loss of every epoch and
    each metric are recorded as reporters, such as `solver/loss`. It trains a recurrent network on text, a model of an
    epidemic on case counts, and a controller of a pendulum.

    Read more in the user guide, under Solvers.

    Args:
        system:
            The path of the nested system whose parameters the solver trains, such as `'net'`.

        trained:
            The dotted paths of the parameters of the nested system to train, such as `readout.W`.

        loss:
            The observable of the nested system whose weighted mean over the steps of a batch is minimized.

        data:
            The dict of the sequences of the parameters of the nested system that set its inputs and targets at every
            step. Its key `values` maps the dotted path of a parameter, such as `inputs.x`, to an array of shape
            `(sequences, steps)` followed by the shape of the parameter, and at step `k` of sequence `i` the parameter
            takes its value at `[i, k]` before the laws of the step run, every sequence starting from the initial
            values of the system. Its key `weights` holds the weights of the steps in the loss and in every metric, an
            array of shape `(sequences, steps)` or a mapping from the label of the loss or of a metric to such an
            array, equal weights by default. Its key `times` holds the increasing positive times of the ends of the
            inner steps of a system of ordinary differential equations, `1, 2, ...` by default.

        optimizer:
            The name of the optimizer, one of `OptimizerKind`, `'sgd'`, `'momentum'`, `'rmsprop'`, or `'adam'`.

        optimizer_params:
            The settings of the optimizer, or `None` for the defaults. Every optimizer takes `learning_rate`, `1e-3` by
            default, `'momentum'` also `momentum`, `0.9` by default, `'rmsprop'` also `beta2`, the decay of the mean
            squared gradient, `0.999` by default, and `'adam'` also `beta1`, the decay of the mean gradient, `0.9` by
            default, and `beta2`. A learning rate is at least 0, and the other settings lie in `[0, 1)`.

        batch_size:
            The number of sequences of a batch.

        truncation:
            The number of inner steps the gradient flows back through the inner states, or `None` for the whole run. A
            truncation of 1 holds the previous inner states as constant inputs, as Elman's original training does.

        metrics:
            The observables of the nested system recorded at the end of every epoch.

        precision:
            `'float64'` to compute in double precision, inside `jax.enable_x64(True)`, so the unrolled runs agree with
            NumPy within 1e-10, or `'float32'` for speed.

    Attributes:
        theta_:
            The trained parameters after the last epoch, as a JAX array.

        optimizer_state_:
            The state of the Optax optimizer, such as the moments of Adam.

    Raises:
        ValidationError:
            The precision or the optimizer or a key of `optimizer_params` is unknown, a setting lies outside its
            domain, the batch size or the truncation is not a positive integer, no nested system or parameter is
            trained, the data is no dict, holds an unknown key or no values, or the loss or a metric has the wrong type
            or label.

    See Also:
        GradientFlowSolver: Follows the slope of an objective without data.

    Examples:
        >>> from skcomplex.core.engine.solvers import GradientDescentSolver
        >>> from skcomplex.core.types import Observable
        >>> data, loss = {'values': {'inputs.x': [[[0.0]], [[1.0]]]}}, Observable('error', 0)
        >>> GradientDescentSolver(system='net', trained=['W'], loss=loss, data=data).optimizer
        'adam'
    """

    problem_: LearningProblem
    theta_: TracedArray
    optimizer_state_: optax.OptState

    def __init__(
        self,
        *,
        system: str | None = None,
        trained: Sequence[str] = (),
        loss: Observable | None = None,
        data: Mapping[str, object] | None = None,
        optimizer: str = 'adam',
        optimizer_params: Mapping[str, float] | None = None,
        batch_size: int = 32,
        truncation: int | None = None,
        metrics: Sequence[Observable] = (),
        precision: str = 'float64',
    ) -> None:
        super().__init__()
        self.system = system
        self.trained = trained
        self.loss = loss
        self.data = data
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.batch_size = batch_size
        self.truncation = truncation
        self.metrics = metrics
        self.precision = precision

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'learning by gradient steps',
                time=frozenset({'discrete'}),
                space=frozenset({'none'}),
                law_forms=frozenset({'map'}),
                orders=frozenset({'integer'}),
                stepwise=True,
            ),
        )

    def _get_optimizer(self) -> tuple[optax.GradientTransformation, dict[str, str]]:
        """Return the Optax optimizer and the names of its hyperparameters.

        The optimizer reads its hyperparameters from the parameters of the problem. The names map every
        hyperparameter of the Optax optimizer to the setting that sets it.
        """
        name = self.optimizer
        names = {'learning_rate': 'learning_rate'}
        if name == OptimizerKind.MOMENTUM:
            names['momentum'] = 'momentum'
        elif name == OptimizerKind.RMSPROP:
            names['decay'] = 'beta2'
        elif name == OptimizerKind.ADAM:
            names.update(b1='beta1', b2='beta2')
        factory = {OptimizerKind.RMSPROP: optax.rmsprop, OptimizerKind.ADAM: optax.adam}.get(
            OptimizerKind(name),
            optax.sgd,
        )
        values = self._get_hyperparameters(self.problem_.initial_parameters)
        optimizer = optax.inject_hyperparams(factory)(**{key: values[item] for key, item in names.items()})
        return optimizer, names

    def _get_hyperparameters(self, p: Array) -> dict[str, float]:
        """Return the hyperparameters of the optimizer in a parameter vector, by name."""
        layout = self.problem_.parameters
        return {name: float(p[layout.get_entry(path).start]) for name, path in self.problem_.hyperparameters.items()}

    def _get_inner_indices(self) -> TracedArray:
        """Return the indices of the trained parameters in the states of the inner problem."""
        inner = self.problem_.inner
        if inner is None:
            error_msg = 'The learning problem holds no inner problem. Compile a system that trains.'
            raise SolverError(error_msg)
        indices = [
            np.arange(entry.start, entry.start + entry.size)
            for entry in (inner.states.get_entry(name) for name in self.problem_.trained)
        ]
        return jnp.asarray(np.concatenate(indices))

    def _get_data(self) -> tuple[tuple[slice, ...], tuple[Array, ...], dict[str, Array]]:
        """Return the parameter slices the dataset sets, its values, and the step weights.

        The values are flattened per step.
        """
        inner = self.problem_.inner
        if inner is None:
            error_msg = 'The learning problem holds no inner problem. Compile a system that trains.'
            raise SolverError(error_msg)
        data = cast(Mapping[str, Array], cast(Mapping[str, object], self.data)['values'])
        sequences, steps = self.problem_.shape
        slices = tuple(inner.parameters.locate(path)[1] for path in data)
        values = tuple(np.asarray(array, dtype=float).reshape(sequences, steps, -1) for array in data.values())
        weighted = cast(Mapping[str, object], self.data).get('weights')
        given = weighted if isinstance(weighted, Mapping) else {'loss': weighted}
        labels = ['loss', *(item.label for item in self.metrics)]
        ones = np.ones((sequences, steps))
        weights = {
            label: np.asarray(given[label], dtype=float) if given.get(label) is not None else ones for label in labels
        }
        return slices, values, weights

    def _get_inputs_of(self, p: TracedArray, slices: tuple[slice, ...], step: tuple[TracedArray, ...]) -> TracedArray:
        """Return a parameter vector with the values of the dataset at one inner step.

        The values are written into the vector.
        """
        for where, value in zip(slices, step, strict=True):
            p = p.at[where].set(value)
        return p

    def _get_advanced(self, t: TracedArray, t1: TracedArray, x: TracedArray, p: TracedArray) -> TracedArray:
        """Return the inner state after one inner step.

        The step is an update or the solution of the ODE over the step.
        """
        function = self.problem_.step
        if function is None:
            error_msg = 'The learning problem holds no JAX function of its inner problem.'
            raise SolverError(error_msg)
        inner = self.problem_.inner
        form = inner.form if inner is not None else FormKind.ODE
        return JaxBackend.advance(function, t, t1, x, p, form=form)

    def _unroll(self) -> Unroll:
        """Return the function that gives every measure of one sequence.

        It takes the trained parameters and the values of the sequence. The function returns one row per inner step and
        one column per measure, the loss first.
        """
        problem = self.problem_
        inner = problem.inner
        if inner is None:
            error_msg = 'The learning problem holds no inner problem. Compile a system that trains.'
            raise SolverError(error_msg)
        indices, slices = self._get_inner_indices(), self._get_data()[0]
        measures = [problem.measures['loss'], *(problem.measures[item.label] for item in self.metrics)]
        steps = problem.shape[1]
        times = cast(Mapping[str, object], self.data).get('times')
        ends = np.arange(1.0, steps + 1) if times is None else np.asarray(times, dtype=float)
        starts = np.concatenate([[0.0], ends[:-1]])
        truncation = self.truncation
        x0, p0 = jnp.asarray(inner.initial_state), jnp.asarray(inner.initial_parameters)

        def unroll(theta: TracedArray, sequence: tuple[TracedArray, ...]) -> TracedArray:
            def body(x: TracedArray, item: tuple[TracedArray, ...]) -> tuple[TracedArray, TracedArray]:
                k, t, t1, *step = item
                if truncation is not None:
                    x = jnp.where(k % truncation == 0, jax.lax.stop_gradient(x), x)
                x = x.at[indices].set(theta)
                p = self._get_inputs_of(p0, slices, tuple(step))
                following = self._get_advanced(t, t1, x, p)
                return following, jnp.stack([measure(t1, following, p) for measure in measures])

            scanned = (jnp.arange(steps), jnp.asarray(starts), jnp.asarray(ends), *sequence)
            return jax.lax.scan(body, x0, scanned)[1]

        return unroll

    def _prepare_functions(self) -> None:
        """Set the compiled functions of the loss, its gradient, and the measures.

        They run over many sequences.
        """
        unroll = jax.vmap(self._unroll(), in_axes=(None, 0))

        def loss(theta: TracedArray, batch: Batch) -> TracedArray:
            sequences, weights = batch
            values = unroll(theta, sequences)[..., 0]
            return jnp.sum(weights * values) / jnp.sum(weights)

        optimizer, self._names = self._get_optimizer()

        def update(
            theta: TracedArray,
            state: optax.OptState,
            batch: Batch,
        ) -> tuple[TracedArray, optax.OptState, TracedArray]:
            value, gradient = jax.value_and_grad(loss)(theta, batch)
            updates, state = optimizer.update(gradient, state, theta)
            return optax.apply_updates(theta, updates), state, value

        self._optimizer_ = optimizer
        self._update = jax.jit(update)
        self._measures = jax.jit(unroll)

    def _get_reporters(self, theta: TracedArray, loss: float | None) -> StructureState:
        """Return the loss and the metrics over the whole dataset.

        When given, the loss of the epoch is used.
        """
        _, values, weights = self._get_data()
        measured = np.asarray(self._measures(theta, tuple(jnp.asarray(item) for item in values)))
        labels = ['loss', *(item.label for item in self.metrics)]
        means = {
            label: float(np.sum(weights[label] * measured[..., column]) / np.sum(weights[label]))
            for column, label in enumerate(labels)
        }
        if loss is not None:
            means['loss'] = loss
        return StructureState(reporters={f'{SOLVER_PATH}/{label}': value for label, value in means.items()})

    def _check_optimizer(self) -> None:
        """Raise an error for an unknown optimizer or a bad setting of it."""
        if self.optimizer not in OptimizerKind:
            error_msg = (
                f'The optimizer of GradientDescentSolver is {self.optimizer!r}, which is not supported. Choose one of '
                f'{", ".join(repr(str(name)) for name in OptimizerKind)}.'
            )
            raise ValidationError(error_msg)
        params = self.optimizer_params or {}
        if not isinstance(params, Mapping):
            error_msg = f'The optimizer_params of GradientDescentSolver are {params!r}. Give a dict of the settings.'
            raise ValidationError(error_msg)
        accepted = OPTIMIZERS[OptimizerKind(self.optimizer)]
        unknown = sorted(set(params) - set(accepted))
        if unknown:
            error_msg = (
                f'GradientDescentSolver has the unknown key {unknown[0]!r} in optimizer_params. The optimizer '
                f'{self.optimizer!r} takes {", ".join(accepted)}.'
            )
            raise ValidationError(error_msg)
        for name, value in params.items():
            number = not isinstance(value, bool) and isinstance(value, int | float)
            if not number or float(value) not in SETTING_DOMAINS[name]:
                error_msg = (
                    f'GradientDescentSolver has {name}={value!r} in optimizer_params. Give a number in '
                    f'{SETTING_DOMAINS[name]}.'
                )
                raise ValidationError(error_msg)

    def _check_counts(self) -> None:
        """Raise an error for a batch size or a truncation that is not a positive integer."""
        for name in ('batch_size', 'truncation'):
            value = getattr(self, name)
            if name == 'truncation' and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                error_msg = f'The {name} of GradientDescentSolver is {value!r}. Give a positive integer.'
                raise ValidationError(error_msg)

    def _check_observables(self) -> None:
        """Raise an error for no nested system or trained parameter, or bad observables."""
        if not isinstance(self.system, str) or not self.system:
            error_msg = (
                f'GradientDescentSolver trains the nested system {self.system!r}. Give the path of a nested system, '
                "such as 'net'."
            )
            raise ValidationError(error_msg)
        trained = self.trained
        if isinstance(trained, str) or not trained or not all(isinstance(path, str) for path in trained):
            error_msg = (
                f'GradientDescentSolver trains {trained!r}. Give the dotted paths of the parameters to train, such as '
                "['readout.W']."
            )
            raise ValidationError(error_msg)
        if not all(isinstance(item, Observable) for item in [self.loss, *self.metrics]):
            error_msg = 'The loss and the metrics of GradientDescentSolver are observables. Give `Observable`s.'
            raise ValidationError(error_msg)
        labels = ['loss', *(item.label for item in self.metrics)]
        if len(set(labels)) < len(labels):
            error_msg = (
                f'The metrics of GradientDescentSolver are labelled {labels[1:]}. Give distinct labels other than loss.'
            )
            raise ValidationError(error_msg)

    def _check_data(self) -> None:
        """Raise an error for data that is no dict, has an unknown key, or bad values.

        Raises:
            ValidationError:
                The data is no dict, holds a key other than `values`, `weights`, and `times`, its values are empty, a
                path is not a string, or an array has fewer than two dimensions.
        """
        if not isinstance(self.data, Mapping):
            error_msg = (
                f'The data of GradientDescentSolver is a {type(self.data).__name__}. Give a dict with the keys '
                f'{", ".join(map(repr, DATA_KEYS))}.'
            )
            raise ValidationError(error_msg)
        for key in self.data:
            if key not in DATA_KEYS:
                keys = ', '.join(map(repr, DATA_KEYS))
                error_msg = f'Unknown key {key!r} in the data of GradientDescentSolver. The data takes {keys}.'
                raise ValidationError(error_msg)
        values = self.data.get('values')
        if not isinstance(values, Mapping) or not values:
            error_msg = (
                'The values in the data of GradientDescentSolver map the dotted paths of parameters to arrays. Give at '
                'least one array.'
            )
            raise ValidationError(error_msg)
        for path, array in values.items():
            if not isinstance(path, str):
                error_msg = (
                    f'The values in the data of GradientDescentSolver map dotted paths of parameters, not {path!r}.'
                )
                raise ValidationError(error_msg)
            if np.ndim(array) < MIN_DIMENSIONS:
                error_msg = (
                    f'The values of {path} in the data of GradientDescentSolver have the shape {np.shape(array)}. Give '
                    'an array of shape (sequences, steps) followed by the shape of the parameter.'
                )
                raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a bad precision, optimizer, count, observable, or data.

        Raises:
            ValidationError:
                The precision, the optimizer, or a setting of it is unknown or out of its domain, the batch size or the
                truncation is not a positive integer, no nested system or parameter is trained, the data is invalid,
                or the loss or a metric has the wrong type or label.
        """
        super()._check()
        if self.precision not in PRECISIONS:
            error_msg = (
                f'The precision of GradientDescentSolver is {self.precision!r}. Choose one of '
                f'{", ".join(map(repr, PRECISIONS))}.'
            )
            raise ValidationError(error_msg)
        self._check_optimizer()
        self._check_counts()
        self._check_observables()
        self._check_data()

    def _prepare(self, context: LearningProblem | None) -> None:
        """Prepare the solver for a learning problem.

        It gets a new optimizer state and the measures of frame 0.

        Args:
            context:
                The learning problem.

        Raises:
            ContextError:
                No problem is passed.

            SolverError:
                The problem is not a learning problem.
        """
        super()._prepare(context)
        if not isinstance(self.problem_, LearningProblem):
            error_msg = f'GradientDescentSolver solves learning problems, not a {type(self.problem_).__name__}.'
            raise SolverError(error_msg)
        with jax.enable_x64(self.precision == PRECISIONS[0]):
            self._prepare_functions()
            self.theta_ = jnp.asarray(self.problem_.initial_state)
            self.optimizer_state_ = self._optimizer_.init(self.theta_)
            self.snapshot_ = self._get_reporters(self.theta_, None)

    def _get_epoch(self, values: tuple[Array, ...], weights: Array) -> float:
        """Run one epoch of shuffled batches and update the trained parameters.

        The mean batch loss is returned.
        """
        order = self.rng_.permutation(self.problem_.shape[0])
        losses = []
        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            batch = (tuple(jnp.asarray(item[rows]) for item in values), jnp.asarray(weights[rows]))
            self.theta_, self.optimizer_state_, value = self._update(self.theta_, self.optimizer_state_, batch)
            losses.append(float(value))
        return float(np.mean(losses))

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Train for the whole epochs from time `t` to time `until`.

        Training uses the hyperparameters of the parameter vector.

        Args:
            t:
                The current epoch.

            x:
                The trained parameters.

            p:
                The hyperparameters.

            until:
                The epoch to advance to.

        Returns:
            state:
                The trained parameters after the epochs.
        """
        _, values, weights = self._get_data()
        loss = math.nan
        with jax.enable_x64(self.precision == PRECISIONS[0]):
            self.theta_ = jnp.asarray(x)
            values_of = self._get_hyperparameters(p)
            for name, item in self._names.items():
                self.optimizer_state_.hyperparams[name] = jnp.asarray(values_of[item])
            for _ in range(round(until - t)):
                loss = self._get_epoch(values, weights['loss'])
            self.snapshot_ = self._get_reporters(self.theta_, loss)
            return np.asarray(self.theta_, dtype=float)

    def _collect(self) -> None:
        """Keep the reporters of the last epoch and no events."""
        self.events_ = []
