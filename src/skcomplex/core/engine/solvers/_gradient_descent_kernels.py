"""Write the pure JAX functions and Optax steps of the gradient descent solver."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ...enums import FormKind, OptimizerKind
from ...types import Array
from ..backends._jax_kernels import TracedArray, TracedFunction, _JaxKernels

type Batch = tuple[tuple[TracedArray, ...], TracedArray]
type Unroll = Callable[[TracedArray, tuple[TracedArray, ...]], TracedArray]
type Update = Callable[[TracedArray, optax.OptState, Batch], tuple[TracedArray, optax.OptState, TracedArray]]


class _GradientDescentKernels:
    """The pure JAX functions and the Optax steps of a training.

    `GradientDescentSolver` loads it when it prepares. Its static methods build the Optax optimizer, unroll the
    nested system over one sequence with `jax.lax.scan`, compile the update of a batch with `jax.value_and_grad`, and
    run the batches of an epoch. It lives apart from `GradientDescentSolver`, so only a training imports JAX and
    Optax.

    See Also:
        GradientDescentSolver: Runs the epochs with the functions that it writes.
    """

    @staticmethod
    def get_precision(double: bool) -> AbstractContextManager[object]:
        """Return the context in which JAX computes in double or single precision.

        Args:
            double:
                Whether JAX computes in double precision.

        Returns:
            context:
                The context of `jax.enable_x64`.
        """
        return jax.enable_x64(double)

    @staticmethod
    def get_optimizer(kind: OptimizerKind, settings: Mapping[str, float]) -> optax.GradientTransformation:
        """Return the Optax optimizer of a kind, with its settings as hyperparameters.

        Args:
            kind:
                The kind of the optimizer.

            settings:
                The value of every setting, by its Optax name, such as `learning_rate`.

        Returns:
            optimizer:
                The optimizer.
        """
        factory = {OptimizerKind.RMSPROP: optax.rmsprop, OptimizerKind.ADAM: optax.adam}.get(kind, optax.sgd)
        return optax.inject_hyperparams(factory)(**settings)

    @staticmethod
    def get_unroll(
        step: TracedFunction,
        form: FormKind | str,
        trained: Array,
        slices: Sequence[slice],
        measures: Sequence[TracedFunction],
        *,
        times: tuple[Array, Array],
        truncation: int | None,
        initial: tuple[Array, Array],
    ) -> Unroll:
        """Return the function that gives every measure at every step of one sequence.

        Args:
            step:
                The pure function `f(t, x, p)` of the nested system.

            form:
                The form of the nested system, a discrete map or ordinary differential equations.

            trained:
                The indices of the trained parameters in the state of the nested system.

            slices:
                The slices of the parameter vector that the data set, one per array of data.

            measures:
                The pure functions of the loss and of every metric.

            times:
                The starts and the ends of the inner steps.

            truncation:
                The number of inner steps the gradient flows back through, or `None` for the whole run.

            initial:
                The initial state and parameters of the nested system.

        Returns:
            unroll:
                The function `unroll(theta, sequence)` that returns one row of measures per step.
        """
        indices = jnp.asarray(trained)
        starts, ends = times
        x0, p0 = jnp.asarray(initial[0]), jnp.asarray(initial[1])

        def unroll(theta: TracedArray, sequence: tuple[TracedArray, ...]) -> TracedArray:
            def body(x: TracedArray, item: tuple[TracedArray, ...]) -> tuple[TracedArray, TracedArray]:
                k, t, t1, *values = item
                if truncation is not None:
                    x = jnp.where(k % truncation == 0, jax.lax.stop_gradient(x), x)
                x = x.at[indices].set(theta)
                p = p0
                for where, value in zip(slices, values, strict=True):
                    p = p.at[where].set(value)
                following = _JaxKernels.advance(step, t, t1, x, p, form=form)
                return following, jnp.stack([measure(t1, following, p) for measure in measures])

            scanned = (jnp.arange(ends.size), jnp.asarray(starts), jnp.asarray(ends), *sequence)
            return jax.lax.scan(body, x0, scanned)[1]

        return unroll

    @staticmethod
    def get_compiled(unroll: Unroll, optimizer: optax.GradientTransformation) -> tuple[Update, Unroll]:
        """Return the compiled update of a batch and the compiled measures of sequences.

        Args:
            unroll:
                The function that gives every measure of one sequence.

            optimizer:
                The Optax optimizer.

        Returns:
            update:
                The function `update(theta, state, batch)` that returns the trained parameters, the state of the
                optimizer, and the loss of the batch.

            measures:
                The function `measures(theta, sequences)` that returns the measures of every sequence.
        """
        sequences_of = jax.vmap(unroll, in_axes=(None, 0))

        def loss(theta: TracedArray, batch: Batch) -> TracedArray:
            sequences, weights = batch
            values = sequences_of(theta, sequences)[..., 0]
            return jnp.sum(weights * values) / jnp.sum(weights)

        def update(
            theta: TracedArray,
            state: optax.OptState,
            batch: Batch,
        ) -> tuple[TracedArray, optax.OptState, TracedArray]:
            value, gradient = jax.value_and_grad(loss)(theta, batch)
            updates, state = optimizer.update(gradient, state, theta)
            return optax.apply_updates(theta, updates), state, value

        return jax.jit(update), jax.jit(sequences_of)

    @staticmethod
    def get_initial(
        optimizer: optax.GradientTransformation,
        values: Array,
    ) -> tuple[TracedArray, optax.OptState]:
        """Return the trained parameters and the initial state of the optimizer.

        Args:
            optimizer:
                The Optax optimizer.

            values:
                The trained parameters.

        Returns:
            theta:
                The trained parameters.

            state:
                The state of the optimizer.
        """
        theta = jnp.asarray(values)
        return theta, optimizer.init(theta)

    @staticmethod
    def get_restarted(values: Array, state: optax.OptState, settings: Mapping[str, float]) -> TracedArray:
        """Return the trained parameters and set the hyperparameters of the optimizer.

        Args:
            values:
                The trained parameters.

            state:
                The state of the optimizer, whose hyperparameters it sets.

            settings:
                The value of every hyperparameter, by its Optax name.

        Returns:
            theta:
                The trained parameters.
        """
        for name, value in settings.items():
            state.hyperparams[name] = jnp.asarray(value)
        return jnp.asarray(values)

    @staticmethod
    def get_measured(measures: Unroll, theta: TracedArray, values: Sequence[Array]) -> Array:
        """Return the measures of every sequence of the data.

        Args:
            measures:
                The compiled measures of sequences.

            theta:
                The trained parameters.

            values:
                The arrays of the data, over sequences and steps.

        Returns:
            measured:
                The measures over sequences, steps, and the loss and the metrics.
        """
        return np.asarray(measures(theta, tuple(jnp.asarray(item) for item in values)))

    @staticmethod
    def run_epoch(
        update: Update,
        trained: tuple[TracedArray, optax.OptState],
        values: Sequence[Array],
        weights: Array,
        batches: Sequence[Array],
    ) -> tuple[TracedArray, optax.OptState, float]:
        """Return the parameters, optimizer state, and mean loss after one epoch.

        Args:
            update:
                The compiled update of a batch.

            trained:
                The trained parameters and the state of the optimizer.

            values:
                The arrays of the data, over sequences and steps.

            weights:
                The weights of the steps of the loss, over sequences and steps.

            batches:
                The rows of every batch.

        Returns:
            theta:
                The trained parameters.

            state:
                The state of the optimizer.

            loss:
                The mean loss over the batches.
        """
        theta, state = trained
        losses = []
        for rows in batches:
            batch = (tuple(jnp.asarray(item[rows]) for item in values), jnp.asarray(weights[rows]))
            theta, state, value = update(theta, state, batch)
            losses.append(float(value))
        return theta, state, float(np.mean(losses))
