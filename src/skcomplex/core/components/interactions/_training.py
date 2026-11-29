"""Define the interaction that trains the parameters of a nested system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar

import numpy as np

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ...enums import ElementKind, OptimizerKind
from ...errors import ValidationError
from .._observable_spec import Observable
from .._parameter import _Parameter
from .._role_spec import RoleSpec
from ..laws import BaseLaw
from ._interaction import Interaction

DATA_KEYS = ('values', 'weights', 'times')
MIN_DIMENSIONS = 2


class TrainingInteraction(Interaction):
    """An interaction that trains the parameters of a nested system by gradient steps.

    The role `system` binds a nested system, which the training runs over the sequences of a dataset and differentiates.
    One step of the outer system is one epoch: shuffled batches, each followed by one step of the optimizer on the
    parameters named in `trained`. The settings of the optimizer are parameters of the interaction, so a schedule of
    `simulate` can change them between epochs. It states no laws of its own, and `GradientDescentSolver` reads its
    settings. A recurrent neural network learns to predict a time series, an echo state network fits its readout, and a
    learning agent improves its policy between rounds.

    The data is a dict of the sequences of parameter values that the training steps through. Its key `values` maps the
    dotted path of a parameter of the nested system, such as `inputs.x`, to its values, an array of shape
    `(sequences, steps)` followed by the shape of the parameter, such as `(sequences, steps, 1)` for a recurrent
    network that reads one number per step. At step `k` of sequence `i` every parameter takes its value at `[i, k]`
    before the laws of the step run, and every sequence starts from the initial values of the system. The key `weights`
    holds the weights of the steps in the loss and in every metric, an array of shape `(sequences, steps)`, or a
    mapping from the label of the loss or of a metric to such an array, the others weighting every step equally. The
    key `times` holds the times of the ends of the inner steps of a system of ordinary differential equations, one per
    step and increasing from a positive time, since the run starts at time 0. Without them the steps weigh equally and
    end at the times `1, 2, ...`.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'training'`.

        system:
            The path of the nested system whose parameters the interaction trains.

        trained:
            The dotted paths of the parameters of the nested system to train, such as `readout.W`.

        loss:
            The observable of the nested system whose weighted mean over the steps of a batch is minimized.

        data:
            The dict of the sequences of the parameters of the nested system that set its inputs and targets at every
            step, with the keys `values`, `weights`, and `times`.

        optimizer:
            The name of the optimizer, one of `OptimizerKind`. `'sgd'` reads the learning rate, `'momentum'` also
            `momentum`, `'rmsprop'` also `beta2`, and `'adam'` also `beta1` and `beta2`.

        learning_rate:
            The learning rate of the optimizer.

        momentum:
            The momentum of `'momentum'`.

        beta1:
            The decay of the mean gradient of `'adam'`.

        beta2:
            The decay of the mean squared gradient of `'adam'` and `'rmsprop'`.

        batch_size:
            The number of sequences of a batch.

        truncation:
            The number of inner steps the gradient flows back through the inner states, or `None` for the whole run. A
            truncation of 1 holds the previous inner states as constant inputs, as Elman's original training does.

        metrics:
            The observables of the nested system recorded at the end of every epoch.

    Raises:
        ValidationError:
            The optimizer is unknown, the batch size or the truncation is not a positive integer, no parameter is
            trained, the data is no dict, holds an unknown key or no values, or the loss, the data, or a metric has the
            wrong type, shape, or label.

    See Also:
        Interaction: Runs its laws once for the elements its roles bind.
        GradientDescentSolver: Runs the epochs of a training.

    Examples:
        >>> from skcomplex.core.components import Observable
        >>> from skcomplex.core.components.interactions import TrainingInteraction
        >>> data = {'values': {'inputs.x': [[[0.0]], [[1.0]]]}}
        >>> TrainingInteraction('fit', system='net', trained=['W'], loss=Observable('error', 0), data=data).optimizer
        'adam'
    """

    draws = True

    law_classes: ClassVar[tuple[type[BaseLaw], ...]] = ()

    def __init__(
        self,
        label: str,
        *,
        system: Annotated[str, RoleSpec(elements=(ElementKind.ANY,))],
        trained: Sequence[str],
        loss: Observable,
        data: Mapping[str, object],
        optimizer: str = 'adam',
        learning_rate: Annotated[float, _Parameter(domain=RealSet.closed_open(0, oo))] = 1e-3,
        momentum: Annotated[float, _Parameter(domain=RealSet.closed_open(0, 1))] = 0.9,
        beta1: Annotated[float, _Parameter(domain=RealSet.closed_open(0, 1))] = 0.9,
        beta2: Annotated[float, _Parameter(domain=RealSet.closed_open(0, 1))] = 0.999,
        batch_size: int = 32,
        truncation: int | None = None,
        metrics: Sequence[Observable] = (),
    ) -> None:
        super().__init__(label)
        self.system = system
        self.trained = trained
        self.loss = loss
        self.data = data
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.beta1 = beta1
        self.beta2 = beta2
        self.batch_size = batch_size
        self.truncation = truncation
        self.metrics = metrics

    def _check_counts(self) -> None:
        """Raise an error for an unknown optimizer, or bad batch size or truncation.

        The batch size and the truncation must be positive integers.
        """
        if self.optimizer not in OptimizerKind:
            error_msg = (
                f'The optimizer of {self.label!r} is {self.optimizer!r}, which is not supported. Choose one of '
                f'{", ".join(repr(str(name)) for name in OptimizerKind)}.'
            )
            raise ValidationError(error_msg)
        for name in ('batch_size', 'truncation'):
            value = getattr(self, name)
            if name == 'truncation' and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                error_msg = f'The {name} of {self.label!r} is {value!r}. Give a positive integer.'
                raise ValidationError(error_msg)

    def _check_observables(self) -> None:
        """Raise an error for no trained parameter, bad observables, or a repeated label.

        The loss and the metrics must be of the right type.
        """
        if isinstance(self.trained, str) or not self.trained or not all(isinstance(p, str) for p in self.trained):
            error_msg = (
                f'{self.label!r} trains {self.trained!r}. Give the dotted paths of the parameters to train, such as '
                "['readout.W']."
            )
            raise ValidationError(error_msg)
        observables = [self.loss, *self.metrics]
        if not all(isinstance(item, Observable) for item in observables):
            error_msg = f'The loss and the metrics of {self.label!r} are observables. Give `Observable`s.'
            raise ValidationError(error_msg)
        labels = ['loss', *(item.label for item in self.metrics)]
        if len(set(labels)) < len(labels):
            error_msg = (
                f'The metrics of {self.label!r} are labelled {labels[1:]}. Give distinct labels other than loss.'
            )
            raise ValidationError(error_msg)

    def _check_data(self) -> None:
        """Raise an error for data that is no dict, holds an unknown key, or holds no values or flat arrays.

        Raises:
            ValidationError:
                The data is no dict, holds a key other than `values`, `weights`, and `times`, its values are empty, a
                path is not a string, or an array has fewer than two dimensions.
        """
        if not isinstance(self.data, Mapping):
            error_msg = (
                f'The data of {self.label!r} is a {type(self.data).__name__}. Give a dict with the keys '
                f'{", ".join(map(repr, DATA_KEYS))}.'
            )
            raise ValidationError(error_msg)
        for key in self.data:
            if key not in DATA_KEYS:
                error_msg = (
                    f'Unknown key {key!r} in the data of {self.label!r}. The data takes {", ".join(map(repr, DATA_KEYS))}.'
                )
                raise ValidationError(error_msg)
        values = self.data.get('values')
        if not isinstance(values, Mapping) or not values:
            error_msg = (
                f'The values in the data of {self.label!r} map the dotted paths of parameters to arrays. Give at least '
                'one array.'
            )
            raise ValidationError(error_msg)
        for path, array in values.items():
            if not isinstance(path, str):
                error_msg = f'The values in the data of {self.label!r} map dotted paths of parameters, not {path!r}.'
                raise ValidationError(error_msg)
            if np.ndim(array) < MIN_DIMENSIONS:
                error_msg = (
                    f'The values of {path} in the data of {self.label!r} have the shape {np.shape(array)}. Give an '
                    'array of shape (sequences, steps) followed by the shape of the parameter.'
                )
                raise ValidationError(error_msg)

    def _check_arguments(self) -> None:
        """Raise an error for an optimizer, counts, parameters, observables, or data it rejects.

        Raises:
            ValidationError:
                The optimizer is unknown, the batch size or the truncation is not a positive integer, no parameter is
                trained, the data is invalid, or the loss or a metric has the wrong type or label.
        """
        super()._check_arguments()
        self._check_counts()
        self._check_observables()
        self._check_data()

    def _get_shape(self) -> tuple[int, int]:
        """Return the number of sequences and of inner steps, the first two axes of the first array of the values."""
        values = self.data['values']
        if not isinstance(values, Mapping):
            error_msg = f'The values in the data of {self.label!r} are no dict. Prepare the interaction first.'
            raise ValidationError(error_msg)
        shape = np.shape(next(iter(values.values())))
        return int(shape[0]), int(shape[1])
