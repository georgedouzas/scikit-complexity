"""Define the learning problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ...enums import OptimizerKind
from ...errors import ValidationError
from ._base_problem import BaseProblem
from ._problem import Problem

OPTIMIZERS = {
    OptimizerKind.SGD: {'learning_rate': 1e-3},
    OptimizerKind.MOMENTUM: {'learning_rate': 1e-3, 'momentum': 0.9},
    OptimizerKind.RMSPROP: {'learning_rate': 1e-3, 'beta2': 0.999},
    OptimizerKind.ADAM: {'learning_rate': 1e-3, 'beta1': 0.9, 'beta2': 0.999},
}
SETTING_DOMAINS = {
    'learning_rate': RealSet.closed_open(0, oo),
    'momentum': RealSet.closed_open(0, 1),
    'beta1': RealSet.closed_open(0, 1),
    'beta2': RealSet.closed_open(0, 1),
}
SOLVER_PATH = 'solver'


@dataclass(frozen=True)
class LearningProblem(BaseProblem):
    """A problem that trains the parameters of a nested system on data.

    Its states are the trained parameters, named by their paths, and its parameters are the settings of the optimizer,
    such as `solver.learning_rate`, which a schedule of `simulate` changes between epochs. The defaults of the settings
    are those of `OPTIMIZERS`, and every setting lies in its domain of `SETTING_DOMAINS`. The nested system compiles to
    its own problem, which the solver runs over the sequences of a dataset and differentiates, and one step of the
    problem is one epoch of gradient steps. The training data reach it from the data of `prepare`, with
    `get_with_data`. It trains a recurrent network on a time series, the readout of a reservoir,
    and the policy of a learning agent.

    Read more in the user guide, under Extend the library.

    Args:
        inner:
            The problem of the nested system, compiled by the JAX backend.

        shape:
            The number of sequences and of inner steps of the dataset.

        data:
            The training data: `values` maps the dotted path of a parameter of the nested system to an array of shape
            `(sequences, steps)` followed by the shape of the parameter, `weights` maps the loss or the label of a
            metric to the weights of its steps, and `times` holds the ends of the inner steps, or `None` for `1, 2,
            ...`.

        trained:
            The names of the trained parameters in the states of the inner problem, in the order of the states.

        hyperparameters:
            A mapping from the name of every hyperparameter of the optimizer to its name in the parameters.

        step:
            The pure JAX function `f(t, x, p)` of the inner problem, its update or its drift.

        measures:
            A mapping from `'loss'` and the label of every metric to the pure JAX function `o(t, x, p)` of its value.

    See Also:
        GradientDescentSolver: Runs the epochs.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.engine.solvers import GradientDescentSolver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Observable
        >>> readout = Interaction('readout', roles={'target': 'unit'}, params={'w': 0.5},
        ...     laws=lambda s: [UpdateLaw(s.target.y, s.w * s.target.x)])
        >>> net = System('net', elements=[Element('unit', values={'x': 1.0, 'y': 0.0})], interactions=[readout])
        >>> loss = Observable('error', group='unit', kind='sum', expression=lambda unit: unit.y**2)
        >>> solver = GradientDescentSolver(system='net', trained=['readout.w'], loss=loss)
        >>> data = xr.Dataset({'net.unit.x': (('sample', 'step'), np.ones((2, 3)))})
        >>> problem = System(systems=[net], solver=solver).prepare(data).simulate(horizon=0).problem
        >>> problem.form.value
        'learning by gradient steps'
    """

    inner: Problem | None = field(default=None, repr=False)
    shape: tuple[int, int] = (0, 0)
    trained: tuple[str, ...] = ()
    hyperparameters: Mapping[str, str] = field(default_factory=dict)
    step: Callable[..., object] | None = field(default=None, repr=False)
    measures: Mapping[str, Callable[..., object]] = field(default_factory=dict, repr=False)
    data: Mapping[str, object] = field(default_factory=dict, repr=False)

    def _check_values(self, values: Mapping[str, npt.ArrayLike], system: str) -> tuple[int, int]:
        """Return the numbers of sequences and steps of checked training values."""
        inner = self.inner
        if inner is None or not values:
            error_msg = (
                f'The training data of {system} set no parameter of its nested system. Bind arrays over `sample` and '
                '`step` to its parameters in the data of `prepare`.'
            )
            raise ValidationError(error_msg)
        sequences, steps = (int(size) for size in np.shape(next(iter(values.values())))[:2])
        for path, array in values.items():
            if not inner.parameters.has(path):
                error_msg = (
                    f'The training data set {path}, which is no parameter of {system}. Set parameters of the nested '
                    f'system, such as {", ".join(inner.parameters.names[:3])}.'
                )
                raise ValidationError(error_msg)
            expected = (sequences, steps, *inner.parameters.get_entry(path).shape)
            if np.shape(array) != expected:
                error_msg = (
                    f'The training data give {path} the shape {np.shape(array)}, but it needs {expected}. Give every '
                    'array the shape (sequences, steps) followed by the shape of its parameter.'
                )
                raise ValidationError(error_msg)
        return sequences, steps

    def get_with_data(
        self,
        values: Mapping[str, npt.ArrayLike],
        weights: Mapping[str, npt.ArrayLike],
        times: npt.ArrayLike | None,
        system: str = 'the nested system',
    ) -> 'LearningProblem':
        """Return the problem with training data checked against the nested system.

        Args:
            values:
                The arrays of the parameters of the nested system, by dotted path, of shape `(sequences, steps)`
                followed by the shape of the parameter.

            weights:
                The weights of the steps by `'loss'` or the label of a metric, each of shape `(sequences, steps)`.

            times:
                The increasing ends of the inner steps, or `None` for `1, 2, ...`.

            system:
                The path of the nested system, which names it in errors.

        Returns:
            problem:
                The problem with the data and their shape.

        Raises:
            ValidationError:
                A path is no parameter of the nested system, an array, a weight, or the times have the wrong shape, or
                a weight names neither the loss nor a metric.
        """
        shape = self._check_values(values, system)
        for label, array in weights.items():
            if label not in self.measures:
                error_msg = (
                    f'The training data weight {label}, which is neither the loss nor a metric. Weight one of '
                    f'{", ".join(self.measures)}.'
                )
                raise ValidationError(error_msg)
            if np.shape(array) != shape:
                error_msg = f'The training data give the weights of {label} the shape {np.shape(array)}, not {shape}.'
                raise ValidationError(error_msg)
        if times is not None and (np.shape(times) != (shape[1],) or not np.all(np.diff(np.asarray(times)) > 0)):
            error_msg = f'The steps of the training data are at the times {times!r}. Give {shape[1]} increasing times.'
            raise ValidationError(error_msg)
        data = {'values': dict(values), 'weights': dict(weights), 'times': times}
        return dataclasses.replace(self, shape=shape, data=data)
