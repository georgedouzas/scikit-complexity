"""Define the learning problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass, field

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ...enums import OptimizerKind
from ..types import TracedFunction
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
    problem is one epoch of gradient steps. It trains a recurrent network on a time series, the readout of a reservoir,
    and the policy of a learning agent.

    Read more in the user guide, under Extend the library.

    Args:
        inner:
            The problem of the nested system, compiled by the JAX backend.

        trained_system:
            The path of the nested system that trains.

        shape:
            The number of sequences and of inner steps of the dataset.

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
        >>> from skcomplex.systems.computer_science.neural_networks import ElmanNetworkSystem
        >>> problem = ElmanNetworkSystem(random_state=0, until=0).prepare().simulate().problem
        >>> problem.form.value
        'learning by gradient steps'
    """

    inner: Problem | None = field(default=None, repr=False)
    trained_system: str = ''
    shape: tuple[int, int] = (0, 0)
    trained: tuple[str, ...] = ()
    hyperparameters: Mapping[str, str] = field(default_factory=dict)
    step: TracedFunction | None = field(default=None, repr=False)
    measures: Mapping[str, TracedFunction] = field(default_factory=dict, repr=False)
