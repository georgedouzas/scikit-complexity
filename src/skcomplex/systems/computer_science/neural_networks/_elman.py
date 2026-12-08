"""Neural network systems: Elman's simple recurrent network.

It is trained on the temporal XOR stream.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import xarray as xr
from sage.all__sagemath_symbolics import exp

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, GradientDescentSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

TRAINED = ('input.D', 'recurrence.A', 'readout.W', 'hidden.b', 'outputs.c')
WEIGHT_SCALE = 0.5


class HiddenUnitElement(Element):
    """Hidden units of a simple recurrent network.

    The activity of a unit is a sigmoid of its recurrent input and its drive. The drive `u` holds the weighted input
    of the step, and the training sets the bias `b`.

    Args:
        label:
            The label of the units.

        s:
            The activity in `(0, 1)`.

        u:
            The weighted input of the step.

        b:
            The bias.

        n_members:
            The number of units, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import HiddenUnitElement
        >>> HiddenUnitElement('unit').s
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        s: float = 0.5,
        u: float = 0.0,
        b: float = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.s = s
        self.u = u
        self.b = b


class InputUnitElement(Element):
    """Input units of a simple recurrent network.

    A dataset or a schedule sets the value `x` at every step.

    Args:
        label:
            The label of the units.

        x:
            The input.

        n_members:
            The number of units, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import InputUnitElement
        >>> InputUnitElement('bit').x
        0.0
    """

    def __init__(self, label: str, *, x: float = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class OutputUnitElement(Element):
    """Output units of a simple recurrent network, whose activity predicts a target.

    The training sets the bias `c`, and a dataset or a schedule sets the target.

    Args:
        label:
            The label of the units.

        y:
            The prediction in `(0, 1)`.

        c:
            The bias.

        target:
            The value the prediction is compared with.

        n_members:
            The number of units, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import OutputUnitElement
        >>> OutputUnitElement('prediction').target
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        y: float = 0.5,
        c: float = 0.0,
        target: float = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.y = y
        self.c = c
        self.target = target


class InputCouplingInteraction(Interaction):
    """Weighted input of a simple recurrent network, `u_i <- sum_j D_ij x_j`.

    It sets the drive of every hidden unit at each step from the input units. The weights `D` have one row per hidden
    unit and one column per input unit. The coupling runs in the phase `drive` of the step, before the phases `hidden`
    of the recurrence and `readout` of the readout, so the hidden units read the drive of the same step.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of hidden units.

        source:
            The path of the group of input units.

        D:
            The input weights, a matrix of shape `(hidden units, input units)`.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import InputCouplingInteraction
        >>> InputCouplingInteraction('input', target='hidden', source='inputs').source
        'inputs'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, source: Role, D: object = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive of the hidden units in the phase `drive`.

        Args:
            context:
                The namespace of the units, the time `t`, and the parameters.
        """
        super()._prepare(context)
        drive = reduction(context.source.x, weights=context.D)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target.u, drive, phase='drive')]


class RecurrenceCouplingInteraction(Interaction):
    """Recurrence of a simple recurrent network, `s_i <- sigmoid(sum_j A_ij s_j + u_i + b_i)`.

    The sigmoid is the logistic one. Every hidden unit reads the activities of every hidden unit, itself included,
    through the matrix `A`, adds its drive `u` and its bias `b`, and takes the sigmoid of the sum as its next activity
    (Gros 2015 Eq. 10.18), in the phase `hidden` of the step.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of hidden units.

        A:
            The recurrent weights, a square matrix with one row and one column per hidden unit.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import RecurrenceCouplingInteraction
        >>> RecurrenceCouplingInteraction('recurrence', target='hidden').target
        'hidden'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, A: object = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.A = A

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next activity of the hidden units in the phase `hidden`.

        Args:
            context:
                The namespace of the units, the time `t`, and the parameters.
        """
        super()._prepare(context)
        hidden = context.target
        recurrent = reduction(hidden.s, weights=context.A)
        activity = 1 / (1 + exp(-(recurrent + hidden.u + hidden.b)))
        self.laws_: list[BaseLaw] = [UpdateLaw(hidden.s, activity, phase='hidden')]


class ReadoutCouplingInteraction(Interaction):
    """Readout of a simple recurrent network, `y_i <- sigmoid(sum_j W_ij s_j + c_i)`.

    The sigmoid is the logistic one. Every output unit reads the activities of the hidden units through the matrix
    `W`, adds its bias `c`, and takes the sigmoid of the sum as its next prediction, in the phase `readout` of the step.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of output units.

        source:
            The path of the group of hidden units.

        W:
            The readout weights, a matrix of shape `(output units, hidden units)`.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import ReadoutCouplingInteraction
        >>> ReadoutCouplingInteraction('readout', target='outputs', source='hidden').source
        'hidden'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, source: Role, W: object = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.W = W

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next prediction of the output units in the phase `readout`.

        Args:
            context:
                The namespace of the units, the time `t`, and the parameters.
        """
        super()._prepare(context)
        outputs = context.target
        readout = reduction(context.source.s, weights=context.W)
        prediction = 1 / (1 + exp(-(readout + outputs.c)))
        self.laws_: list[BaseLaw] = [UpdateLaw(outputs.y, prediction, phase='readout')]


class ElmanNetworkSystem(BaseSystem):
    """Elman's simple recurrent network.

    It learns to predict the next bit of a temporal XOR stream. The nested discrete map `net` holds one input unit,
    `n_hidden` hidden units, and one output unit. The input sets the drive `u = D x` of the hidden units, the hidden
    units take `s <- sigmoid(A s + u + b)` (Gros 2015 Eq. 10.18), and the output predicts `y <- sigmoid(W s + c)`, in
    three phases of every step, so the prediction of a step reads its input. Its solver, a `GradientDescentSolver`,
    trains `D`, `A`, `W`, `b`, and `c` with Adam on the squared error of predicting the next input from the inputs so
    far, over windows of `window` bits that start at every third bit of a stream in which every third bit is the
    exclusive or of the two before it. Only those bits can be predicted, so the metric `xor_error` falls toward 0 while
    `random_error`, the error on the other bits, stays near 0.25. One step of the system is one epoch. The system has
    the nested system `net`, and the loss and the metrics are recorded as `solver/loss`, `solver/xor_error`, and
    `solver/random_error`. With no data, `prepare` trains on the stream the seed draws, and data over `sample`, `step`,
    and `member` for `net.inputs.x`, `net.outputs.target`, and the weights `solver/xor_error` and `solver/random_error`
    replace it.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_hidden:
            The number of hidden units.

        n_bits:
            The length of the stream.

        window:
            The number of bits of a sequence.

        batch_size:
            The number of sequences of a batch.

        learning_rate:
            The learning rate of Adam.

        truncation:
            The number of steps the gradient flows back through the hidden activities, 1 for Elman's original rule
            that holds the previous activities as constant context, or `None` for full backpropagation through time.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Gros 2015 §10.5.1
        - Elman 1990

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import ElmanNetworkSystem
        >>> [item.label for item in ElmanNetworkSystem(random_state=0).prepare().system_.systems]
        ['net']
    """

    _horizon = np.arange(201.0)

    _stream: Array

    _topics = ('neural network', 'recurrent network', 'learning', 'backpropagation through time', 'discrete map')

    def __init__(
        self,
        *,
        n_hidden: int = 4,
        n_bits: int = 3000,
        window: int = 12,
        batch_size: int = 16,
        learning_rate: float = 0.05,
        truncation: int | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_hidden = n_hidden
        self.n_bits = n_bits
        self.window = window
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.truncation = truncation

    @staticmethod
    def _get_squared_error(member: SimpleNamespace) -> object:
        """Return the squared error of the prediction of an output unit."""
        return (member.y - member.target) ** 2

    @staticmethod
    def _get_temporal_xor(n_bits: int, rng: np.random.Generator) -> Array:
        """Return a stream of bits with a temporal XOR.

        Every third bit is the exclusive or of the two bits before it.
        """
        bits = rng.integers(0, 2, n_bits).astype(float)
        triples = n_bits // 3
        bits[2 : 3 * triples : 3] = np.logical_xor(bits[0 : 3 * triples : 3], bits[1 : 3 * triples : 3])
        return bits

    @staticmethod
    def _get_dataset(bits: Array, window: int) -> xr.Dataset:
        """Return the windows of a stream, the next bits as targets, and the metric masks.

        The windows start at every third bit. The prediction of a step reads the input of that step, so the target of
        step `k` is the input of step `k + 1`.
        """
        starts = np.arange(0, len(bits) - window, 3)
        inputs = np.stack([bits[start : start + window] for start in starts])
        targets = np.stack([bits[start + 1 : start + window + 1] for start in starts])
        xor = np.broadcast_to(np.arange(window) % 3 == 1, inputs.shape).astype(float)
        return xr.Dataset(
            {
                'net.inputs.x': (('sample', 'step', 'member'), inputs[..., np.newaxis]),
                'net.outputs.target': (('sample', 'step', 'member'), targets[..., np.newaxis]),
                'solver/xor_error': (('sample', 'step'), xor),
                'solver/random_error': (('sample', 'step'), 1.0 - xor),
            },
        )

    def _get_default_data(self) -> xr.Dataset:
        """Return the temporal XOR stream the network trains on when `prepare` is given no data."""
        return self._get_dataset(self._stream, self.window)

    def _build_system(self) -> System:
        """Return the network and the solver that teaches it the temporal XOR stream."""
        rng = check_random_state(self.random_state)
        self._stream = self._get_temporal_xor(self.n_bits, rng)
        net = System(
            'net',
            elements=[
                InputUnitElement('inputs', n_members=1),
                HiddenUnitElement('hidden', n_members=self.n_hidden),
                OutputUnitElement('outputs', n_members=1),
            ],
            interactions=[
                InputCouplingInteraction(
                    'input',
                    target='hidden',
                    source='inputs',
                    D=rng.normal(0.0, WEIGHT_SCALE, (self.n_hidden, 1)),
                ),
                RecurrenceCouplingInteraction(
                    'recurrence',
                    target='hidden',
                    A=rng.normal(0.0, WEIGHT_SCALE, (self.n_hidden, self.n_hidden)),
                ),
                ReadoutCouplingInteraction(
                    'readout',
                    target='outputs',
                    source='hidden',
                    W=rng.normal(0.0, WEIGHT_SCALE, (1, self.n_hidden)),
                ),
            ],
        )
        solver = GradientDescentSolver(
            system='net',
            trained=TRAINED,
            loss=Observable('error', group='outputs', kind='sum', expression=self._get_squared_error),
            optimizer_params={'learning_rate': self.learning_rate},
            batch_size=self.batch_size,
            truncation=self.truncation,
            metrics=(
                Observable('xor_error', group='outputs', kind='sum', expression=self._get_squared_error),
                Observable('random_error', group='outputs', kind='sum', expression=self._get_squared_error),
            ),
        )
        return System(self.label, systems=[net], solver=solver)
