"""
# Elman network

Elman's simple recurrent network reads a stream of bits one at a time and learns to predict the next bit. In the
temporal XOR stream every third bit is the exclusive or of the two bits before it, and the other bits are random, so
only every third bit can be predicted. Training by backpropagation through time, one epoch per frame, drives the error
on those bits toward 0, while the error on the random bits stays at 0.25, the error of the best guess of 0.5.
"""

# %%
# The network has 4 hidden units and trains with Adam on windows of 12 bits. The primary view shows the training loss
# with the two metrics, `xor_error` on the predictable bits and `random_error` on the others, and the heat maps of
# the input, recurrent, and readout weights next to it.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from sage.all__sagemath_symbolics import exp

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver, GradientDescentSolver, IterationSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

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
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target.u, update=drive, label='drive')]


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
        self.laws_: list[BaseTerm] = [DynamicLaw(target=hidden.s, update=activity, label='hidden')]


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
        self.laws_: list[BaseTerm] = [DynamicLaw(target=outputs.y, update=prediction, label='readout')]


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
    """

    _stream: Array

    _topics = ('neural network', 'recurrent network', 'learning', 'backpropagation through time', 'discrete map')
    _extras = ('learning',)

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
            solver=IterationSolver(phases={name: {'laws': [name]} for name in ('drive', 'hidden', 'readout')}),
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


SYSTEM = 'elman_network'
EPOCHS = 200

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = ElmanNetworkSystem(random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=EPOCHS)

# %%
# Error at each position of the bit triple
# ----------------------------------------
# The trained system is the nested network with the weights of a frame set through `set_params`. Run over a fresh
# stream with its inputs given as drive data, the network before training should miss every bit by about 0.25, and
# after training it should predict the third bit of every triple almost exactly while the first two stay at 0.25.


def squared_error(member):
    """Return the squared error of the prediction of the output unit."""
    return (member.y - member.target) ** 2


def errors_by_position(frame, bits):
    """Return the mean squared error of the predictions at each position of the triple, with the weights of a frame."""
    net = ElmanNetworkSystem(random_state=0).prepare().system_.systems[0]
    for interaction, name in zip(net.interactions, ('D', 'A', 'W'), strict=True):
        interaction.set_params(**{name: trajectory.get_values(f'net/{interaction.label}.{name}')[frame]})
    net.elements[1].set_params(b=trajectory.get_values('net/hidden.b')[frame])
    net.elements[2].set_params(c=trajectory.get_values('net/outputs.c')[frame])
    sequence = (np.arange(len(bits), dtype=float), np.asarray(bits, dtype=float))
    error = Observable('error', group='outputs', kind='sum', expression=squared_error)
    net.set_params(backend=NumpyBackend()).prepare()
    run = (
        net.set_params(observables=[error])
        .prepare()
        .simulate(
            horizon=len(bits) - 1,
            data={'inputs.x': sequence, 'outputs.target': sequence},
        )
    )
    values = run.get_values('error')
    steps = np.arange(len(bits))
    return [values[(steps % 3 == position) & (steps > 3)].mean() for position in range(3)]


rng = np.random.default_rng(7)
stream = rng.integers(0, 2, 600).astype(float)
stream[2::3] = np.logical_xor(stream[0::3], stream[1::3])
fig, (losses, positions) = plt.subplots(1, 2, figsize=(10, 4))
for name in ('loss', 'xor_error', 'random_error'):
    losses.plot(trajectory.times, trajectory.get_values(f'solver/{name}'), label=name)
losses.set_xlabel('epoch')
losses.set_ylabel('mean squared error')
losses.set_title('Training')
losses.legend()
width = 0.35
moments = ((-width / 2, 0, 'before training'), (width / 2, -1, 'after training'))
for shift, frame, label in moments:
    positions.bar(np.arange(3) + shift, errors_by_position(frame, stream), width, label=label)
positions.set_xticks(range(3), ['first bit', 'second bit', 'third bit (XOR)'])
positions.set_ylabel('mean squared error')
positions.set_title('Prediction error on a fresh stream')
positions.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and training lowers the loss of the network on its sequence.

check_system(ElmanNetworkSystem(random_state=0))

# 200 epochs on the default stream predict the XOR bits and leave the random bits unpredictable.
system = ElmanNetworkSystem(random_state=0).prepare()
trajectory = system.simulate(horizon=np.arange(201))
np.testing.assert_allclose(trajectory.times, np.arange(201.0))
assert set(system.bindings_) == {'net.inputs.x', 'net.outputs.target', 'solver/xor_error', 'solver/random_error'}
assert trajectory.get_values('solver/xor_error')[-1] < 0.05
assert trajectory.get_values('solver/random_error')[-1] > 0.2
loss = trajectory.get_values('solver/loss')
assert loss[-1] < loss[0]

# A truncation of one step, Elman's original rule, still predicts the XOR bits better.
trajectory = ElmanNetworkSystem(truncation=1, random_state=0).prepare().simulate(horizon=500)
assert trajectory.get_values('solver/xor_error')[-1] < trajectory.get_values('solver/random_error')[-1]

# The default data hold the 996 windows of 12 bits that start at every third bit of 3000 bits.
data = ElmanNetworkSystem(random_state=0).prepare()._get_default_data()
assert dict(data['net.inputs.x'].sizes) == {'sample': 996, 'step': 12, 'member': 1}
assert dict(data['net.outputs.target'].sizes) == {'sample': 996, 'step': 12, 'member': 1}
np.testing.assert_array_equal(data['net.outputs.target'][:, :-1], data['net.inputs.x'][:, 1:])

# Windows the user gives, whose next bit is always 1, replace the stream, so every bit is predicted.
default = ElmanNetworkSystem(random_state=0).prepare()._get_default_data().isel(sample=slice(0, 300))
data = default.assign({'net.outputs.target': xr.ones_like(default['net.outputs.target'])})
system = ElmanNetworkSystem(random_state=0).prepare(data)
trajectory = system.simulate(horizon=30)
assert system.bindings_['net.outputs.target'][1] == 'drive'
assert trajectory.get_values('solver/random_error')[-1] < 0.05
assert trajectory.get_values('solver/xor_error')[-1] < 0.05
