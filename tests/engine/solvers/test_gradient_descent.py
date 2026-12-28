"""Test the `_gradient_descent` module of `skcomplex.engine.solvers`."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from sage.all__sagemath_symbolics import exp
from scipy.integrate import solve_ivp
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import contraction, reduction
from skcomplex.engine.backends import NumpyBackend
from skcomplex.engine.solvers import GradientDescentSolver
from skcomplex.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.enums import OptimizerKind
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Array, Observable, Role, Step, check_random_state

from ...conftest import _horizon

RATES = {'alpha': 1.1, 'beta': 0.4, 'gamma': 0.4, 'delta': 0.1}
TIMES = np.linspace(0.4, 20.0, 50)
LOSS = Observable('error', 0.0)
TRAINED = ('input.D', 'recurrence.A', 'readout.W', 'hidden.b', 'outputs.c')
WEIGHT_SCALE = 0.5

pytestmark = pytest.mark.extra('learning')


def _input_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the drive `u <- D x` of the hidden units in the phase `drive`."""
    return [
        DynamicLaw(
            target=s.get_value('hidden.u'),
            update=reduction(s.get_value('inputs.x'), weights=s.get_value('D')),
            label='drive',
        ),
    ]


def _recurrence_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next activity `s <- sigmoid(A s + u + b)` of the hidden units in the phase `hidden`."""
    hidden = s.get_value('hidden')
    activity = 1 / (1 + exp(-(reduction(hidden.s, weights=s.get_value('A')) + hidden.u + hidden.b)))
    return [DynamicLaw(target=hidden.s, update=activity, label='hidden')]


def _readout_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next prediction `y <- sigmoid(W s + c)` of the output units in the phase `readout`."""
    outputs = s.get_value('outputs')
    prediction = 1 / (1 + exp(-(reduction(s.get_value('hidden.s'), weights=s.get_value('W')) + outputs.c)))
    return [DynamicLaw(target=outputs.y, update=prediction, label='readout')]


def _temporal_xor(n_bits: int, rng: np.random.Generator) -> Array:
    """Return a stream of bits in which every third bit is the exclusive or of the two bits before it."""
    bits = rng.integers(0, 2, n_bits).astype(float)
    triples = n_bits // 3
    bits[2 : 3 * triples : 3] = np.logical_xor(bits[0 : 3 * triples : 3], bits[1 : 3 * triples : 3])
    return bits


def _xor_data(bits: Array, window: int) -> dict[str, xr.DataArray]:
    """Return the windows of a stream that start at every third bit, the next bits as targets, and the metric masks."""
    starts = np.arange(0, len(bits) - window, 3)
    inputs = np.stack([bits[start : start + window] for start in starts])
    targets = np.stack([bits[start + 1 : start + window + 1] for start in starts])
    xor = np.broadcast_to(np.arange(window) % 3 == 1, inputs.shape).astype(float)
    return {
        'net.inputs.x': xr.DataArray(inputs[..., np.newaxis], dims=('sample', 'step', 'member')),
        'net.outputs.target': xr.DataArray(targets[..., np.newaxis], dims=('sample', 'step', 'member')),
        'solver/xor_error': xr.DataArray(xor, dims=('sample', 'step')),
        'solver/random_error': xr.DataArray(1.0 - xor, dims=('sample', 'step')),
    }


def _elman(
    *,
    n_hidden: int = 4,
    n_bits: int = 3000,
    window: int = 12,
    learning_rate: float = 0.05,
    truncation: int | None = None,
) -> tuple[System, dict[str, xr.DataArray]]:
    """Return the system of an Elman network that trains on a temporal XOR stream and its training data, by variable.

    The nested system `net` holds one input unit, the hidden units, and one output unit, and its solver trains the
    weights and the biases with Adam on the squared error of predicting the next bit, in batches of 16 sequences.
    """
    rng = check_random_state(0)
    bits = _temporal_xor(n_bits, rng)
    net = System(
        'net',
        components=[
            Element('inputs', values={'x': 0.0}, n_members=1),
            Element('hidden', values={'s': 0.5, 'u': 0.0, 'b': 0.0}, n_members=n_hidden),
            Element('outputs', values={'y': 0.5, 'c': 0.0, 'target': 0.0}, n_members=1),
            Interaction(
                'input',
                roles={'target': 'hidden', 'source': 'inputs'},
                constants={'D': rng.normal(0.0, WEIGHT_SCALE, (n_hidden, 1))},
                laws=_input_laws,
            ),
            Interaction(
                'recurrence',
                roles={'target': 'hidden'},
                constants={'A': rng.normal(0.0, WEIGHT_SCALE, (n_hidden, n_hidden))},
                laws=_recurrence_laws,
            ),
            Interaction(
                'readout',
                roles={'target': 'outputs', 'source': 'hidden'},
                constants={'W': rng.normal(0.0, WEIGHT_SCALE, (1, n_hidden))},
                laws=_readout_laws,
            ),
        ],
    )
    solver = GradientDescentSolver(
        system='net',
        trained=TRAINED,
        loss=Observable('error', group='outputs', kind='sum', expression=_output_error),
        optimizer_params={'learning_rate': learning_rate},
        batch_size=16,
        truncation=truncation,
        metrics=(
            Observable('xor_error', group='outputs', kind='sum', expression=_output_error),
            Observable('random_error', group='outputs', kind='sum', expression=_output_error),
        ),
    )
    return System(components=[net], solver=solver), _xor_data(bits, window)


def _solver(**arguments):
    """Return a solver that trains the readout weights of a nested system `net`."""
    return GradientDescentSolver(**{'system': 'net', 'trained': ['readout.W'], 'loss': LOSS, **arguments})


def _training(label, values, times=None):
    """Return the training data of the constants of a nested system, arrays over sequences and steps."""
    coordinates = {} if times is None else {'step': np.asarray(times, dtype=float)}
    variables = {}
    for path, value in values.items():
        array = np.asarray(value, dtype=float)
        dims = (
            'sample',
            'step',
            *('member',)[: array.ndim - 2],
            *(f'{path}_dim_{i}' for i in range(1, array.ndim - 2)),
        )
        variables[f'{label}.{path}'] = xr.DataArray(array, dims=dims, coords=coordinates)
    return variables


def _starts(values):
    """Return start values as data variables, each over dimensions of its own."""
    return {
        name: xr.DataArray(np.asarray(value), dims=[f'{name}_dim_{i}' for i in range(np.ndim(value))])
        for name, value in values.items()
    }


def _sequences(data):
    """Return the number of sequences of training data."""
    return data['net.inputs.x'].sizes['sample']


def _steps(data):
    """Return the number of inner steps of training data."""
    return data['net.inputs.x'].sizes['step']


def _drive(inputs, targets):
    """Return the drive data of one sequence for a run of the network alone.

    The input of frame `t` is the input of step `t`, and the target of frame `t` is the target of step `t - 1`.
    """
    times = np.arange(len(inputs) + 1.0)
    steps = times.astype(int)
    return times, {
        'inputs.x': (times, inputs[np.minimum(steps, len(inputs) - 1)]),
        'outputs.target': (times, targets[np.maximum(steps - 1, 0)]),
    }


class PairElement(Element):
    """Prey and predators with rates to fit and observed abundances."""

    def __init__(
        self,
        label: str,
        *,
        prey: float = 10.0,
        predator: float = 5.0,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        delta: float = 1.0,
        observed_prey: float = 0.0,
        observed_predator: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.prey = prey
        self.predator = predator
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.observed_prey = observed_prey
        self.observed_predator = observed_predator


def _prey_rate(s):
    """Return the rate of the prey."""
    pair = s.get_value('pair')
    return [
        DynamicLaw(
            target=pair.prey.diff(s.get_value('time')),
            rate=pair.alpha * pair.prey - pair.beta * pair.prey * pair.predator,
        ),
    ]


def _predator_rate(s):
    """Return the rate of the predators."""
    pair = s.get_value('pair')
    return [
        DynamicLaw(
            target=pair.predator.diff(s.get_value('time')),
            rate=pair.delta * pair.prey * pair.predator - pair.gamma * pair.predator,
        ),
    ]


def _squared_error(s):
    """Return the squared error of the abundances to the observed ones."""
    return (s.pair.prey - s.pair.observed_prey) ** 2 + (s.pair.predator - s.pair.observed_predator) ** 2


def _output_error(member):
    """Return the squared error of the prediction of an output unit."""
    return (member.y - member.target) ** 2


def _fitting(learning_rate=0.05, optimizer='adam'):
    """Return a system that fits the rates of a Lotka-Volterra system, started 30% off, to its series."""
    solution = solve_ivp(
        lambda t, z: [
            RATES['alpha'] * z[0] - RATES['beta'] * z[0] * z[1],
            RATES['delta'] * z[0] * z[1] - RATES['gamma'] * z[1],
        ],
        (0.0, 20.0),
        [10.0, 5.0],
        t_eval=TIMES,
        rtol=1e-12,
        atol=1e-12,
    )
    system = System(
        'lv',
        components=[
            PairElement('pair', **{name: 1.3 * value for name, value in RATES.items()}),
            Interaction('prey_rate', roles={'target': 'pair'}, laws=_prey_rate),
            Interaction('predator_rate', roles={'target': 'pair'}, laws=_predator_rate),
        ],
    )
    data = _training(
        'lv',
        {'pair.observed_prey': solution.y[0][np.newaxis], 'pair.observed_predator': solution.y[1][np.newaxis]},
        TIMES,
    )
    solver = GradientDescentSolver(
        system='lv',
        trained=[f'pair.{name}' for name in RATES],
        loss=Observable('error', _squared_error),
        optimizer=optimizer,
        optimizer_params={'learning_rate': learning_rate},
        batch_size=1,
    )
    return System('fitting', components=[system], solver=solver), data


def _trajectory(system, training, until, **arguments):
    """Return the trajectory of a system that trains on its training data, run with the seed 0."""
    return system.set_params(random_state=0).prepare(training).simulate(until, **arguments)


def _gradient(system, training, rate=1.0):
    """Return the gradient of the loss of the whole dataset, from the change of one full batch step of SGD."""
    sequences = next(iter(training.values())).sizes['sample']
    system.solver.set_params(optimizer='sgd', optimizer_params={'learning_rate': rate}, batch_size=sequences)
    trajectory = _trajectory(system, training, 1)
    names = trajectory.problem.states.names
    return {name: (trajectory.get_values(name)[0] - trajectory.get_values(name)[1]) / rate for name in names}


def _loss(system, training, values):
    """Return the loss of the whole dataset at given trained values, the reporter of frame 0."""
    trajectory = system.set_params(random_state=0).prepare({**training, **_starts(values)}).simulate(horizon=1)
    return trajectory.get_values('solver/loss')[0]


def test_check_unknown_precision():
    """Test that an unknown precision raises an error."""
    with pytest.raises(ValidationError, match='float16'):
        _solver(precision='float16').prepare()


def test_check_unknown_optimizer():
    """Test that an unknown optimizer raises an error naming it and the supported ones."""
    with pytest.raises(ValidationError, match="'lbfgs-b'") as error:
        _solver(optimizer='lbfgs-b').prepare()
    assert all(f"'{name}'" in str(error.value) for name in OptimizerKind)


@pytest.mark.parametrize(('name', 'value'), [('batch_size', 0), ('truncation', 1.5)])
def test_check_counts_that_are_not_positive_integers(name, value):
    """Test that a batch size or a truncation that is not a positive integer raises an error."""
    with pytest.raises(ValidationError, match=name):
        _solver(**{name: value}).prepare()


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [
        ({'system': None}, 'nested system None'),
        ({'trained': []}, 'trains'),
        ({'loss': None}, 'observables'),
        ({'metrics': [Observable('loss', 0.0)]}, 'distinct labels'),
    ],
)
def test_check_system_trained_and_metrics(arguments, match):
    """Test that no nested system, no trained constant, or a metric labelled `loss` raise an error."""
    with pytest.raises(ValidationError, match=match):
        _solver(**arguments).prepare()


def test_check_training_data_of_the_wrong_shape():
    """Test that training data without the shape of their constant after sequences and steps raise an error."""
    system, data = _elman(n_bits=60)
    inputs = data['net.inputs.x'].isel(member=0, drop=True)
    with pytest.raises(ValidationError, match=r'inputs\.x the shape'):
        system.prepare({**data, 'net.inputs.x': inputs})


@pytest.mark.parametrize(
    ('optimizer', 'params', 'match'),
    [('sgd', {'momentum': 0.5}, "unknown key 'momentum'"), ('adam', {'beta1': 1.5}, 'beta1=1.5')],
)
def test_check_optimizer_params(optimizer, params, match):
    """Test that a setting the optimizer does not take, or one outside its domain, raises an error."""
    with pytest.raises(ValidationError, match=match):
        _solver(optimizer=optimizer, optimizer_params=params).prepare()


def test_learning_solver_runs_on_jax():
    """Test that a system whose solver trains compiles a learning problem whose nested system runs on JAX."""
    system, data = _elman(n_bits=60)
    problem = system.prepare(data).simulate(horizon=0).problem
    assert DEFAULT_SOLVERS[problem.form] is GradientDescentSolver
    assert problem.inner.backend == 'jax'


def test_epochs_as_frames():
    """Test that every frame is one epoch and frame 0 holds the initial weights of the inner system."""
    system, data = _elman(n_bits=60)
    weights = system._get_systems()[0]._get_interactions()[2].constants['W']
    trajectory = _trajectory(system, data, 5)
    assert trajectory.times.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert trajectory.get_values('net/readout.W').shape == (6, 1, 4)
    np.testing.assert_array_equal(trajectory.get_values('net/readout.W')[0], weights)


def test_time_between_frames():
    """Test that a fraction of an epoch between frames raises an error naming the value."""
    system, data = _elman(n_bits=60)
    system.prepare(data)
    with pytest.raises(ValidationError, match=r'0\.5, which is not a whole step'):
        system.simulate(horizon=_horizon(2, 0.5))


def test_loss_at_the_start():
    """Test that the loss at frame 0 is the mean of the loss over NumPy runs of the inner system on every sequence."""
    system, data = _elman(n_bits=30)
    net = system._get_systems()[0]
    trajectory = _trajectory(system, data, 1)
    error = Observable('error', group='outputs', kind='sum', expression=_output_error)
    losses = []
    for row in range(_sequences(data)):
        inputs, targets = data['net.inputs.x'].values[row], data['net.outputs.target'].values[row]
        times, drive = _drive(inputs, targets)
        run = (
            net.set_params(backend=NumpyBackend()).set_params(observables=[error]).prepare().simulate(times, data=drive)
        )
        losses.append(run.get_values('error')[1:].mean())
    assert trajectory.get_values('solver/loss')[0] == pytest.approx(np.mean(losses), abs=1e-10)


def test_masked_steps():
    """Test that the loss and its gradient do not depend on the outputs at steps of weight 0."""
    (system, data), (other, _) = _elman(n_bits=60), _elman(n_bits=60)
    weights = np.ones((_sequences(data), _steps(data)))
    weights[:, :3] = 0.0
    targets = data['net.outputs.target'].copy()
    targets[:, :3] = 1.0 - targets[:, :3]
    masked = {**data, 'solver/loss': xr.DataArray(weights, dims=('sample', 'step'))}
    gradient, changed = _gradient(system, masked), _gradient(other, {**masked, 'net.outputs.target': targets})
    for name, value in gradient.items():
        np.testing.assert_allclose(changed[name], value, atol=1e-12)


def test_same_seed():
    """Test that two runs with the same seed record equal trajectories."""
    first, second = _trajectory(*_elman(n_bits=60), 20), _trajectory(*_elman(n_bits=60), 20)
    np.testing.assert_array_equal(first.states, second.states)
    np.testing.assert_array_equal(first.get_values('solver/loss'), second.get_values('solver/loss'))


def test_updates_per_epoch():
    """Test that 996 sequences in batches of 16 give 63 updates per epoch."""
    system, data = _elman()
    problem = system.prepare(data).simulate(horizon=0).problem
    stepper = clone(system.solver).prepare(dataclasses.replace(problem, random_state=0, until=1))
    stepper.apply(Step(0.0, problem.initial_state, problem.initial_constants, 1.0))
    assert int(stepper.optimizer_state_.inner_state[0].count) == 63


def test_zero_learning_rate():
    """Test that a learning rate of 0 keeps every trained constant at its initial value."""
    states = _trajectory(*_elman(n_bits=60, learning_rate=0.0), 5).states
    np.testing.assert_array_equal(states[-1], states[0])


def test_learning_rate_schedule():
    """Test that a schedule that halves the learning rate every 50 epochs halves the recorded constant."""
    times = np.arange(151.0)
    rates = {'solver.learning_rate': (times, 0.05 * 0.5 ** (times // 50))}
    values = _trajectory(*_elman(n_bits=30), times, data=rates).get_values('solver.learning_rate')
    assert values[[49, 50, 100, 150]].tolist() == pytest.approx([0.05, 0.025, 0.0125, 0.00625])


@pytest.mark.slow
def test_gradient_against_finite_differences():
    """Test that the gradient of the loss of an Elman network agrees with central finite differences."""
    system, data = _elman(n_bits=30)
    gradient = _gradient(system, data)
    problem = system.prepare(data)._problem
    step = 1e-6
    for name in problem.states.names:
        value = np.asarray(problem.states.read(problem.initial_state, name), dtype=float)
        index = np.unravel_index(0, value.shape) if value.shape else ()
        up, down = value.copy(), value.copy()
        up[index] += step
        down[index] -= step
        difference = (_loss(system, data, {name: up}) - _loss(system, data, {name: down})) / (2 * step)
        assert gradient[name][index] == pytest.approx(difference, rel=1e-6, abs=1e-9)


def test_full_and_truncated_gradients():
    """Test that truncation changes the gradient of the input weights but not of the readout weights."""
    full, truncated = _gradient(*_elman(n_bits=30)), _gradient(*_elman(n_bits=30, truncation=1))
    assert not np.allclose(full['net/input.D'], truncated['net/input.D'])
    np.testing.assert_allclose(full['net/readout.W'], truncated['net/readout.W'], atol=1e-12)


@pytest.mark.slow
def test_gradient_through_an_ode():
    """Test that the gradient of the squared error of a Lotka-Volterra system agrees with finite differences."""
    gradient = _gradient(*_fitting(), rate=1e-6)
    system, data = _fitting()
    problem = system.prepare(data)._problem
    step = 1e-6
    for name in problem.states.names:
        value = float(problem.states.read(problem.initial_state, name))
        loss_up, loss_down = (_loss(_fitting()[0], data, {name: value + sign * step}) for sign in (1, -1))
        assert gradient[name] == pytest.approx((loss_up - loss_down) / (2 * step), rel=1e-5)


def test_lotka_volterra_fit():
    """Test that Adam fits the four rates of a Lotka-Volterra system within 1% and lowers the loss 10^4 times."""
    trajectory = _trajectory(*_fitting(), 500)
    for name, value in RATES.items():
        assert trajectory.get_values(f'lv/pair.{name}')[-1] == pytest.approx(value, rel=1e-2)
    loss = trajectory.get_values('solver/loss')
    assert loss[-1] < 1e-4 * loss[0]


class CubicInteraction(Interaction):
    """Rate of every member of a group, the contraction of a tensor of order 3 with the states."""

    def __init__(self, label: str, *, target: Role, T: object = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.T = T

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the contraction of the tensor with the states."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x.diff(context.get_value('time')), rate=contraction(context.get_value('T'), x, x)),
        ]


def _node_error(member):
    """Return the squared error of the state of a node to its target."""
    return (member.x - member.target) ** 2


@pytest.mark.slow
def test_tensor_trains():
    """Test that the gradient of an adaptive tensor of order 3 read through a contraction agrees with differences."""
    rng = np.random.default_rng(0)
    tensor = rng.normal(0.0, 0.3, (4, 4, 4))
    inner = System(
        'community',
        components=[
            Element('species', values={'x': np.full(4, 0.5), 'target': np.zeros(4)}, n_members=4),
            CubicInteraction('cubic', target='species', T=tensor),
        ],
    )
    data = _training('community', {'species.target': rng.uniform(0.4, 0.8, (1, 5, 4))}, np.linspace(0.2, 1.0, 5))
    loss = Observable('error', group='species', kind='sum', expression=_node_error)
    solver = GradientDescentSolver(system='community', trained=['cubic.T'], loss=loss)
    system = System('fitting', components=[inner], solver=solver)
    gradient = _gradient(system, data, rate=1e-6)['community/cubic.T']
    step = 1e-6
    for index in [(0, 0, 0), (1, 2, 3), (3, 1, 0)]:
        up, down = tensor.copy(), tensor.copy()
        up[index] += step
        down[index] -= step
        difference = _loss(system, data, {'community/cubic.T': up}) - _loss(system, data, {'community/cubic.T': down})
        assert gradient[index] == pytest.approx(difference / (2 * step), rel=1e-6)


def test_trained_system_agrees_with_training():
    """Test that the inner system with the trained values of the last frame records the loss the law evaluates."""
    system, data = _elman(n_bits=30)
    net = system._get_systems()[0]
    trajectory = _trajectory(system, data, 3)
    trained = {name: trajectory.get_values(name)[-1] for name in trajectory.problem.states.names}
    single, _ = _elman(n_bits=30)
    first = {name: data[name][:1] for name in ('net.inputs.x', 'net.outputs.target')}
    single.solver.set_params(metrics=())
    expected = _loss(single, first, trained)
    for interaction, name in zip(net._get_interactions(), ('D', 'A', 'W'), strict=True):
        interaction.set_params(**{name: trained[f'net/{interaction.label}.{name}']})
    net._get_elements()[1].set_params(b=trained['net/hidden.b'])
    net._get_elements()[2].set_params(c=trained['net/outputs.c'])
    times, drive = _drive(data['net.inputs.x'].values[0], data['net.outputs.target'].values[0])
    error = Observable('error', group='outputs', kind='sum', expression=_output_error)
    run = net.set_params(backend=NumpyBackend()).set_params(observables=[error]).prepare().simulate(times, data=drive)
    assert run.get_values('error')[1:].mean() == pytest.approx(expected, abs=1e-10)
