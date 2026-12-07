"""Test the `_gradient_descent` module of `skcomplex.core.engine.solvers`."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from sklearn.base import clone

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import contraction
from skcomplex.core.engine.backends import NumpyBackend
from skcomplex.core.engine.solvers import GradientDescentSolver
from skcomplex.core.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.core.enums import OptimizerKind
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Observable, Role, Step
from skcomplex.systems.computer_science.neural_networks import ElmanNetworkSystem

RATES = {'alpha': 1.1, 'beta': 0.4, 'gamma': 0.4, 'delta': 0.1}
TIMES = np.linspace(0.4, 20.0, 50)
DATA = {'values': {'inputs.x': np.zeros((4, 3, 1))}}
LOSS = Observable('error', 0.0)


def _elman(**settings):
    """Return the system of an Elman network that trains."""
    return ElmanNetworkSystem(**{'random_state': 0, **settings}).prepare().system_


def _solver(**arguments):
    """Return a solver that trains the readout weights of a nested system `net`."""
    return GradientDescentSolver(**{'system': 'net', 'trained': ['readout.W'], 'loss': LOSS, 'data': DATA, **arguments})


def _sequences(solver):
    """Return the number of sequences of the dataset of a solver."""
    return len(next(iter(solver.data['values'].values())))


def _steps(solver):
    """Return the number of inner steps of the dataset of a solver."""
    return np.shape(next(iter(solver.data['values'].values())))[1]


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
    pair = s.target
    return [RateLaw(pair.prey.diff(s.t), pair.alpha * pair.prey - pair.beta * pair.prey * pair.predator)]


def _predator_rate(s):
    """Return the rate of the predators."""
    pair = s.target
    return [RateLaw(pair.predator.diff(s.t), pair.delta * pair.prey * pair.predator - pair.gamma * pair.predator)]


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
        elements=[PairElement('pair', **{name: 1.3 * value for name, value in RATES.items()})],
        interactions=[
            Interaction('prey_rate', roles={'target': 'pair'}, laws=_prey_rate),
            Interaction('predator_rate', roles={'target': 'pair'}, laws=_predator_rate),
        ],
    )
    data = {
        'values': {
            'pair.observed_prey': solution.y[0][np.newaxis],
            'pair.observed_predator': solution.y[1][np.newaxis],
        },
        'times': TIMES,
    }
    solver = GradientDescentSolver(
        system='lv',
        trained=[f'pair.{name}' for name in RATES],
        loss=Observable('error', _squared_error),
        data=data,
        optimizer=optimizer,
        optimizer_params={'learning_rate': learning_rate},
        batch_size=1,
    )
    return System('fitting', systems=[system], solver=solver)


def _trajectory(system, until, **arguments):
    """Return the trajectory of a system that trains, run with the seed 0."""
    return system.set_params(random_state=0).prepare().simulate(until=until, **arguments)


def _gradient(system, rate=1.0):
    """Return the gradient of the loss of the whole dataset, from the change of one full batch step of SGD."""
    solver = system.solver
    solver.set_params(optimizer='sgd', optimizer_params={'learning_rate': rate}, batch_size=_sequences(solver))
    trajectory = _trajectory(system, 1)
    names = trajectory.problem.states.names
    return {name: (trajectory.get_values(name)[0] - trajectory.get_values(name)[1]) / rate for name in names}


def _loss(system, values):
    """Return the loss of the whole dataset at given trained values, the reporter of frame 0."""
    trajectory = system.set_params(random_state=0).prepare().simulate(until=1, initial_state=values)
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
        ({'data': [('values', {})]}, 'data of GradientDescentSolver is a list'),
        ({'data': {'inputs.x': np.zeros((4, 3))}}, "Unknown key 'inputs.x' in the data"),
        ({'data': {}}, 'values in the data'),
        ({'data': {'values': {}}}, 'values in the data'),
        ({'data': {'values': {'inputs.x': np.zeros(5)}}}, 'inputs.x in the data of GradientDescentSolver have the'),
        ({'data': {'values': {1: np.zeros((5, 12))}}}, 'not 1'),
        ({'metrics': [Observable('loss', 0.0)]}, 'distinct labels'),
    ],
)
def test_check_system_trained_data_and_metrics(arguments, match):
    """Test that no nested system, no trained parameter, bad data, or a metric labelled `loss` raise an error."""
    with pytest.raises(ValidationError, match=match):
        _solver(**arguments).prepare()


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
    problem = _elman(n_bits=60).prepare().simulate(until=0).problem
    assert DEFAULT_SOLVERS[problem.form] is GradientDescentSolver
    assert problem.inner.backend == 'jax'


def test_epochs_as_frames():
    """Test that every frame is one epoch and frame 0 holds the initial weights of the inner system."""
    system = _elman(n_bits=60)
    weights = system.systems[0].interactions[2].W
    trajectory = _trajectory(system, 5)
    assert trajectory.times.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert trajectory.get_values('net/readout.W').shape == (6, 1, 4)
    np.testing.assert_array_equal(trajectory.get_values('net/readout.W')[0], weights)


def test_time_between_frames():
    """Test that a fraction of an epoch between frames raises an error naming the value."""
    with pytest.raises(ValidationError, match=r'0\.5.*whole number of epochs'):
        _elman(n_bits=60).prepare().simulate(until=2, dt=0.5)


def test_loss_at_the_start():
    """Test that the loss at frame 0 is the mean of the loss over NumPy runs of the inner system on every sequence."""
    system = _elman(n_bits=30)
    data, net = system.solver.data['values'], system.systems[0]
    sequences, steps = _sequences(system.solver), _steps(system.solver)
    trajectory = _trajectory(system, 1)
    error = Observable('error', group='outputs', kind='sum', expression=_output_error)
    losses = []
    for row in range(sequences):
        inputs, targets = data['inputs.x'][row], data['outputs.target'][row]
        schedule = {
            'inputs.x': lambda t, values=inputs: values[min(round(t), len(values) - 1)],
            'outputs.target': lambda t, values=targets: values[max(round(t) - 1, 0)],
        }
        run = (
            net.set_params(backend=NumpyBackend())
            .set_params(observables=[error])
            .prepare()
            .simulate(until=steps, schedule=schedule)
        )
        losses.append(run.get_values('error')[1:].mean())
    assert trajectory.get_values('solver/loss')[0] == pytest.approx(np.mean(losses), abs=1e-10)


def test_masked_steps():
    """Test that the loss and its gradient do not depend on the outputs at steps of weight 0."""
    system, other = _elman(n_bits=60), _elman(n_bits=60)
    data = system.solver.data['values']
    weights = np.ones((_sequences(system.solver), _steps(system.solver)))
    weights[:, :3] = 0.0
    targets = data['outputs.target'].copy()
    targets[:, :3] = 1.0 - targets[:, :3]
    system.solver.set_params(data={'values': dict(data), 'weights': weights})
    other.solver.set_params(data={'values': {**data, 'outputs.target': targets}, 'weights': weights})
    gradient, changed = _gradient(system), _gradient(other)
    for name, value in gradient.items():
        np.testing.assert_allclose(changed[name], value, atol=1e-12)


def test_same_seed():
    """Test that two runs with the same seed record equal trajectories."""
    first, second = _trajectory(_elman(n_bits=60), 20), _trajectory(
        _elman(n_bits=60),
        20,
    )
    np.testing.assert_array_equal(first.states, second.states)
    np.testing.assert_array_equal(first.get_values('solver/loss'), second.get_values('solver/loss'))


def test_updates_per_epoch():
    """Test that 996 sequences in batches of 16 give 63 updates per epoch."""
    system = _elman()
    problem = system.prepare().simulate(until=0).problem
    stepper = clone(system.solver).prepare(dataclasses.replace(problem, random_state=0, until=1))
    stepper.apply(Step(0.0, problem.initial_state, problem.initial_parameters, 1.0))
    assert int(stepper.optimizer_state_.inner_state[0].count) == 63


def test_zero_learning_rate():
    """Test that a learning rate of 0 keeps every trained parameter at its initial value."""
    system = _elman(n_bits=60, learning_rate=0.0)
    states = _trajectory(system, 5).states
    np.testing.assert_array_equal(states[-1], states[0])


def test_learning_rate_schedule():
    """Test that a schedule that halves the learning rate every 50 epochs halves the recorded parameter."""
    schedule = {'solver.learning_rate': lambda t: 0.05 * 0.5 ** (t // 50)}
    values = _trajectory(_elman(n_bits=30), 150, schedule=schedule).get_values(
        'solver.learning_rate',
    )
    assert values[[49, 50, 100, 150]].tolist() == pytest.approx([0.05, 0.025, 0.0125, 0.00625])


def test_gradient_against_finite_differences():
    """Test that the gradient of the loss of an Elman network agrees with central finite differences."""
    system = _elman(n_bits=30)
    gradient = _gradient(system)
    problem = system.prepare()._problem
    step = 1e-6
    for name in problem.states.names:
        value = np.asarray(problem.states.read(problem.initial_state, name), dtype=float)
        index = np.unravel_index(0, value.shape) if value.shape else ()
        up, down = value.copy(), value.copy()
        up[index] += step
        down[index] -= step
        difference = (_loss(system, {name: up}) - _loss(system, {name: down})) / (2 * step)
        assert gradient[name][index] == pytest.approx(difference, rel=1e-6, abs=1e-9)


def test_full_and_truncated_gradients():
    """Test that truncation changes the gradient of the input weights but not of the readout weights."""
    full, truncated = _gradient(_elman(n_bits=30)), _gradient(
        _elman(n_bits=30, truncation=1),
    )
    assert not np.allclose(full['net/input.D'], truncated['net/input.D'])
    np.testing.assert_allclose(full['net/readout.W'], truncated['net/readout.W'], atol=1e-12)


def test_gradient_through_an_ode():
    """Test that the gradient of the squared error of a Lotka-Volterra system agrees with finite differences."""
    gradient = _gradient(_fitting(), rate=1e-6)
    problem = _fitting().prepare()._problem
    step = 1e-6
    for name in problem.states.names:
        value = float(problem.states.read(problem.initial_state, name))
        up = _fitting().set_params(random_state=0).prepare().simulate(until=1, initial_state={name: value + step})
        down = _fitting().set_params(random_state=0).prepare().simulate(until=1, initial_state={name: value - step})
        loss_up, loss_down = (item.get_values('solver/loss')[0] for item in (up, down))
        assert gradient[name] == pytest.approx((loss_up - loss_down) / (2 * step), rel=1e-5)


def test_lotka_volterra_fit():
    """Test that Adam fits the four rates of a Lotka-Volterra system within 1% and lowers the loss 10^4 times."""
    trajectory = _trajectory(_fitting(), 500)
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
        x = context.target.x
        self.laws_: list[BaseLaw] = [RateLaw(x.diff(context.t), contraction(context.T, x, x))]


def _node_error(member):
    """Return the squared error of the state of a node to its target."""
    return (member.x - member.target) ** 2


def test_tensor_trains():
    """Test that the gradient of an adaptive tensor of order 3 read through a contraction agrees with differences."""
    rng = np.random.default_rng(0)
    tensor = rng.normal(0.0, 0.3, (4, 4, 4))
    inner = System(
        'community',
        elements=[Element('species', values={'x': np.full(4, 0.5), 'target': np.zeros(4)}, n_members=4)],
        interactions=[CubicInteraction('cubic', target='species', T=tensor)],
    )
    data = {'values': {'species.target': rng.uniform(0.4, 0.8, (1, 5, 4))}, 'times': np.linspace(0.2, 1.0, 5)}
    loss = Observable('error', group='species', kind='sum', expression=_node_error)
    solver = GradientDescentSolver(system='community', trained=['cubic.T'], loss=loss, data=data)
    system = System('fitting', systems=[inner], solver=solver)
    gradient = _gradient(system, rate=1e-6)['community/cubic.T']
    step = 1e-6
    for index in [(0, 0, 0), (1, 2, 3), (3, 1, 0)]:
        up, down = tensor.copy(), tensor.copy()
        up[index] += step
        down[index] -= step
        difference = _loss(system, {'community/cubic.T': up}) - _loss(system, {'community/cubic.T': down})
        assert gradient[index] == pytest.approx(difference / (2 * step), rel=1e-6)


def test_trained_system_agrees_with_training():
    """Test that the inner system with the trained values of the last frame records the loss the law evaluates."""
    system = _elman(n_bits=30)
    data, net = system.solver.data['values'], system.systems[0]
    steps = _steps(system.solver)
    trajectory = _trajectory(system, 3)
    trained = {name: trajectory.get_values(name)[-1] for name in trajectory.problem.states.names}
    single = _elman(n_bits=30)
    first = {'values': {path: values[:1] for path, values in data.items()}}
    single.solver.set_params(data=first, metrics=())
    expected = _loss(single, trained)
    for interaction, name in zip(net.interactions, ('D', 'A', 'W'), strict=True):
        interaction.set_params(**{name: trained[f'net/{interaction.label}.{name}']})
    net.elements[1].set_params(b=trained['net/hidden.b'])
    net.elements[2].set_params(c=trained['net/outputs.c'])
    inputs, targets = data['inputs.x'][0], data['outputs.target'][0]
    schedule = {
        'inputs.x': lambda t: inputs[min(round(t), len(inputs) - 1)],
        'outputs.target': lambda t: targets[max(round(t) - 1, 0)],
    }
    error = Observable('error', group='outputs', kind='sum', expression=_output_error)
    run = (
        net.set_params(backend=NumpyBackend())
        .set_params(observables=[error])
        .prepare()
        .simulate(until=steps, schedule=schedule)
    )
    assert run.get_values('error')[1:].mean() == pytest.approx(expected, abs=1e-10)
