"""Test the `_learning_compiler` module of `skcomplex.engine.compile` through `PassCompiler`."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from sage.all__sagemath_symbolics import Expression, exp

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import JaxBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.problems._learning_problem import LearningProblem
from skcomplex.engine.solvers import GradientDescentSolver, RungeKuttaSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable

from ...conftest import CallableGrowthInteraction, HoldingElement

TRAINED = ('input.D', 'recurrence.A', 'readout.W', 'hidden.b', 'outputs.c')
N_HIDDEN = 4
pytestmark = pytest.mark.extra('learning')


def _drive_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the drive `u = D x` of the hidden units, in the phase `drive`."""
    return [
        DynamicLaw(
            target=s.get_value('hidden.u'),
            update=reduction(s.get_value('inputs.x'), weights=s.get_value('D')),
            label='drive',
        ),
    ]


def _recurrence_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the activity `s <- sigmoid(A s + u + b)` of the hidden units, in the phase `hidden`."""
    hidden = s.get_value('hidden')
    activity = 1 / (1 + exp(-(reduction(hidden.s, weights=s.get_value('A')) + hidden.u + hidden.b)))
    return [DynamicLaw(target=hidden.s, update=activity, label='hidden')]


def _readout_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the prediction `y <- sigmoid(W s + c)` of the output units, in the phase `readout`."""
    outputs = s.get_value('outputs')
    return [
        DynamicLaw(
            target=outputs.y,
            update=1 / (1 + exp(-(reduction(s.get_value('hidden.s'), weights=s.get_value('W')) + outputs.c))),
            label='readout',
        ),
    ]


def _squared_error(member: SimpleNamespace) -> Expression:
    """Return the squared error of the prediction of an output unit."""
    return (member.y - member.target) ** 2


def _elman_network(random_state: int) -> System:
    """Return an Elman network `net` of one input, four hidden, and one output unit, which a solver trains."""
    rng = np.random.default_rng(random_state)
    net = System(
        'net',
        components=[
            Element('inputs', values={'x': 0.0}, n_members=1),
            Element('hidden', values={'s': 0.5, 'u': 0.0, 'b': 0.0}, n_members=N_HIDDEN),
            Element('outputs', values={'y': 0.5, 'c': 0.0, 'target': 0.0}, n_members=1),
            Interaction(
                'input',
                roles={'target': 'hidden', 'source': 'inputs'},
                constants={'D': rng.normal(0.0, 0.5, (N_HIDDEN, 1))},
                laws=_drive_laws,
            ),
            Interaction(
                'recurrence',
                roles={'target': 'hidden'},
                constants={'A': rng.normal(0.0, 0.5, (N_HIDDEN, N_HIDDEN))},
                laws=_recurrence_laws,
            ),
            Interaction(
                'readout',
                roles={'target': 'outputs', 'source': 'hidden'},
                constants={'W': rng.normal(0.0, 0.5, (1, N_HIDDEN))},
                laws=_readout_laws,
            ),
        ],
    )
    solver = GradientDescentSolver(
        system='net',
        trained=TRAINED,
        loss=Observable('error', group='outputs', kind='sum', expression=_squared_error),
        optimizer_params={'learning_rate': 0.05},
        batch_size=16,
        metrics=(
            Observable('xor_error', group='outputs', kind='sum', expression=_squared_error),
            Observable('random_error', group='outputs', kind='sum', expression=_squared_error),
        ),
    )
    return System(components=[net], solver=solver)


def _elman(**changes):
    """Return a small Elman network whose solver takes some changed settings."""
    system = _elman_network(0).prepare().system_
    system.solver.set_params(**changes)
    return system


def _issues(system, **arguments):
    """Return the issues the pass compiler reports for a system, compiled with the solver of the system."""
    return PassCompiler(**{'solver': system.solver, **arguments}).prepare(system).report_.issues


def _codes(system, **arguments):
    """Return the codes of the issues the pass compiler reports for a system."""
    return [issue.code for issue in _issues(system, **arguments)]


def _squared(member):
    """Return a squared error that reads a variable the output units do not have."""
    return (member.y - member.missing) ** 2


def test_compile_a_system_that_trains_into_a_learning_problem():
    """Test that a system that trains compiles into a learning problem.

    The problem holds its trained constants and hyperparameters.
    """
    system = _elman()
    problem = PassCompiler(solver=system.solver).prepare(system).apply().problem_
    assert isinstance(problem, LearningProblem)
    assert problem.states.get_entry('net/readout.W').shape == (1, 4)
    assert problem.constants.names == ['solver.learning_rate', 'solver.beta1', 'solver.beta2']
    assert problem.inner is not None
    assert problem.inner.backend == 'jax'


def test_untrained_constant_path():
    """Test that a trained path that is no constant of the nested system names the path and the constants."""
    issues = _issues(_elman(trained=['readout.V']))
    assert [issue.code for issue in issues] == ['learning-trained-path']
    assert issues[0].path == 'solver'
    assert 'readout.V' in issues[0].message
    assert 'readout.W' in issues[0].message


def test_the_named_constants_are_trained_with_no_marker():
    """Test that the weights and biases the training names are adaptive states, though nothing declares them so."""
    system = _elman()
    compiler = PassCompiler(solver=system.solver).prepare(system)
    assert compiler.report_.ok
    assert set(TRAINED) <= set(compiler.learning_.inner_.states.names)
    assert 'inputs.x' in compiler.learning_.inner_.constants.names


def test_unknown_loss():
    """Test that a loss that reads a variable the nested system does not have names the loss and the variable."""
    loss = Observable('error', group='outputs', kind='sum', expression=_squared)
    issues = _issues(_elman(loss=loss))
    assert [issue.code for issue in issues] == ['learning-unknown-observable']
    assert 'error' in issues[0].message
    assert 'missing' in issues[0].message


def test_shape_mismatch():
    """Test that training data of another trailing shape name the path and both shapes when the system prepares."""
    data = xr.Dataset(
        {
            'net.inputs.x': (('sample', 'step', 'channel'), np.zeros((16, 12, 2))),
            'net.outputs.target': (('sample', 'step', 'member'), np.zeros((16, 12, 1))),
        },
    )
    with pytest.raises(ValidationError, match=r'inputs\.x the shape \(16, 12, 2\), but it needs \(16, 12, 1\)'):
        _elman_network(0).prepare(data)


def test_not_differentiable():
    """Test that a nested system holding a law given as a Python callable cannot be differentiated."""
    net = System(
        'net',
        components=[HoldingElement('cells', n_members=2), CallableGrowthInteraction('growth', target='cells')],
    )
    loss = Observable('size', group='cells', kind='sum', variable='n')
    solver = GradientDescentSolver(system='net', trained=['growth.r'], loss=loss)
    issues = _issues(System('fit', components=[net], solver=solver))
    assert [issue.code for issue in issues] == ['learning-not-differentiable']
    assert 'discrete map or ordinary differential equations' in issues[0].message


def test_optimizer_settings_are_constants_of_the_problem():
    """Test that the settings of the optimizer are constants, with the given ones in place of the defaults."""
    system = _elman(optimizer='momentum', optimizer_params={'momentum': 0.5})
    problem = PassCompiler(solver=system.solver).prepare(system).apply().problem_
    values = dict(zip(problem.constants.names, problem.initial_constants.tolist(), strict=True))
    assert values == {'solver.learning_rate': 1e-3, 'solver.momentum': 0.5}


def test_nested_system_that_is_missing():
    """Test that a solver that trains a nested system the system does not hold names the nested systems."""
    issues = _issues(_elman(system='forest'))
    assert [issue.code for issue in issues] == ['learning-system']
    assert 'net' in issues[0].fix


def test_system_that_does_not_train():
    """Test that a solver other than the learning solver compiles the system as a system that does not train."""
    system = _elman()
    compiler = PassCompiler(solver=RungeKuttaSolver()).prepare(system)
    assert compiler.learning_ is None


def test_training_steps_once_per_epoch_without_a_time():
    """Test that a system that trains and declares no time steps once per epoch, with no issue."""
    assert _codes(_elman()) == []


def test_training_runs_on_the_jax_backend():
    """Test that a system that trains accepts the JAX backend."""
    assert _codes(_elman(), backend=JaxBackend()) == []
