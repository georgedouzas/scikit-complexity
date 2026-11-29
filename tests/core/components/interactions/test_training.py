"""Test the `_training` module of `skcomplex.core.components.interactions`."""

from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.core.components import ObservableSpec
from skcomplex.core.components.interactions import TrainingInteraction
from skcomplex.core.enums import OptimizerKind
from skcomplex.core.errors import ValidationError

DATA = {'values': {'inputs.x': np.zeros((4, 3, 1))}}
LOSS = ObservableSpec('error', 0.0)


def _training(**arguments):
    """Return a training interaction of the readout weights of a nested system `net`."""
    arguments = {'data': DATA, **arguments}
    return TrainingInteraction('training', system='net', trained=['readout.W'], loss=LOSS, **arguments)


def test_check_unknown_optimizer():
    """Test that an unknown optimizer raises an error naming it and the supported ones."""
    with pytest.raises(ValidationError, match="'lbfgs-b'") as error:
        _training(optimizer='lbfgs-b').prepare()
    assert all(f"'{name}'" in str(error.value) for name in OptimizerKind)


@pytest.mark.parametrize(('name', 'value'), [('batch_size', 0), ('truncation', 1.5)])
def test_check_counts_that_are_not_positive_integers(name, value):
    """Test that a batch size or a truncation that is not a positive integer raises an error."""
    with pytest.raises(ValidationError, match=name):
        _training(**{name: value}).prepare()


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [
        ({'trained': []}, 'trains'),
        ({'data': [('values', {})]}, "data of 'training' is a list"),
        ({'data': {'inputs.x': np.zeros((4, 3))}}, "Unknown key 'inputs.x' in the data of 'training'"),
        ({'data': {}}, "values in the data of 'training'"),
        ({'data': {'values': {}}}, "values in the data of 'training'"),
        ({'data': {'values': {'inputs.x': np.zeros(5)}}}, "inputs.x in the data of 'training' have the shape"),
        ({'data': {'values': {1: np.zeros((5, 12))}}}, 'not 1'),
        ({'metrics': [ObservableSpec('loss', 0.0)]}, 'distinct labels'),
    ],
)
def test_check_trained_data_and_metrics(arguments, match):
    """Test that no trained parameter, bad data, or a metric labelled `loss` raise an error naming the training."""
    training = TrainingInteraction(
        'training',
        system='net',
        **{'trained': ['readout.W'], 'loss': LOSS, 'data': DATA, **arguments},
    )
    with pytest.raises(ValidationError, match=match):
        training.prepare()


def test_get_shape_counts_sequences_and_steps():
    """Test that the training counts the sequences and steps of the first array of its values."""
    data = {'values': {'inputs.x': np.zeros((5, 12, 1)), 'outputs.target': np.zeros((5, 12, 1))}}
    assert _training(data=data)._get_shape() == (5, 12)


def test_training_states_no_laws():
    """Test that the training states no laws, since the solver reads its settings."""
    assert _training(truncation=1).prepare(SimpleNamespace()).laws_ == []


def test_optimizer_params_take_the_defaults_of_the_optimizer():
    """Test that the settings of the optimizer are its defaults, with the given ones in place of them."""
    training = _training(optimizer='momentum', optimizer_params={'momentum': 0.5})
    assert {name: value for name, (value, _) in training._get_hyperparameters().items()} == {
        'learning_rate': 1e-3,
        'momentum': 0.5,
    }


@pytest.mark.parametrize(
    ('optimizer', 'params', 'match'),
    [('sgd', {'momentum': 0.5}, "unknown key 'momentum'"), ('adam', {'beta1': 1.5}, 'beta1=1.5')],
)
def test_optimizer_params_are_checked(optimizer, params, match):
    """Test that a setting the optimizer does not take, or one outside its domain, raises an error."""
    with pytest.raises(ValidationError, match=match):
        _training(optimizer=optimizer, optimizer_params=params)._check_arguments()
