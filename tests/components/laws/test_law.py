"""Test the `_law` module of `skcomplex.components.laws`."""

import pytest
from sage.all__sagemath_symbolics import var
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw, StaticLaw

X, K = var('x k')
POSITIONAL: tuple[object, ...] = (X, -K * X)


def test_positional_arguments() -> None:
    """Test that both laws refuse positional arguments."""
    with pytest.raises(TypeError):
        DynamicLaw(*POSITIONAL)
    with pytest.raises(TypeError):
        StaticLaw(*POSITIONAL[:1])


def test_params_of_dynamic_law() -> None:
    """Test that a dynamic law lists its fields as its parameters."""
    params = DynamicLaw(target=X, rate=-K * X).get_params()
    assert params['target'] is X
    assert bool(params['rate'] == -K * X)
    assert params['label'] == ''
    assert all(value is None for name, value in params.items() if name not in {'target', 'rate', 'label'})


def test_params_of_static_law() -> None:
    """Test that a static law lists its fields as its parameters."""
    params = StaticLaw(objective=X**2, over=[X], label='cost').get_params()
    assert params == {'constraint': None, 'objective': X**2, 'over': [X], 'active': None, 'label': 'cost'}


def test_set_params() -> None:
    """Test that `set_params` changes a field and returns the law."""
    law = DynamicLaw(target=X, rate=-K * X)
    assert law.set_params(rate=-X) is law
    assert bool(law.rate == -X)


def test_clone() -> None:
    """Test that a clone holds the same fields, shares the expressions, and changes alone."""
    law = DynamicLaw(target=X, rate=-K * X, jumps={'birth': {'frequency': K, 'change': {X: 1}}})
    copy = clone(law)
    assert copy is not law
    assert copy.rate is law.rate
    assert copy.jumps == law.jumps
    assert copy.jumps is not law.jumps
    copy.set_params(rate=-X)
    assert bool(law.rate == -K * X)


@pytest.mark.parametrize('law', [DynamicLaw, StaticLaw])
def test_law_is_no_component(law: type) -> None:
    """Test that a law has no `prepare` and no `run`."""
    assert not hasattr(law, 'prepare')
    assert not hasattr(law, 'run')
