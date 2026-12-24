"""Test the `_law` module of `skcomplex.components.laws`."""

import pytest
from sage.all__sagemath_symbolics import var
from sklearn.base import clone

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import System

X, K = var('x k')
POSITIONAL: tuple[object, ...] = (X, -K * X)
INVALID = [
    ({'rate': 'minus', 'update': 0}, '`update` and `rate` exclude each other'),
    ({'update': 0, 'increment': 1}, '`update` and `increment` exclude each other'),
    ({'rate': 'minus', 'jumps': {'birth': {'probability': 0.1, 'change': 1}}}, 'Give the jump a `frequency`'),
    ({'update': 0, 'jumps': {'birth': {'frequency': 0.1, 'change': 1}}}, 'Give the jump a `probability`'),
    ({'jumps': {'birth': {'waiting': 1.0, 'frequency': 0.1}}}, 'needs one clock'),
    ({'jumps': {'birth': {'waiting': 1.0, 'change': 1}}}, 'excludes `change`'),
    ({'jumps': {'birth': {'frequency': 0.1, 'size': 1}}}, "takes no key 'size'"),
    ({'events': {'floor': {'reset': 0}}}, "needs the key 'when'"),
    ({'rate': 'minus', 'noise_params': {'colour': 'pink'}}, "`noise_params` takes no key 'colour'"),
    ({'update': 0, 'update_params': {'schedule': 'random'}}, 'the solver parameter `schedules`'),
]


def _get_system(law: object) -> System:
    """Return a system of one value `x` whose interaction states one law."""
    return System(
        elements=[Element('x', values={'x': 1.0})],
        interactions=[Interaction('change', roles={'target': 'x'}, laws=lambda s: [law(s.target.x)])],
    )


def _get_dynamic_law(x: object, fields: dict[str, object]) -> DynamicLaw:
    """Return a dynamic law on `x` with fields where the string `'minus'` stands for `-x`."""
    values = {name: -x if value == 'minus' else value for name, value in fields.items()}
    jumps = {
        name: {key: {x: item} if key == 'change' else item for key, item in jump.items()}
        for name, jump in (values.pop('jumps', None) or {}).items()
    }
    events = {
        name: {key: {x: item} if key == 'reset' else item for key, item in event.items()}
        for name, event in (values.pop('events', None) or {}).items()
    }
    return DynamicLaw(target=x, label='bad', jumps=jumps or None, events=events or None, **values)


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
    assert params == {
        'constraint': None,
        'objective': X**2,
        'over': [X],
        'active': None,
        'objective_params': None,
        'label': 'cost',
    }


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


@pytest.mark.parametrize(('fields', 'message'), INVALID)
def test_dynamic_law_checks(fields: dict[str, object], message: str) -> None:
    """Test that preparing a system raises an error naming the law, its field, and its interaction."""
    with pytest.raises(ValidationError, match=message) as info:
        _get_system(lambda x: _get_dynamic_law(x, fields)).prepare()
    assert "DynamicLaw 'bad'" in str(info.value)
    assert "interaction 'change'" in str(info.value)


@pytest.mark.parametrize(
    ('fields', 'message'),
    [
        ({'constraint': 'zero', 'objective': 'square'}, '`constraint` and `objective` exclude each other'),
        ({}, 'needs a `constraint` or an `objective`'),
        ({'constraint': 'zero', 'active': 'zero'}, '`active` needs an `objective`'),
        ({'objective': 'square', 'objective_params': {'colour': 1}}, "`objective_params` takes no key 'colour'"),
        ({'constraint': 'zero', 'objective_params': {'duals': True}}, '`objective_params` needs an `objective`'),
    ],
)
def test_static_law_checks(fields: dict[str, object], message: str) -> None:
    """Test that preparing a system raises an error naming the static law and its fields."""

    def get_law(x: object) -> StaticLaw:
        values = {
            name: x - 1 if value == 'zero' else x**2 if value == 'square' else value for name, value in fields.items()
        }
        return StaticLaw(label='bad', **values)

    with pytest.raises(ValidationError, match=message) as info:
        _get_system(get_law).prepare()
    assert "StaticLaw 'bad'" in str(info.value)
