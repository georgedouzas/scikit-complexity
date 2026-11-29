"""Test the `_draws` module of `skcomplex.core.components.laws.utils`."""

import importlib
from multiprocessing.reduction import ForkingPickler

import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.laws.utils import draw
from skcomplex.core.components.laws.utils._draws import draws_in
from skcomplex.core.errors import ValidationError


def test_draw_merges_uses_of_one_name():
    """Test that two uses of one draw name are one symbolic value."""
    assert str(draw('u', 'uniform', loc=0, scale=1) - draw('u', 'uniform')) == '0'


def test_draw_keeps_different_names_apart():
    """Test that draws with different names stay two values."""
    assert str(draw('u', 'uniform') - draw('v', 'uniform')) == 'uniform_u(0, 1) - uniform_v(0, 1)'


def test_draw_rejects_names_that_are_not_identifiers():
    """Test that a draw name must be a valid Python name."""
    with pytest.raises(ValidationError, match='valid Python name'):
        draw('two words', 'norm')


def test_draw_rejects_empty_weights():
    """Test that a categorical draw needs at least one weight."""
    with pytest.raises(ValidationError, match='at least one weight'):
        draw('k', 'categorical', weights=[])


@pytest.mark.parametrize(
    ('distribution', 'parameters', 'match'),
    [('norm', {'mean': 0}, 'takes the arguments loc, scale'), ('bernoulli', {}, 'needs the argument p')],
)
def test_draw_checks_the_parameters_of_builtin_distributions(distribution, parameters, match):
    """Test that a draw of a distribution every backend draws itself takes only its scipy parameters."""
    with pytest.raises(ValidationError, match=match):
        draw('x', distribution, **parameters)


def test_draws_in_finds_nested_draws():
    """Test that draws in the arguments of other draws are found, and other expressions hold none."""
    x = var('x')
    found = draws_in(x + draw('flip', 'bernoulli', p=draw('p', 'uniform')))
    assert sorted(item.name for item in found) == ['flip', 'p']
    assert draws_in(x + 1) == []


def test_draw_of_a_scipy_distribution_keeps_its_keywords():
    """Test that a draw from a `scipy.stats` distribution keeps its name and its arguments by keyword."""
    (found,) = draws_in(draw('wait', 'gamma', a=2.0, scale=var('s')))
    assert (found.sampled, found.name, found.distribution) == (True, 'wait', 'gamma')
    assert found.parameters == {'a': 2.0, 'scale': var('s')}


def test_draw_pickles_with_its_name():
    """Test that a draw survives pickling with its kind and name."""
    restored = ForkingPickler.loads(ForkingPickler.dumps(draw('k', 'categorical', weights=[1, 2])))
    (found,) = draws_in(restored)
    assert (found.distribution, found.name) == ('categorical', 'k')


def test_draw_has_no_derivative():
    """Test that a draw differentiates to zero."""
    x = var('x')
    assert draw('u', 'uniform', scale=x).diff(x) == 0


def test_relaxed_draws_keep_their_relaxation():
    """Test that a relaxed draw keeps its temperature and hard flag, and differs from the exact draw."""
    (found,) = draws_in(draw('flip', 'bernoulli', p=0.5, temperature=0.2, hard=True))
    assert (found.temperature, found.hard) == (0.2, True)
    assert str(found.call) == 'bernoulli_flip_relaxed0_2_hard(0.5)'
    assert str(draw('flip', 'bernoulli', p=0.5) - draw('flip', 'bernoulli', p=0.5, temperature=0.2)) != '0'


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [({'temperature': 0.0}, 'positive temperature'), ({'hard': True}, 'only with a temperature')],
)
def test_relaxed_draws_reject_invalid_relaxations(arguments, match):
    """Test that a relaxation needs a positive temperature, and `hard` needs a temperature."""
    with pytest.raises(ValidationError, match=match):
        draw('k', 'categorical', weights=[1, 2], **arguments)


def test_draw_functions_have_one_import_path():
    """Test that the law namespace defines the draw function and no other public core package exports it."""
    law_utils = importlib.import_module('skcomplex.core.components.laws.utils')
    components = importlib.import_module('skcomplex.core.components')
    assert law_utils.draw.__module__ == 'skcomplex.core.components.laws.utils._draws'
    assert not any(hasattr(components, name) for name in ('draw', 'draws_in'))


def test_draw_rejects_a_distribution_that_is_not_a_name():
    """Test that a distribution given as an object, not by its name in `scipy.stats`, raises an error."""
    with pytest.raises(ValidationError, match="such as 'norm' or 'pareto'"):
        draw('wait', object())
