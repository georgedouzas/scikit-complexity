"""Test the `_conditions` module of `skcomplex.core.components.laws.utils`."""

import importlib.util
import warnings

import numpy as np
import pytest
from sage.all__sagemath_symbolics import sin, var

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import both, either, mod, where
from skcomplex.core.engine.problems._expression_printer import ExpressionPrinter
from skcomplex.core.systems import System


def _rate_system(label, state, rate, backend='auto', size=None, **values):
    """Return one element, or a group of a size, whose state changes at a rate, a function of the namespace."""
    laws = Interaction(
        'rate',
        roles={'target': label},
        laws=lambda s: [RateLaw(getattr(s.target, state).diff(s.t), rate(s))],
    )
    return System(elements=[Element(label, values=values, n_members=size)], interactions=[laws], backend=backend)


def test_functions_stay_unevaluated_on_symbols():
    """Test that conditions and remainders of symbols stay symbolic."""
    x = var('x')
    assert str(where(x < 0, -x, x)) == 'where(x < 0, -x, x)'
    assert str(mod(x, 2)) == 'mod(x, 2)'
    assert str(either(x < 0, x > 1)) == 'either(x < 0, x > 1)'


@pytest.mark.parametrize(
    ('expression', 'value', 'expected'),
    [
        (lambda x: where(x < 0, -x, x), -2, 2),
        (lambda x: where(either(x < 0, x > 1), 1, 0), 2, 1),
        (lambda x: where(both(x > 0, x < 1), 1, 0), 2, 0),
        (lambda x: mod(x, 1), -0.25, 0.75),
    ],
    ids=['where', 'either', 'both', 'mod'],
)
def test_functions_evaluate_on_numbers(expression, value, expected):
    """Test that conditions and remainders evaluate once their arguments are numbers."""
    x = var('x')
    assert float(expression(x).subs({x: value})) == pytest.approx(expected)


def test_functions_differentiate_by_branch():
    """Test that a condition differentiates each branch and keeps the condition."""
    x = var('x')
    assert str(where(x < 0, -(x**2), x**3).diff(x)) == 'where(x < 0, -2*x, 3*x^2)'


def test_functions_lower_to_numpy_and_numba(tmp_path):
    """Test that NumPy code evaluates conditions and remainders like the Python operators."""
    x = var('x')
    expression = where(either(x < 0, x > 2), -x, mod(x, 2))
    values = np.array([-1.5, 0.5, 3.5])
    function = ExpressionPrinter(time=var('t'), compiled=True).prepare([x]).apply([expression]).code_
    result = function(0.0, values)[0]
    assert np.allclose(result, [1.5, 0.5, -3.5])
    scalar = ExpressionPrinter('scalar').prepare().apply([expression]).code_[1][0]
    (tmp_path / 'printed.py').write_text(f'def value(x):\n    return {scalar}\n')
    specification = importlib.util.spec_from_file_location('printed', tmp_path / 'printed.py')
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    assert module.value(0.5) == 0.5
    assert 'np.where' in ExpressionPrinter().prepare().apply([expression]).code_[1][0]


def test_where_with_equal_branches_simplifies():
    """Test that the second derivative of a condition times a symbol is exactly zero."""
    x, y = var('x'), var('y')
    assert where(x < 0, 3, 3) == 3
    assert (where(x < 0, 1, 2) * y).diff(y, 2).is_trivial_zero()


def test_where_branch_not_chosen_raises_no_warning():
    """Test that NumPy evaluates a condition with a division in the discarded branch without warnings."""
    t, x = var('t'), var('x')
    function = ExpressionPrinter(time=t, compiled=True).prepare([x]).apply([where(x > 0, 1 / x, 0)]).code_
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert function(0.0, np.array([0.0, 2.0]))[0].tolist() == [0.0, 0.5]


def test_condition_on_a_nested_modulo_of_time_compiles():
    """Test that a condition whose side holds a modulo of time inside another function compiles and switches."""

    def rate(s):
        """Return 1 while the value is below the sine of a switch of time, and 0 otherwise."""
        return where(s.target.y < sin(where(mod(s.t, 2) < 1, 1, 0)), 1, 0)

    problem = _rate_system('n', 'y', rate, y=0.0).prepare()._problem
    assert problem.drift(0.5, problem.initial_state, problem.initial_parameters)[0] == 1.0
    assert problem.drift(1.5, problem.initial_state, problem.initial_parameters)[0] == 0.0
