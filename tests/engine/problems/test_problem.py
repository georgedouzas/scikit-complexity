"""Test the `_problem` module of `skcomplex.engine.problems`."""

from sage.all__sagemath_symbolics import I

from skcomplex.engine._utils import symbol, vector
from skcomplex.engine.problems import Problem


def test_problem_get_real_components_of():
    """Test `Problem.get_real_components_of` on a small case."""
    x, y = symbol('x'), symbol('y')
    assert str(Problem.get_real_components_of(vector([x + I * y, 2 * x]))) == '[x, y, 2*x]'
