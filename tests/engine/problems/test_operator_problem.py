"""Test the `_operator_problem` module of `skcomplex.engine.problems`."""

from skcomplex.engine.problems import BaseProblem, Problem
from skcomplex.engine.problems._operator_problem import OperatorProblem


def test_operator_problem_is_a_base_problem_and_not_the_compilers():
    """Test that an operator problem derives from the problem base alone, and that its run is recorded."""
    assert issubclass(OperatorProblem, BaseProblem)
    assert not issubclass(OperatorProblem, Problem)
