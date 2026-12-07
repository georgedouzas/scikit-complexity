"""Test the `BaseProblem` class."""

import numpy as np

from skcomplex.core.engine._utils import symbol
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.problems import BaseProblem, Layout
from skcomplex.core.enums import FormKind
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.populations import PopulationElement


def test_a_problem_answers_the_runtime_trivially_by_default():
    """A problem without the fields of a form answers the questions of the runtime trivially."""
    layout = Layout(())
    problem = BaseProblem(FormKind.ODE, layout, layout, np.zeros(0), np.zeros(0), symbol('t'))
    assert (problem.stochastic, problem.adaptive_parameters, problem.get_lattice_shape('a.n')) == (False, {}, None)


def test_get_namespace_nests_the_symbols_by_element():
    """The namespace of a problem holds the symbol of every state under its element, and the time."""
    system = System(elements=[PopulationElement('rabbits')])
    problem = PassCompiler().prepare(system).apply().problem_
    namespace = problem.get_namespace()
    assert (str(namespace.rabbits.x), str(namespace.t)) == ('x_rabbits', 't')
