"""Test the passes and checks of the fractional formalism: fractional noise, the fractional form, and orders."""

from dataclasses import replace

import numpy as np
import pytest

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import fractional
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import FractionalSolver, RungeKuttaSolver
from skcomplex.enums import FormKind, OrderKind
from skcomplex.errors import ValidationError
from skcomplex.systems import System


def _system(label, laws, size=None, **settings):
    """Return one element, or a group of a size, with the value `x` and parameter `D`.

    The element carries the given laws of its namespace.
    """
    rule = Interaction('rule', roles={'target': label}, laws=lambda s: laws(s.target))
    element = Element(label, values={'x': 0.0, 'D': 1.0}, n_members=size)
    return System(elements=[element], interactions=[rule], **settings)


def _relaxing(**settings):
    """Return an element whose value relaxes with a Caputo derivative of order 0.6."""
    return _system('r', lambda r: [DynamicLaw(target=fractional(r.x, 0.6), rate=-r.x)], **settings)


def test_validate_fractional_state_with_rk4_names_fractional_solvers():
    """Test that a fractional state with the solver rk4 gives one error naming the state and the fractional solvers."""
    report = PassCompiler(solver=RungeKuttaSolver()).prepare(_relaxing()).report_
    assert [issue.code for issue in report.errors] == ['order-unsupported']
    assert 'r.x' in report.errors[0].message
    assert 'FractionalSolver' in report.errors[0].fix


def test_validate_order_out_of_range_names_interval():
    """Test that a state of order 1.5 gives one error naming the element and the interval of fractional orders."""
    report = (
        PassCompiler().prepare(_system('a', lambda a: [DynamicLaw(target=fractional(a.x, 1.5), rate=-a.x)])).report_
    )
    assert [issue.code for issue in report.errors] == ['value']
    assert report.errors[0].path == 'rule'
    assert '(0, 1], but got 1.5' in report.errors[0].message


def test_validate_fractional_state_with_backend_without_orders():
    """Test that a backend that declares no fractional orders is reported for a fractional state."""

    class IntegerBackend(NumpyBackend):
        """NumPy backend that integrates integer orders alone."""

        def _get_tags(self):
            tags = super()._get_tags()
            return replace(tags, backend_tags=replace(tags.backend_tags, orders=frozenset({OrderKind.INTEGER})))

    report = PassCompiler(backend=IntegerBackend()).prepare(_relaxing()).report_
    assert [issue.code for issue in report.errors] == ['order-unsupported']
    assert 'fractional orders' in report.errors[0].fix
    assert PassCompiler(backend=NumbaBackend()).prepare(_relaxing()).report_.ok


def test_validate_noise_on_fractional_state_is_unsupported():
    """Test that a noise law on a fractional state is reported, since no fractional solver runs noise laws."""

    def laws(a):
        return [DynamicLaw(target=fractional(a.x, 0.6), rate=0 * a.x), DynamicLaw(target=a.x, noise=0.1)]

    with pytest.raises(ValidationError, match=r'a\.x has a fractional derivative of order 0\.6 and a derivative'):
        _system('a', laws).prepare()


def test_validate_fractional_state_with_fractional_solver():
    """Test that a fractional state with a fractional solver and default settings is valid."""
    assert PassCompiler().prepare(_relaxing()).report_.ok
    assert PassCompiler(solver=FractionalSolver(method='l1')).prepare(_relaxing()).report_.ok
    assert PassCompiler(solver=FractionalSolver(method='grunwald-letnikov')).prepare(_relaxing()).report_.ok


def test_compiler_rejects_a_hurst_index_out_of_range():
    """Test that a Hurst index of 1 names the element and the value and states the open interval."""
    with pytest.raises(
        ValidationError,
        match=r'rule: The Hurst index of the noise of x_f is 1.0. Give a number in \(0, 1\)',
    ):
        _system('f', lambda f: [DynamicLaw(target=f.x, noise=1, noise_params={'hurst': 1.0})]).prepare()


def test_compiler_rejects_a_state_dependent_fractional_amplitude():
    """Test that a fractional amplitude that reads its own state names the state and the supported case."""
    with pytest.raises(ValidationError, match=r'depends on the state f.x. Only state-independent amplitudes'):
        _system('f', lambda f: [DynamicLaw(target=f.x, noise=f.x, noise_params={'hurst': 0.7})]).prepare()


def test_compiler_lowers_a_hurst_index_of_one_half_to_noise():
    """Test that fractional noise of Hurst index 1/2 compiles to an ordinary noise row with no fractional rows."""
    problem = (
        _system('f', lambda f: [DynamicLaw(target=f.x, noise=f.x, noise_params={'hurst': 0.5})], 3).prepare()._problem
    )
    plain = _system('f', lambda f: [DynamicLaw(target=f.x, noise=f.x)], 3).prepare()._problem
    assert problem.form == FormKind.SDE
    assert problem.fractional == ()
    assert np.array_equal(problem.noise_rows, plain.noise_rows)


def test_compiler_records_the_hurst_index_of_fractional_rows():
    """Test that fractional rows of a group record the Hurst index of every row from the parameters."""
    problem = (
        _system('f', lambda f: [DynamicLaw(target=f.x, noise=(2 * f.D) ** 0.5, noise_params={'hurst': 0.3})], 4)
        .prepare()
        ._problem
    )
    rows = problem.fractional[0]
    assert rows.positions.tolist() == [0, 1, 2, 3]
    assert np.allclose(rows.hurst(problem.initial_parameters), 0.3)
