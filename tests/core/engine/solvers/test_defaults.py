"""Test the `_defaults` module of `skcomplex.core.engine.solvers`."""

from skcomplex.core.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.core.enums import FormKind, OrderKind


def test_default_solvers_solve_their_form():
    """Test that the default solver of every form states that form in its tags."""
    for form, solver in DEFAULT_SOLVERS.items():
        tags = solver().get_tags().solver_tags
        assert form == tags.form or form in tags.other_forms


def test_default_ode_solver_lacks_noise():
    """Test that the default ODE solver runs rate laws but not noise laws."""
    law_forms = DEFAULT_SOLVERS[FormKind.ODE]().get_tags().solver_tags.law_forms
    assert 'rate' in law_forms
    assert 'noise' not in law_forms


def test_ode_solver_supports_integer_orders():
    """Test that the default ODE solver integrates only integer orders."""
    assert DEFAULT_SOLVERS[FormKind.ODE]().get_tags().solver_tags.orders == {OrderKind.INTEGER}
