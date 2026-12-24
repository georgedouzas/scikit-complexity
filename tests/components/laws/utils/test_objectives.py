"""Test the `_objectives` module of `skcomplex.components.laws.utils`."""

import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.components.laws.utils import final, integral
from skcomplex.components.laws.utils._objectives import _RunObjective
from skcomplex.errors import ValidationError

X, U, Q = var('x u q')


def test_run_objective_collects_the_running_and_the_terminal_costs():
    """Test that a sum of multiples of `integral` and `final` gives the running and the terminal cost."""
    running, terminal = _RunObjective._get_costs(Q * integral(X**2) + integral(U**2) / 2 + final(3 * X**2) + 5)
    assert bool(running == Q * X**2 + U**2 / 2)
    assert bool(terminal == 3 * X**2)


def test_objective_of_values_has_no_run_costs():
    """Test that an objective without `integral` and `final` is no run objective."""
    assert _RunObjective._get_costs(X**2 + U) is None
    assert _RunObjective._get_costs(1.0) is None


@pytest.mark.parametrize(
    'objective',
    [integral(X) * integral(U), integral(X) ** 2, integral(final(X))],
)
def test_run_costs_need_a_sum_of_multiples(objective):
    """Test that a product, a power, or a nesting of the helpers is no run objective."""
    with pytest.raises(ValidationError, match='adds up multiples of `integral` and `final`'):
        _RunObjective._get_costs(objective)


def test_run_helpers_are_found_inside_containers():
    """Test that `integral` and `final` are found inside dicts, lists, and tuples, and not in plain values."""
    assert _RunObjective._holds_helpers({X: integral(X)})
    assert _RunObjective._holds_helpers([1, (final(U),)])
    assert not _RunObjective._holds_helpers({X: X + 1, 'k': [U]})
