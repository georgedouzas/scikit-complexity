"""Test the `_linear_program` module of `skcomplex.core.components.laws`."""

import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.laws._linear_program import _LinearObjective, _LinearProgramLaw
from skcomplex.core.errors import ValidationError

V, W = var('v w')


def test_get_tags_takes_continuous_discrete_or_static_time():
    """Test that the law is a constraint of the linear program form in continuous, discrete, or static time."""
    tags = _LinearProgramLaw([V], [V <= 1])._get_law_tags()
    assert (tags.kind, tags.form, tags.time) == ('constraint', 'linear program', {'continuous', 'discrete', 'static'})


def test_prepare_targets_the_variables():
    """Test that the targets of the law are its variables."""
    assert _LinearProgramLaw([V, W], [V + W <= 1])._get_targets() == (V, W)


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        (([], []), 'at least one variable'),
        (([V], [V + 1]), 'Sage relation'),
        (([V], [V < 1]), 'Sage relation'),
    ],
)
def test_check_rejects_a_malformed_program(arguments, message):
    """Test that a program without variables, a malformed constraint, or a malformed objective is rejected."""
    with pytest.raises(ValidationError, match=message):
        _LinearProgramLaw(*arguments)._check()


def test_check_rejects_an_unknown_policy_and_sense():
    """Test that an unknown choice for constraints that cannot all hold and an unknown sense are rejected."""
    with pytest.raises(ValidationError, match='raise, zero, hold'):
        _LinearProgramLaw([V], [V <= 1], infeasible='stop')._check()
    with pytest.raises(ValidationError, match='max, min'):
        _LinearProgramLaw([V], [V <= 1], [_LinearObjective(V, sense='most')])._check()
