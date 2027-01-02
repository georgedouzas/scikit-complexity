"""Test the `_base` module of `skcomplex.components.laws`."""

import dataclasses
import inspect

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var, vector

from skcomplex.components import laws
from skcomplex.components.laws import terms
from skcomplex.components.laws._law import BaseLaw
from skcomplex.components.laws.terms import (
    BaseTerm,
    ConstraintTerm,
    EventTerm,
    JumpTerm,
    NoiseTerm,
    RateTerm,
    UpdateTerm,
)
from skcomplex.components.spaces import Neighborhood
from skcomplex.enums import LawTag
from skcomplex.errors import ValidationError
from skcomplex.types import Call

TERMS = 9


def test_every_law_derives_from_the_law_base():
    """Test that the two laws derive from the law base and every term from the term base, with a kind and a class."""
    assert sorted(laws.__all__) == ['DynamicLaw', 'StaticLaw']
    for law in (laws.DynamicLaw, laws.StaticLaw):
        assert issubclass(law, BaseLaw), law
    classes = [getattr(terms, name) for name in sorted(terms.__all__) if name.endswith('Term') and name != 'BaseTerm']
    assert len(classes) == TERMS
    for term in classes:
        assert issubclass(term, BaseTerm), term
        assert not inspect.isabstract(term), term
        tags = term._get_tags().law_tags
        assert tags is not None, term
        assert tags.kind, term
        assert tags.form, term


def _get_methods(klass):
    """Return the names of the methods a class defines itself, besides the special ones."""
    return {
        name
        for name, value in vars(klass).items()
        if not name.startswith('__') and (callable(value) or isinstance(value, classmethod | staticmethod))
    }


def test_law_base_lists_its_methods():
    """Test that the law base gives its targets, tags, reads, value, and name, and has no `prepare`."""
    assert _get_methods(BaseTerm) == {
        '_check',
        '_get_targets',
        '_get_tags',
        '_get_tags_of_laws',
        '_get_law_tags',
        '_get_name',
        'get_tags',
        '_get_value',
        '_get_fields',
        '_get_argument_names',
        '_get_values',
        '_get_reads',
        '_is_function',
        '_evaluate',
        '_check_array',
        '_check_matrix',
        '_check_request',
        '_check_request_hyperedge',
        '_check_request_choice',
        '_check_request_duplication',
        '_check_request_further',
    }
    for name in ('prepare', 'get_params', 'set_params', 'label'):
        assert not hasattr(BaseTerm, name), name


def test_law_is_a_frozen_value_equal_by_its_fields():
    """Test that a law cannot change, equals a law of the same class and fields, and changes by replacement."""
    n, r = var('n r')
    law = RateTerm(n, r * n, label='growth')
    assert dataclasses.is_dataclass(law)
    assert law == RateTerm(n, r * n, label='growth')
    assert law != RateTerm(n, r * n, label='decay')
    assert law != UpdateTerm(n, r * n, label='growth')
    with pytest.raises(dataclasses.FrozenInstanceError):
        law.value = 2 * n
    changed = dataclasses.replace(law, value=-r * n)
    assert (changed.target, changed.value, changed.label) == (n, -r * n, 'growth')
    assert changed.target is law.target


def test_law_gives_its_targets_reads_and_value():
    """Test that a rate law knows its targets and reads, and gives its rate at given values."""
    n, r = var('n r')
    law = RateTerm(n, r * n)
    assert law._get_value({'n': 10, 'r': 0.5}) == 5.0
    assert law._get_targets() == (n,)
    assert law._get_reads() == {n, r}


def test_targets_are_a_tuple():
    """Test that a law gives its targets as a tuple, and that laws without targets have none."""
    x, y = var('x y')
    assert RateTerm(x, 1)._get_targets() == (x,)
    assert UpdateTerm(
        y,
        {2: 1},
        neighborhood=Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        rule='totalistic',
    )._get_targets() == (y,)
    assert EventTerm(x - 1)._get_targets() == ()


def test_law_reads_the_symbols_of_its_nested_arguments():
    """Test that the reads of a law include the symbols inside vectors, sequences, and mappings."""
    x, y, a, b = var('x y a b')
    assert RateTerm(vector([x, y]), vector([a * x, b]))._get_reads() == {x, y, a, b}


def test_get_tags_states_the_kind_form_and_time_of_a_law():
    """Test that a rate law gives the rate kind and form and continuous time as tags."""
    tags = RateTerm.get_tags()
    assert tags.kind == 'law'
    assert (tags.law_tags.kind, tags.law_tags.form, tags.law_tags.time) == ('rate', 'rate', {'continuous'})


def test_law_rejects_a_numpy_array_value():
    """Test that a NumPy array, which NumPy builds from a scalar times a vector, is rejected with a fix."""
    with pytest.raises(ValidationError, match='NumPy array'):
        RateTerm(vector([var('x')]), np.float64(2.0) * vector([var('x')]))._check()


def _double(t, value):
    """Return twice a value."""
    return 2 * value


def test_values_flatten_calls_vectors_and_mappings():
    """Test that the values of a law give the arguments of calls, the components of vectors, and keys and values."""
    x, y, k = var('x y k')
    assert RateTerm(x, Call(_double, (k * x,)))._get_values() == [x, k * x]
    assert RateTerm(vector([x, y]), vector([y, -x]))._get_values() == [x, y, y, -x]
    assert JumpTerm(k * x, {x: -1, y: 1})._get_values() == [k * x, x, -1, y, 1, None, None, None, None]


def test_get_tags_reads_every_law_class_without_an_instance():
    """Test that every public law class states its tags before any law of it exists."""
    classes = [getattr(laws, name) for name in laws.__all__]
    for law in [
        item for item in classes if inspect.isclass(item) and issubclass(item, BaseTerm) and item is not BaseTerm
    ]:
        assert law.get_tags().law_tags is not None, law.__name__
    assert JumpTerm.get_tags().law_tags.time == RateTerm.get_tags().law_tags.time


def test_laws_give_their_kind_and_times():
    """Test that a law class gives its kind and the times it runs in."""
    assert (RateTerm.get_tags().law_tags.kind, NoiseTerm.get_tags().law_tags.kind) == ('rate', 'noise')
    assert ConstraintTerm(var('x'))._get_law_tags().time == {'continuous', 'static'}


def test_every_core_law_names_a_known_kind():
    """Test that every law of the core names one of the law kinds of the tags."""
    for law in [item for item in vars(laws).values() if inspect.isclass(item) and issubclass(item, BaseTerm)]:
        if law is not BaseTerm:
            assert law.get_tags().law_tags.kind in set(LawTag), law.__name__


def test_check_checks_the_calls_a_law_holds():
    """Test that checking a law checks a call it holds as a field, such as a relative call with arguments."""
    n = var('n')
    RateTerm(n, Call(lambda t, n: n, (n,)))._check()
    with pytest.raises(ValidationError, match='relative'):
        RateTerm(n, Call(lambda t, values: 1.0, (n,), relative=True))._check()
