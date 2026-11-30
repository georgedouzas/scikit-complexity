"""Test the `_base` module of `skcomplex.core.components.laws`."""

import dataclasses
import inspect

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var, vector

from skcomplex.core.components import laws
from skcomplex.core.components.laws import (
    BaseLaw,
    Call,
    ConstraintLaw,
    EventLaw,
    JumpLaw,
    NoiseLaw,
    RateLaw,
    RequirementsResult,
    UpdateLaw,
)
from skcomplex.core.components.spaces import LatticeNeighborhood
from skcomplex.core.enums import LawTag
from skcomplex.core.errors import ValidationError


def test_every_law_derives_from_the_law_base():
    """Test that every law class of the package derives from the law base and implements its hooks."""
    classes = [getattr(laws, name) for name in laws.__all__ if name.endswith('Law') and name != 'BaseLaw']
    assert classes
    for law in classes:
        assert issubclass(law, BaseLaw), law
        assert not inspect.isabstract(law), law


def _get_methods(klass):
    """Return the names of the methods a class defines itself, besides the special ones."""
    return {
        name
        for name, value in vars(klass).items()
        if not name.startswith('__') and (callable(value) or isinstance(value, classmethod | staticmethod))
    }


def test_law_base_lists_its_methods():
    """Test that the law base gives its targets, requirements, reads, value, and name, and has no `prepare`."""
    assert _get_methods(BaseLaw) == {
        '_check',
        '_get_targets',
        '_get_requirements',
        '_get_name',
        '_get_law_requirements',
        'get_requirements',
        '_get_value',
        '_get_fields',
        '_get_values',
        '_get_reads',
        '_is_function',
        '_evaluate',
        '_check_array',
        '_check_matrix',
        '_get_request_of',
        '_check_request',
        '_check_request_hyperedge',
        '_check_request_choice',
        '_check_request_duplication',
        '_check_request_further',
    }
    for name in ('prepare', 'get_params', 'set_params', 'get_tags', 'label'):
        assert not hasattr(BaseLaw, name), name


def test_law_is_a_frozen_value_equal_by_its_fields():
    """Test that a law cannot change, equals a law of the same class and fields, and changes by replacement."""
    n, r = var('n r')
    law = RateLaw(n, r * n, label='growth')
    assert dataclasses.is_dataclass(law)
    assert law == RateLaw(n, r * n, label='growth')
    assert law != RateLaw(n, r * n, label='decay')
    assert law != UpdateLaw(n, r * n, label='growth')
    with pytest.raises(dataclasses.FrozenInstanceError):
        law.value = 2 * n
    changed = dataclasses.replace(law, value=-r * n)
    assert (changed.target, changed.value, changed.label) == (n, -r * n, 'growth')
    assert changed.target is law.target


def test_law_gives_its_targets_reads_and_value():
    """Test that a rate law knows its targets and reads, and gives its rate at given values."""
    n, r = var('n r')
    law = RateLaw(n, r * n)
    assert law._get_value({'n': 10, 'r': 0.5}) == 5.0
    assert law._get_targets() == (n,)
    assert law._get_reads() == {n, r}


def test_targets_are_a_tuple():
    """Test that a law gives its targets as a tuple, and that laws without targets have none."""
    x, y = var('x y')
    assert RateLaw(x, 1)._get_targets() == (x,)
    assert UpdateLaw(
        y,
        {2: 1},
        neighborhood=LatticeNeighborhood(((-1,), (0,), (1,))),
        rule='totalistic',
    )._get_targets() == (y,)
    assert EventLaw(x - 1)._get_targets() == ()


def test_law_reads_the_symbols_of_its_nested_arguments():
    """Test that the reads of a law include the symbols inside vectors, sequences, and mappings."""
    x, y, a, b = var('x y a b')
    assert RateLaw(vector([x, y]), vector([a * x, b]))._get_reads() == {x, y, a, b}


def test_law_requirements_are_a_requirements_result():
    """Test that a rate law requires continuous time."""
    requirements = RateLaw(var('x'), 1)._get_requirements()
    assert isinstance(requirements, RequirementsResult)
    assert [time.time_tag for time in requirements.time] == ['continuous']


def test_law_rejects_a_numpy_array_value():
    """Test that a NumPy array, which NumPy builds from a scalar times a vector, is rejected with a fix."""
    with pytest.raises(ValidationError, match='NumPy array'):
        RateLaw(vector([var('x')]), np.float64(2.0) * vector([var('x')]))._check()


def _double(t, value):
    """Return twice a value."""
    return 2 * value


def test_values_flatten_calls_vectors_and_mappings():
    """Test that the values of a law give the arguments of calls, the components of vectors, and keys and values."""
    x, y, k = var('x y k')
    assert RateLaw(x, Call(_double, (k * x,)))._get_values() == [x, k * x]
    assert RateLaw(vector([x, y]), vector([y, -x]))._get_values() == [x, y, y, -x]
    assert JumpLaw(k * x, {x: -1, y: 1})._get_values() == [k * x, x, -1, y, 1, None, None, None, None]


def test_get_requirements_reads_every_law_class_without_an_instance():
    """Test that every public law class states its time and space before any law of it exists."""
    classes = [getattr(laws, name) for name in laws.__all__]
    for law in [
        item for item in classes if inspect.isclass(item) and issubclass(item, BaseLaw) and item is not BaseLaw
    ]:
        assert isinstance(law.get_requirements(), RequirementsResult)
    assert JumpLaw.get_requirements().time == RateLaw.get_requirements().time


def test_laws_give_their_kind_and_times():
    """Test that a law class gives its kind and the times it runs in."""
    assert (RateLaw.law_tag, NoiseLaw.law_tag) == ('rate', 'noise')
    times = {time.time_tag for time in ConstraintLaw(var('x'))._get_law_requirements().time}
    assert times == {'continuous', 'static'}


def test_every_core_law_names_a_known_kind():
    """Test that every law of the core names one of the law kinds of the tags."""
    for law in [item for item in vars(laws).values() if inspect.isclass(item) and issubclass(item, BaseLaw)]:
        if law is not BaseLaw:
            assert law.law_tag in set(LawTag), law.__name__


def test_check_checks_the_calls_a_law_holds():
    """Test that checking a law checks a call it holds as a field, such as a relative call with arguments."""
    n = var('n')
    RateLaw(n, Call(lambda t, n: n, (n,)))._check()
    with pytest.raises(ValidationError, match='relative'):
        RateLaw(n, Call(lambda t, values: 1.0, (n,), relative=True))._check()
