"""Test the `_contractions` module of `skcomplex.components.laws.utils`."""

from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import contraction
from skcomplex.components.laws.utils._contractions import contractions_in
from skcomplex.engine.backends import JaxBackend, NumbaBackend, NumpyBackend
from skcomplex.errors import ParamError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role

BACKENDS = pytest.mark.parametrize(
    'backend',
    [NumpyBackend, NumbaBackend, pytest.param(JaxBackend, marks=pytest.mark.extra('learning'))],
    ids=['numpy', 'numba', 'jax'],
)
SLOW_NUMBA_BACKENDS = pytest.mark.parametrize(
    'backend',
    [
        NumpyBackend,
        pytest.param(NumbaBackend, marks=pytest.mark.slow),
        pytest.param(JaxBackend, marks=pytest.mark.extra('learning')),
    ],
    ids=['numpy', 'numba', 'jax'],
)


class CubicInteraction(Interaction):
    """Rate of every member of a group, the contraction of a tensor of order 3 with the states of two members."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        T: object = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.T = T

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the contraction of the tensor with the states."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x.diff(context.get_value('time')), rate=contraction(context.get_value('T'), x, x)),
        ]


def _cubic(tensor, x, target='species', backend='auto'):
    """Return a group whose rates contract a tensor with its states."""
    return System(
        'community',
        components=[
            Element('species', states={'x': x}, constants={'n_members': len(x)}),
            Element('single', constants={'x': 0.0}),
            CubicInteraction('cubic', target=target, T=tensor),
        ],
        backend=backend,
    )


def test_contraction_keeps_its_tensor_and_expressions():
    """Test that a contraction keeps the tensor and the expressions as operands."""
    T, x = var('T x')
    assert [str(item) for item in contractions_in(x * contraction(T, x, 2 * x))[0].operands()] == ['T', 'x', '2*x']


def test_contraction_rejects_a_tensor_that_is_not_a_symbol():
    """Test that a tensor that is not a symbol raises an error."""
    with pytest.raises(ValidationError, match='symbol of an array constant'):
        contraction(2.0, var('x'))


def test_contraction_rejects_no_expressions():
    """Test that a contraction without expressions raises an error."""
    with pytest.raises(ValidationError, match='one expression per index'):
        contraction(var('T'))


@SLOW_NUMBA_BACKENDS
def test_contraction_equals_einsum(backend):
    """Test that a contraction of a random tensor of order 3 over 20 members equals `einsum('ijk,j,k->i', T, x, x)`."""
    rng = np.random.default_rng(0)
    tensor, x = rng.normal(size=(20, 20, 20)), rng.uniform(size=20)
    problem = _cubic(tensor, x, backend=backend()).prepare()._problem
    rate = problem.states.read(problem.drift(0.0, problem.initial_state, problem.initial_constants), 'species.x')
    np.testing.assert_allclose(rate, np.einsum('ijk,j,k->i', tensor, x, x), atol=1e-12)


@BACKENDS
def test_contraction_of_a_tensor_on_an_element(backend):
    """Test that a tensor whose role binds a single element reports the issue `constant-shape`."""
    with pytest.raises(ParamError, match='constant-shape'):
        _cubic(np.zeros((1, 1, 1)), np.zeros(3), target='single', backend=backend()).prepare()
