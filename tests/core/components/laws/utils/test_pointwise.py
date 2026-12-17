"""Test the `_pointwise` module of `skcomplex.core.components.laws.utils`."""

import importlib

import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, cosh, log, pi, sin, var

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import clip, hill, logistic, sign, stop_gradient
from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.core.engine.problems._expression_printer import ExpressionPrinter
from skcomplex.core.systems import System

BACKENDS = (NumpyBackend(), NumbaBackend())
VALUES = np.array([-3.0, -1.0, 0.0, 0.25, 1.0, 2.0, 5.0])
FUNCTIONS = {
    'hill': (lambda x: hill(x**2, 2, 3), lambda x: x**6 / (8 + x**6)),
    'logistic': (lambda x: logistic(x, 1, 0.5), lambda x: 1 / (1 + np.exp(-(x - 1) / 0.5))),
    'clip': (lambda x: clip(x, -1, 2), lambda x: np.clip(x, -1, 2)),
    'clip-low': (lambda x: clip(x, low=0), lambda x: np.clip(x, 0, None)),
    'clip-high': (lambda x: clip(x, high=0.5), lambda x: np.clip(x, None, 0.5)),
    'sign': (sign, np.sign),
    'stop_gradient': (lambda x: stop_gradient(x**2), lambda x: x**2),
}


def _rate_system(label, state, rate, backend='auto', size=None, **values):
    """Return one element, or a group of a size, whose state changes at a rate, a function of the namespace."""
    laws = Interaction(
        'rate',
        roles={'target': label},
        laws=lambda s: [RateLaw(getattr(s.target, state).diff(s.t), rate(s))],
    )
    return System(elements=[Element(label, values=values, n_members=size)], interactions=[laws], backend=backend)


def _rates(function, backend):
    """Return the rate of every member of a group whose rate is a function of its state."""
    system = _rate_system('g', 'x', lambda s: function(s.target.x), backend, VALUES.size, x=VALUES)
    problem = system.prepare()._problem
    return problem.states.read(problem.drift(0.0, problem.initial_state, problem.initial_parameters), 'g.x')


@pytest.mark.parametrize('backend', BACKENDS, ids=['numpy', 'numba'])
@pytest.mark.parametrize('name', list(FUNCTIONS))
def test_pointwise_functions_match_numpy(name, backend):
    """Test that every pointwise function compiles to the values of its NumPy definition."""
    function, expected = FUNCTIONS[name]
    np.testing.assert_allclose(_rates(function, backend), expected(VALUES), rtol=0, atol=1e-12)


def test_hill_is_one_half_at_its_half_value():
    """Test that the Hill function is one half where its argument equals the half value."""
    x, half, n = var('x half n')
    assert float(hill(x, half, n).subs(x=1.7, half=1.7, n=4)) == 0.5


def test_logistic_is_one_half_at_its_center():
    """Test that the logistic function is one half at its center."""
    x = var('x')
    assert float(logistic(x, 3, 2).subs(x=3)) == 0.5


def test_logistic_of_the_logarithm_of_a_constant_does_not_cancel():
    """Test that the tail of the logistic function of a multiple of the logarithm of a constant has no rounding noise.

    Sage writes the exponential of such an argument as `cosh(u) - sinh(u)`, two terms that cancel for a large `u`.
    """
    x = var('x')
    value = logistic(-(5.0 * log(x) - 5.0 * log(0.6 / sin(0.2 * pi))))
    assert not value.has(cosh(SR.wild(0)))
    for point in (1e3, 1e4, 1e6):
        expected = 1 / (1 + np.exp(5.0 * np.log(point) - 5.0 * np.log(0.6 / np.sin(0.2 * np.pi))))
        assert float(value.subs(x=point)) == pytest.approx(expected, rel=1e-6, abs=1e-15)


def test_clip_without_bounds_keeps_the_expression():
    """Test that a clip without bounds returns the expression unchanged."""
    x = var('x')
    assert bool(clip(x) == x)


def test_sign_has_a_zero_derivative():
    """Test that the sign differentiates to zero away from 0, so Jacobians stay finite."""
    x = var('x')
    assert sign(x).diff(x).subs(x=2) == 0


@pytest.mark.extra('learning')
def test_stop_gradient_stops_gradients_on_jax():
    """Test that the JAX printer lowers `stop_gradient` so the value is kept and its gradient is zero."""
    jax = importlib.import_module('jax')
    t, x = var('t'), var('x')
    printer = ExpressionPrinter('jax', time=t, compiled=True).prepare([x])
    function = ExpressionPrinter._get_function_of(printer.apply([x * stop_gradient(x**2)]).code_)
    value, gradient = jax.value_and_grad(lambda y: function(0.0, y)[0])(3.0)
    assert (float(value), float(gradient)) == (27.0, 9.0)


def test_stop_gradient_differentiates_to_zero_symbolically():
    """Test that Sage differentiates through `stop_gradient` as through a constant."""
    x = var('x')
    assert str(stop_gradient(x**2)) == 'stop_gradient(x^2)'
    assert str((x * stop_gradient(x)).diff(x)) == 'stop_gradient(x)'
