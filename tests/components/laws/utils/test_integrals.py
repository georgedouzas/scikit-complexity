"""Test the integrals of fields against two-point kernels and along one axis."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import Expression, exp, oo, tanh, var
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    coordinate,
    cumulative_integral,
    integral_transform,
    integration_variable,
)
from skcomplex.components.spaces import BaseSpace, LatticeSpace, PhaseSpace
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import System
from skcomplex.types import Observable

from ....conftest import _horizon


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount, or one per site of a space."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[npt.ArrayLike, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


def product_integral(s: SimpleNamespace) -> object:
    """Return the integral of the density against the kernel `z u`."""
    return integral_transform(s.x, coordinate('z') * integration_variable('z'), ('z',))


def tail_integral(s: SimpleNamespace) -> object:
    """Return the integral of the density from every cell to the end of its class axis."""
    return cumulative_integral(s.x, 1, reverse=True)


def head_integral(s: SimpleNamespace) -> object:
    """Return the integral of the density from the start of its class axis to every cell."""
    return cumulative_integral(s.x, 1)


def light(s: SimpleNamespace) -> object:
    """Return the Beer-Lambert light under the canopy of the density weighted by the squared height."""
    return exp(-cumulative_integral(s.x * coordinate('h') ** 2, 1, reverse=True))


def _observed(values: np.ndarray, axis: tuple, function: Callable[[SimpleNamespace], object]) -> np.ndarray:
    """Return an observable of a constant density on one class axis at every cell."""
    space = PhaseSpace(LatticeSpace((1,)), [axis]).prepare()
    observables = [Observable('value', function, group='g', kind=np.asarray)]
    system = System(elements=[AmountElement('g', x=values, space=space)], observables=observables).prepare()
    trajectory = system.set_params(observables=observables).prepare().simulate(horizon=_horizon(0.1, 0.1))
    return np.asarray(trajectory.get_values('value'), dtype=float)[-1].ravel()


def test_integration_variable_rejects_a_name_that_is_no_identifier() -> None:
    """Raise a named error for an axis name that is no identifier."""
    with pytest.raises(ValidationError, match='valid Python name'):
        integration_variable('not a name')


def test_cumulative_integral_rejects_an_axis_that_is_no_integer() -> None:
    """Raise a named error for an axis that is not a nonnegative integer."""
    for axis in (-1, 1.5, True):
        with pytest.raises(ValidationError, match='whole number of 0 or more'):
            cumulative_integral(var('x'), axis)


def test_integral_transform_samples_a_kernel_of_both_coordinates() -> None:
    """Integrate a density of one against the kernel `z u` into `z / 2` at every cell centre."""
    axis = ('z', 20, 0.0, 1.0, False)
    rate = _observed(np.ones((1, 20)), axis, product_integral)
    centres = (np.arange(20) + 0.5) / 20
    np.testing.assert_allclose(rate, centres / 2, rtol=1e-12)


def test_integral_transform_with_an_antisymmetric_kernel_conserves_the_total() -> None:
    """Keep the total of a density whose rate integrates it against `rho(z, u) - rho(u, z)` within 1e-10."""
    z, u = coordinate('z'), integration_variable('z')

    def victory(first: Expression, second: Expression) -> Expression:
        return (1 + tanh(2 * ((first - second) + (first**2 - second**2)))) / 2

    def rate(s: SimpleNamespace) -> object:
        return s.target.x * integral_transform(s.target.x, victory(z, u) - victory(u, z), ('z',))

    space = PhaseSpace(LatticeSpace((1,)), [('z', 50, 0.0, 1.0, False)]).prepare()
    start = 1.0 + np.sin(3 * space.coordinates_['z'])[None, :]
    transform = Interaction(
        'r',
        roles={'target': 'g'},
        laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=rate(s))],
    )
    system = System(
        elements=[AmountElement('g', x=start, space=space)],
        interactions=[transform],
        solver=RungeKuttaSolver(dt=0.05),
    )
    final = system.prepare().simulate(horizon=np.arange(6.0))
    values = final.get_values('g.x')
    assert abs(values[-1].sum() / values[0].sum() - 1.0) < 1e-10
    assert not np.allclose(values[-1], values[0])


def test_cumulative_integral_from_every_site_to_the_end() -> None:
    """Integrate a field of one along a class axis of 10 cells into `1 - h` at the cell of centre `h`."""
    axis = ('h', 10, 0.0, 1.0, False)
    rate = _observed(np.ones((1, 10)), axis, tail_integral)
    centres = (np.arange(10) + 0.5) / 10
    np.testing.assert_allclose(rate, 1 - centres, rtol=1e-12)


def test_cumulative_integral_from_the_start_to_every_site() -> None:
    """Integrate a field of one along a class axis from its low end into the distance from it."""
    axis = ('h', 10, 2.0, 3.0, False)
    rate = _observed(np.ones((1, 10)), axis, head_integral)
    np.testing.assert_allclose(rate, (np.arange(10) + 0.5) / 10, rtol=1e-12)


def test_cumulative_integral_shades_by_beer_lambert() -> None:
    """Give a light of one above the canopy that decreases downward through it."""
    axis = ('h', 40, 0.0, 4.0, False)
    centres = 0.05 + 0.1 * np.arange(40)
    canopy = np.where(centres < 3.0, 1.0, 0.0)[None, :]
    rate = _observed(canopy, axis, light)
    assert np.all(rate[centres > 3.0] == 1.0)
    assert np.all(np.diff(rate) >= 0)
    assert rate[0] < 1e-3
