"""Test the `_markers` module of `skcomplex.core.components.elements`."""

import math
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import pi, var

from skcomplex.core.components.elements import Element, Member, Period, Quantity, Tensor
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import laplacian
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Role


def test_member_holds_its_group():
    """Test that a member holds the label of the group it names."""
    assert Member('firms').group == 'firms'


@pytest.mark.parametrize('group', ['', 3])
def test_member_rejects_a_group_that_is_not_a_nonempty_string(group):
    """Test that the check names the expected form of a member."""
    with pytest.raises(ValidationError, match=r"Member\('firms'\)"):
        Member(group)._check()


@pytest.mark.parametrize('length', [2 * math.pi, 2 * pi, np.float64(1.5), 3])
def test_period_accepts_a_positive_number_of_python_numpy_or_sage(length):
    """Test that a positive length of Python, NumPy, or Sage, such as `2 * pi` with the `pi` of Sage, is accepted."""
    Period(length)._check()


@pytest.mark.parametrize('length', [0, -1.0, math.inf, True, '2', var('L'), 1j])
def test_period_rejects_a_length_that_is_no_positive_finite_number(length):
    """Test that a length that is not a positive finite number is rejected with the form it suggests."""
    with pytest.raises(ValidationError, match=r'such as Period\(2 \* pi\)'):
        Period(length)._check()


def test_quantity_holds_its_name():
    """Test that a quantity holds the name it is given."""
    assert Quantity('energy').name == 'energy'


@pytest.mark.parametrize('name', ['', 3])
def test_quantity_rejects_a_name_that_is_not_a_nonempty_string(name):
    """Test that the check names the expected form of a quantity."""
    with pytest.raises(ValidationError, match=r"Quantity\('energy'\)"):
        Quantity(name)._check()


class OrderElement(Element):
    """Sites with a symmetric traceless order tensor."""

    def __init__(
        self,
        label: str,
        *,
        Q: Annotated[object, Tensor('traceless')] = 0.0,
        space: LatticeSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.Q = Q


class RelaxationInteraction(Interaction):
    """Relaxation `Q' = -Q (tr(Q^2) - S^2)` of an order tensor towards the order `S`."""

    def __init__(self, label: str, *, target: Role, S: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.S = S

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the tensor, which reads it as a matrix."""
        super()._prepare(context)
        Q = context.target.Q
        square = (Q * Q).trace()
        self.laws_ = [RateLaw(Q, -(square - context.S**2 / 2) * Q)]


def test_tensor_holds_its_symmetry():
    """Test that a tensor holds the symmetry of its matrix."""
    assert Tensor('traceless').symmetry == 'traceless'


def test_tensor_rejects_an_unknown_symmetry():
    """Test that the check names the expected form of a tensor."""
    with pytest.raises(ValidationError, match=r"Tensor\('traceless'\)"):
        Tensor('diagonal')._check()


def test_tensor_state_holds_the_independent_components_and_stays_traceless():
    """Test that a traceless tensor of a field is read as a matrix and relaxes to its order with two components."""
    start = np.tile([0.2, 0.1], (4, 1))
    sites = OrderElement('sites', Q=start, space=LatticeSpace((2, 2)))
    system = System(elements=[sites], interactions=[RelaxationInteraction('relax', target='sites')]).prepare()
    frames = np.asarray(system.simulate(until=20.0, dt=10.0).get_values('sites.Q'))
    assert frames.shape == (3, 4, 2)
    order = 2 * (frames[-1] ** 2).sum(axis=1)
    assert np.allclose(order, 0.5, atol=1e-4)
    assert np.allclose(frames[-1, :, 1] / frames[-1, :, 0], 0.5)


def _decay(s):
    """Return the decay of the tensor `Q` at unit rate."""
    Q = s.target.Q
    return [RateLaw(Q, -Q)]


def _smooth(s):
    """Return the relaxation of the tensor `Q` by the Laplacian of every entry of its matrix."""
    Q = s.target.Q
    return [RateLaw(Q, Q.apply_map(laplacian))]


def _film(space, laws, **settings):
    """Return a system of an order tensor on a lattice under the laws of one interaction."""
    rate = Interaction('rate', roles={'target': 'film'}, laws=laws)
    film = OrderElement('film', Q=settings.pop('Q', 0.0), space=space)
    return System(elements=[film], interactions=[rate], **settings)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_rate_law_relaxes_a_tensor_state(backend):
    """Test that a decay of the matrix of a tensor gives every independent component its rate."""
    start = np.tile([1.0, 0.5], (9, 1))
    system = _film(LatticeSpace((3, 3)), _decay, Q=start, backend=backend()).prepare()
    final = system.simulate(until=1.0, dt=0.01).get_values('film.Q')[-1]
    assert np.allclose(final, start * np.exp(-1.0), rtol=1e-4)


def test_tensor_relaxes_to_the_fixed_matrix_of_its_edges():
    """Test that a traceless tensor between edges holding one fixed matrix relaxes to it at every site within 1e-6."""
    anchor = np.array([[0.4, 0.3], [0.3, -0.4]])
    space = LatticeSpace((5, 5), boundary={'Q': ('fixed', anchor)})
    final = _film(space, _smooth).prepare().simulate(until=60.0, dt=0.05).get_values('film.Q')[-1]
    assert np.allclose(final, np.tile([0.4, 0.3], (25, 1)), atol=1e-6)


def test_tensor_rejects_a_fixed_edge_of_another_symmetry():
    """Test that a fixed matrix without the symmetry of its tensor raises an error that names the tensor."""
    space = LatticeSpace((4, 4), boundary={'Q': ('fixed', [[0.0, 1.0], [2.0, 0.0]])})
    with pytest.raises(ValidationError, match=r'film\.Q'):
        _film(space, _smooth).prepare()


def test_traceless_tensor_holds_five_components_in_three_dimensions():
    """Test that a symmetric traceless tensor on a lattice of three dimensions holds five components per site."""
    system = _film(LatticeSpace((4, 4, 4)), _decay, Q=np.tile([1.0, 0.0, 0.0, 0.5, 0.0], (64, 1))).prepare()
    assert np.shape(system.simulate(until=1.0, dt=1.0).get_values('film.Q')) == (2, 64, 5)
