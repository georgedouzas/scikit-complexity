"""Test the `_activity_density` module of `skcomplex.systems.social.common.kinetics`."""

import numpy as np
import pytest

from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.general.elements import NonnegativeElement
from skcomplex.systems.general.reactions import ReactionInteraction
from skcomplex.systems.social.common.kinetics import ActivityDensityElement


def test_activity_density_is_a_nonnegative_element_with_the_value_x():
    """Test that the realization subclasses the general element and takes its value, number of members, and space."""
    element = ActivityDensityElement('a', x=0.5)
    assert isinstance(element, NonnegativeElement)
    assert element.get_params() == {'label': 'a', 'x': 0.5, 'n_members': None, 'space': None}


def test_activity_density_on_a_lattice_has_one_value_per_class():
    """Test that the realization on a lattice of classes holds one value per class."""
    density = ActivityDensityElement('density', x=np.full(4, 0.25), space=LatticeSpace(4, boundary='fixed'))
    decay = ReactionInteraction('decay', target='density', reactants={'x': 1}, k=1.0)
    trajectory = System(elements=[density], interactions=[decay]).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_lattice('density.x')[-1], np.full(4, 0.25 * np.exp(-1.0)), rtol=1e-4)


def test_activity_density_rejects_a_negative_value():
    """Test that preparing rejects a negative value."""
    with pytest.raises(ValidationError):
        System(elements=[ActivityDensityElement('a', x=-1.0)]).prepare()
