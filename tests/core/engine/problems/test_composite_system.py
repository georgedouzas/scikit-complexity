"""Test the `_composite_system` module of `skcomplex.core.engine.problems`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import CellComplexSpace, LatticeSpace
from skcomplex.core.engine.problems import CompositeSystem
from skcomplex.core.errors import ValidationError

TRIANGLE_POINTS = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TRIANGLE_CELLS = np.array([[0], [1], [2]])


def test_composite_system_takes_its_time_as_a_string():
    """Test that the time of a composite is a string option that gives its time tag."""
    assert CompositeSystem(time='discrete').get_tags().system_tags.time == {'discrete'}
    assert CompositeSystem(time='static').prepare().time == 'static'


def test_composite_system_rejects_an_unknown_time():
    """Test that a composite with an unknown time names it and the known times."""
    with pytest.raises(ValidationError, match="time of CompositeSystem 'system' is 'weekly'"):
        CompositeSystem(time='weekly').prepare()


def test_composite_system_names_the_extras_of_its_components():
    """Test that a composite names the extra of an element on a mesh, also in a nested system, and none without it."""
    mesh = CellComplexSpace(points=TRIANGLE_POINTS, cells=TRIANGLE_CELLS)
    nested = CompositeSystem('inner', elements=[Element('plate', space=mesh)])
    assert CompositeSystem(systems=[nested]).get_tags().extras == {'finite-elements'}
    lattice = CellComplexSpace(LatticeSpace((3, 3)))
    assert CompositeSystem(elements=[Element('plate', space=lattice)]).get_tags().extras == frozenset()
