"""Test the `_support` module of `skcomplex.core.engine.backends`."""

from skcomplex.core.components.spaces import LatticeSpace, NetworkSpace, PhaseSpace
from skcomplex.core.engine.backends import Support


def test_empty_support_accepts_any_class():
    """Test that an empty field supports any class, and `None` in the space field supports no space."""
    assert Support().get_missing('space', [LatticeSpace]) == []
    assert Support(space={None}).get_missing('space', [None, LatticeSpace]) == ['LatticeSpace']


def test_support_accepts_subclasses():
    """Test that a class is supported when it is a subclass of a supported class."""
    assert Support(space={LatticeSpace}).get_missing('space', [LatticeSpace, NetworkSpace]) == ['NetworkSpace']
    assert Support(space={object}).get_missing('space', [PhaseSpace]) == []
