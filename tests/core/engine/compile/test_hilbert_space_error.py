"""Test the `HilbertSpaceError` class."""

from typing import ClassVar

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.compile._hilbert_space_error import HilbertSpaceError
from skcomplex.core.engine.compile._operator_compiler import OperatorCompiler
from skcomplex.core.systems import System

pytestmark = pytest.mark.extra('physics-quantum')


class SpinSpace:
    """Hilbert space of a spin one half as a plain object of the protocol."""

    dimension = 2
    operators: ClassVar[dict[str, tuple[np.ndarray, bool]]] = {'z': (np.diag([0.5, -0.5]).astype(complex), True)}
    basis: ClassVar[dict[str, int]] = {'up': 0, 'down': 1}
    display = 'z'

    def _get_compiler(self) -> OperatorCompiler:
        """Return the operator compiler."""
        return OperatorCompiler()


def test_compiler_rejects_too_large_spaces():
    """Test that a space above the dimension limit raises an error naming the group, its dimension, and the limit."""
    system = System(elements=[Element('chain', values={'psi': 'up', 'hilbert': SpinSpace()}, space=LatticeSpace(40))])
    with pytest.raises(HilbertSpaceError, match=r'chain of dimension 1099511627776.*max_dimension = 16777216'):
        OperatorCompiler(max_dimension=2**24).prepare(system).apply()
