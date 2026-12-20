"""Share the quantum components of the tests of the engine: qubits and spins in Hilbert spaces of their own.

They are small versions of the quantum elements of the gallery, written on the public classes of the library, so the
tests of the operator compiler and of the operator solvers need nothing from the gallery.
"""

from collections.abc import Mapping
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.engine.compile._operator_compiler import OperatorCompiler

SPACE_KEYWORDS = ('dimension', 'operators', 'basis', 'display')
QUBIT: dict[str, Any] = {
    'dimension': 2,
    'operators': {
        'x': (np.array([[0, 1], [1, 0]], dtype=complex), True),
        'y': (np.array([[0, -1j], [1j, 0]], dtype=complex), True),
        'z': (np.array([[1, 0], [0, -1]], dtype=complex), True),
        'plus': (np.array([[0, 1], [0, 0]], dtype=complex), False),
        'minus': (np.array([[0, 0], [1, 0]], dtype=complex), False),
    },
    'basis': {'up': 0, 'excited': 0, 'down': 1, 'ground': 1},
    'display': 'z',
}
SPIN_HALF: dict[str, Any] = {
    'dimension': 2,
    'operators': {
        'x': (np.array([[0, 0.5], [0.5, 0]], dtype=complex), True),
        'y': (np.array([[0, -0.5j], [0.5j, 0]], dtype=complex), True),
        'z': (np.array([[0.5, 0], [0, -0.5]], dtype=complex), True),
        'plus': (np.array([[0, 1], [0, 0]], dtype=complex), False),
        'minus': (np.array([[0, 0], [1, 0]], dtype=complex), False),
    },
    'basis': {'up': 0, 'down': 1},
    'display': 'z',
}


class SubsystemElement(Element):
    """Element whose state lies in a Hilbert space of its own, a qubit by default."""

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = QUBIT['dimension'],
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = QUBIT['operators'],
        basis: Mapping[str, int] | None = QUBIT['basis'],
        display: str | None = QUBIT['display'],
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display

    def _get_compiler(self) -> OperatorCompiler:
        """Return the compiler of quantum systems."""
        return OperatorCompiler()

    def _get_hints(self) -> dict[str, object]:
        """Return the type hint of every value argument, leaving out the keywords of the space."""
        return {name: hint for name, hint in super()._get_hints().items() if name not in SPACE_KEYWORDS}


class QubitElement(SubsystemElement):
    """Two-level system with the Pauli and ladder operators."""
