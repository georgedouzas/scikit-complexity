"""Two-level system.

The system has the Pauli matrices `x`, `y`, `z` and the ladder operators `plus` and `minus`.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Annotated, Any

import numpy.typing as npt
import qutip
from sage.all__sagemath_symbolics import CC

from .....core.components.elements import VisualSpec
from ._subsystem import SubsystemElement

QUBIT: dict[str, Any] = {
    'dimension': 2,
    'operators': {
        'x': (qutip.sigmax().full(), True),
        'y': (qutip.sigmay().full(), True),
        'z': (qutip.sigmaz().full(), True),
        'plus': (qutip.sigmap().full(), False),
        'minus': (qutip.sigmam().full(), False),
    },
    'basis': {'up': 0, 'excited': 0, 'down': 1, 'ground': 1},
    'display': 'z',
}


class QubitElement(SubsystemElement):
    """Two-level system.

    The system has the Pauli matrices `x`, `y`, `z` and the ladder operators `plus` and `minus`.

    The state `'up'`, also `'excited'`, is index 0 with `z = 1`, and `'down'`, also `'ground'`, is index 1.

    Args:
        label:
            The label of the qubit.

        psi:
            The state in the Hilbert space: `'up'`, `'down'`, `'excited'`, `'ground'`, a basis index, or a vector.

        dimension:
            The dimension of the Hilbert space, 2 by default.

        operators:
            The matrix of every local operator by name and whether it is Hermitian, such as `{'z': (matrix, True)}`,
            the Pauli and ladder operators by default.

        basis:
            The index of every basis state by label, such as `{'up': 0, 'down': 1}`, those of a qubit by default.

        display:
            The operator whose expectation visuals show for a group, or `None` for the probabilities of the basis
            states, `'z'` by default.

    Examples:
        >>> from skcomplex.systems.physics.common.quantum import QubitElement
        >>> sorted(QubitElement('q').operators)
        ['minus', 'plus', 'x', 'y', 'z']
    """

    visual = VisualSpec('expectations')

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = QUBIT['dimension'],
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] = QUBIT['operators'],
        basis: Mapping[str, int] = QUBIT['basis'],
        display: str | None = QUBIT['display'],
    ) -> None:
        super().__init__(label)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display
