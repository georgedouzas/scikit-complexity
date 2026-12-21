"""Test the visual of operator elements and groups."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import CC

from skcomplex.core.components.elements import Element
from skcomplex.core.engine.compile._operator_compiler import OperatorCompiler
from skcomplex.core.engine.viz._expectation import ExpectationVisual
from skcomplex.core.systems import System

PAULI = {
    'x': (np.array([[0, 1], [1, 0]], dtype=complex), True),
    'y': (np.array([[0, -1j], [1j, 0]], dtype=complex), True),
    'z': (np.array([[1, 0], [0, -1]], dtype=complex), True),
}
QUBIT_BASIS = {'up': 0, 'down': 1}

pytestmark = pytest.mark.extra('physics-quantum')


class QubitElement(Element):
    """Two-level system with the Pauli operators, drawn as the expectations of its operators."""

    _visual = ('expectations', {})

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = 2,
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] = PAULI,
        basis: Mapping[str, int] = QUBIT_BASIS,
        display: str | None = 'z',
    ) -> None:
        super().__init__(label)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


def test_local_values_give_probabilities_and_expectations() -> None:
    """Test the local values that visuals draw for single elements."""
    system = System(elements=[QubitElement('q', psi='down')])
    problem = OperatorCompiler().prepare(system._get_composite()).apply().problem_
    values = ExpectationVisual._get_local_values(problem, 'q', problem.initial_state)
    assert values['z'] == -1.0
    assert values['x'] == 0.0
