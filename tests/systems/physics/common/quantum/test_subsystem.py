"""Test the `_subsystem` module of `skcomplex.systems.physics.common.quantum`."""

import pytest

from skcomplex.core.engine.types import HilbertSpaceProtocol
from skcomplex.core.systems import System
from skcomplex.systems.physics.common.quantum import (
    QUBIT,
    ModeElement,
    QuantumCompiler,
    QubitElement,
    SubsystemElement,
    mode_space,
)


def test_subsystem_names_the_quantum_compiler():
    """Test that a subsystem names the compiler of quantum systems and holds its space as a Hilbert space."""
    qubit = QubitElement('q')
    assert isinstance(qubit, SubsystemElement)
    assert isinstance(qubit._get_compiler(), QuantumCompiler)
    assert isinstance(qubit, HilbertSpaceProtocol)


def test_subsystem_keeps_the_keywords_of_its_space_out_of_its_values():
    """Test that the keywords of the space are parameters of the element but no values of its state."""
    qubit = QubitElement('q', **QUBIT)
    assert qubit.get_params()['dimension'] == 2
    assert list(qubit._get_hints()) == ['psi']


@pytest.mark.extra('physics-quantum')
def test_subsystem_runs_from_the_keywords_mode_space_returns():
    """Test that a mode built from the dict of `mode_space` compiles to its truncated dimension."""
    system = System(elements=[ModeElement('cavity', psi=1, **mode_space(3))])
    assert QuantumCompiler().prepare(system).apply().problem_.dimensions == (4,)
