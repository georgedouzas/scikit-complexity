"""Define the element of a subsystem, whose state lies in a Hilbert space of its own."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from .....core.components.elements import Element
from ._compiler import QuantumCompiler

SPACE_KEYWORDS = ('dimension', 'operators', 'basis', 'display')


class SubsystemElement(Element):
    """Element whose state lies in a Hilbert space of its own, such as a qubit, a spin, or a mode.

    A subclass takes the space as the plain keywords `dimension`, the dimension of the space, `operators`, a mapping
    from operator name to its matrix and whether it is Hermitian, such as `{'z': (matrix, True)}`, `basis`, a mapping
    from the label of a basis state to its index, such as `{'up': 0, 'down': 1}`, and `display`, the operator whose
    expectation visuals show for a group, or `None` for the probabilities of the basis states. It declares one complex
    state, annotated with `CC` or `CC^dimension`. Its laws read every local operator by name, a group of such elements
    is the tensor product of their spaces in member order, and the element names `QuantumCompiler`, so a system of
    them compiles to a quantum problem by itself. A dimension of `None` takes no space.

    Examples:
        >>> from skcomplex.systems.physics.common.quantum import QubitElement, SubsystemElement
        >>> isinstance(QubitElement('q'), SubsystemElement)
        True
    """

    def _get_compiler(self) -> QuantumCompiler:
        """Return the compiler of the systems of subsystems."""
        return QuantumCompiler()

    def _get_hints(self) -> dict[str, object]:
        """Return the type hint of every value argument by name, leaving out the keywords of the space."""
        return {name: hint for name, hint in super()._get_hints().items() if name not in SPACE_KEYWORDS}
