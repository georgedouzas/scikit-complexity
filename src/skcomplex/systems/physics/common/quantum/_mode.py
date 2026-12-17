"""Bosonic mode.

The module holds its Hilbert space truncated at a number of quanta, and the element of a mode that takes it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC

from .....core.errors import ValidationError
from .....core.extras import load_extra
from ._subsystem import SubsystemElement

_extras = ('physics-quantum',)


def mode_space(quanta: int = 4) -> dict[str, Any]:
    """Return the Hilbert space of a bosonic mode truncated at a number of quanta.

    Its operators are `annihilate`, `create`, and `number`, built with QuTiP of the extra `physics-quantum`, and its
    basis state
    `n` holds `n` quanta. The space is the dict of the keywords `dimension`, `operators`, `basis`, and `display` of a
    mode, to unpack into it, as in `ModeElement('cavity', **mode_space(4))`.

    Args:
        quanta:
            The largest number of quanta, so the dimension is `quanta + 1`.

    Returns:
        space:
            The keywords of the Hilbert space by name.

    Raises:
        MissingExtraError:
            The extra `physics-quantum` is not installed.

        ValidationError:
            The number of quanta is not a positive integer.

    Examples:
        >>> from skcomplex.systems.physics.common.quantum import mode_space
        >>> mode_space(4)['dimension']
        5
    """
    if isinstance(quanta, bool) or not isinstance(quanta, int | np.integer) or quanta < 1:
        error_msg = f'A mode has quanta = {quanta!r}, which is not a positive integer.'
        raise ValidationError(error_msg)
    size = int(quanta) + 1
    qutip = load_extra('qutip', 'physics-quantum', 'mode_space')
    operators = {
        'annihilate': (qutip.destroy(size).full(), False),
        'create': (qutip.create(size).full(), False),
        'number': (qutip.num(size).full(), True),
    }
    return {'dimension': size, 'operators': operators, 'basis': {}, 'display': 'number'}


class ModeElement(SubsystemElement):
    """Bosonic mode of the Hilbert space it takes.

    The mode has `annihilate`, `create`, and `number`. The keywords of a mode truncated at a number of quanta are those
    of `mode_space(quanta)`, unpacked into it.

    Args:
        label:
            The label of the mode.

        psi:
            The state in the Hilbert space: the number of quanta, or a vector.

        dimension:
            The dimension of the Hilbert space, or `None` for no space.

        operators:
            The matrix of every local operator by name and whether it is Hermitian, such as `{'z': (matrix, True)}`.

        basis:
            The index of every basis state by label, such as `{'up': 0, 'down': 1}`.

        display:
            The operator whose expectation visuals show for a group, or `None` for the probabilities of the basis
            states, `'number'` by default.

    Examples:
        >>> from skcomplex.systems.physics.common.quantum import ModeElement, mode_space
        >>> ModeElement('cavity', **mode_space(4)).dimension
        5
    """

    _visual = ('expectations', {})

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 0,
        *,
        dimension: int | None = None,
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = None,
        basis: Mapping[str, int] | None = None,
        display: str | None = 'number',
    ) -> None:
        super().__init__(label)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display
