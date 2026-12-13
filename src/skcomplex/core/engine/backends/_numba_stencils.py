"""Read fields at neighbouring lattice sites inside compiled kernels."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np
import numpy.typing as npt
from numba import njit

PERIODIC, ZERO_FLUX = 0, 1


@njit(cache=True)
def _neighbor_value(
    values: npt.NDArray[np.float64],
    member: int,
    read: tuple[int, int, int],
    offset: tuple[tuple[int, ...], tuple[int, ...]],
    edges: tuple[int, float],
) -> float:
    """Return a field component at the site at an offset from a member's site."""
    start, columns, column = read
    sizes, steps = offset
    mode, ghost = edges
    remainder = np.int64(member)
    index = np.int64(0)
    stride = 1
    for axis in range(len(sizes) - 1, -1, -1):
        size = sizes[axis]
        position = remainder % size
        remainder //= size
        shifted = position + steps[axis]
        if mode == PERIODIC:
            shifted %= size
        elif mode == ZERO_FLUX:
            shifted %= 2 * size
            if shifted >= size:
                shifted = 2 * size - 1 - shifted
        elif shifted < 0 or shifted >= size:
            return ghost
        index += shifted * stride
        stride *= size
    return values[start + index * columns + column]
