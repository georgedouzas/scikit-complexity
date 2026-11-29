"""Define the types that every layer of the library reads, such as roles.

A role is the path of an element that an interaction binds, such as `'ball'` for `target: Role` or `('h2', 'o2')`
for `reactants: tuple[Role, ...]`. A visual is the pair of a kind and its options that draws an element, such as
`('points', {'position': 'x'})`. An axis is the tuple `(name, size, low, high, periodic)` of an extra axis of a
phase space, such as `('v', 128, -6.0, 6.0, False)`. A Wiener process is the tuple `(label, dimension, covariance)`
that a noise role binds, such as `('market', 2, [[1.0, 0.5], [0.5, 1.0]])`, where `covariance` is `None` for
the identity, and interactions that bind the same label share the processes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping

import numpy as np
import numpy.typing as npt

type Array = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]
type Indices = npt.NDArray[np.intp]
type ComplexArray = npt.NDArray[np.complex128]
type AnyArray = npt.NDArray[np.generic]
type IntTuple = tuple[int, ...]
type Pair = tuple[int, int]
type VectorFunction = Callable[[float, Array, Array], Array]
type ProcessKey = tuple[str, str, str | int]
type Preference = Callable[[object, object], float]
type Role = str
type Axis = tuple[str, int, float, float, bool]
type WienerProcess = tuple[str, int, object]
type Visual = tuple[str | type, Mapping[str, object]]
