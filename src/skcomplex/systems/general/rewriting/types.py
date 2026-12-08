"""Define the types of the words and the patches that rewriting systems grow."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Any

from sage.all__sagemath_symbolics import Expression

__all__: list[str] = [
    'Letters',
    'Placement',
    'Vertices',
]

type Module = tuple[str, tuple[float | Expression, ...]]
"""A symbol of a word with its parameters, such as `('F', (0.5,))`, numbers in a word and symbols in a production."""

type Letters = str | Module | Sequence[str | Module]
"""A word: a string of one-character symbols, a module, or a list of both."""

type Placement = Mapping[str, Any]
"""The keywords of an affine map: `scale`, `rotation`, `translation`, `reflect`, and `matrix`."""

type Vertices = Sequence[Sequence[float]]
"""The vertices of a prototile in the plane, two for a segment and at least three for a polygon."""
