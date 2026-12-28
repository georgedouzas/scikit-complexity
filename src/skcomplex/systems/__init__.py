"""Define systems, which are prepared once and simulated many times.

A system holds elements, interactions, nested systems, and a space, such as a ball and the law of its fall. `prepare`
turns its laws into a problem once and takes the history of its data, as `fit` does, and `simulate` runs it through
the frame times of a horizon, as `predict` does. `as_dataset` turns every kind of data into one labelled structure.
"""

from ._base import BaseSystem
from ._data import as_dataset
from ._element import Element
from ._interaction import Interaction
from ._system import System

__all__: list[str] = [
    'BaseSystem',
    'Element',
    'Interaction',
    'System',
    'as_dataset',
]
