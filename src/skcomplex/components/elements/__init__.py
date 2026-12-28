"""Define elements, the components of a system that hold its values.

An element holds the states and constants of one thing or of a group of members, such as the height of a ball in
`Element('ball', states={'x': 10.0})`, and says how a visualisation observer draws it. `BaseElement` is the base of
every element, and `Element` of `skcomplex.systems` is the element a user builds. Declarations written in `Annotated`
mark a value as an angle, a conserved quantity, a matrix, or a link to a member of another group.
"""

from ._base import BaseElement

__all__: list[str] = [
    'BaseElement',
]
