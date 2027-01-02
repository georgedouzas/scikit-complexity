"""Define interactions, the components that change the values of elements.

An interaction reads the values its laws name by path and returns laws that change them, such as a rate, a map, a
random event, or a transfer between members. `BaseInteraction` is the base of every interaction, and `Interaction` of
`skcomplex.systems` is the interaction a user builds.
"""

from ._base import BaseInteraction

__all__: list[str] = [
    'BaseInteraction',
]
