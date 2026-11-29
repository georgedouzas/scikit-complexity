"""Define the matching of requesters with providers that several fields share.

A matching pairs requesters with providers by a rule chosen by name, through the pairs of the core.
"""

from ._matching import MatchingInteraction

__all__: list[str] = [
    'MatchingInteraction',
]
