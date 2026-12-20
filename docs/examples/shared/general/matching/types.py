"""Define the type of one match of a requester with a provider."""

__all__: list[str] = [
    'Match',
]

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

type Match = tuple[object, object, float, float]
"""A match of the agent views of a requester and a provider, the matched quantity, and the value per unit."""
