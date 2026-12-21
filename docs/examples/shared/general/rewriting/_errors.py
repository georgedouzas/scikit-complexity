"""Define the error of a malformed rewriting system or a word that grows too long."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from skcomplex.core.errors import ValidationError


class RewritingError(ValidationError):
    """An error for a malformed rewriting system or a word that grows too long.

    A generation that rewrites a word or a tiling raises it when the result would pass its largest size, such as a word
    of algae that doubles beyond `max_size=4`. Raise the limit or run fewer generations.
    """
