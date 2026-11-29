"""Define the type of one reaction of a metabolic network."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping

type Reaction = tuple[Mapping[str, float], float, float, str]
"""A reaction as its stoichiometric coefficients by metabolite, its lower and upper bounds, and its gene rule."""
