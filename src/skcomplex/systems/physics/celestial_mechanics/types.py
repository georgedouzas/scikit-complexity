"""Define the types of celestial mechanics.

The types are the presets of orbits.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

__all__: list[str] = []

type Preset = tuple[float, list[float], list[list[float]], list[list[float]]]
