"""Kinetics shared by the chemistry packages.

They are reactions that a reactor and the sites of a field run.
"""

from ._cubic_autocatalysis import CubicAutocatalysisInteraction

__all__: list[str] = [
    'CubicAutocatalysisInteraction',
]
