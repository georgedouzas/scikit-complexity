"""Spin realizations shared by the physics packages.

The package holds the Monte Carlo sampling of spins at a temperature.
"""

from ._thermal_sampling import ThermalSamplingInteraction

__all__: list[str] = [
    'ThermalSamplingInteraction',
]
