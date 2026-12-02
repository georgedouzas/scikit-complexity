"""Excitable kinetics shared by the biology packages.

They are theta neurons and spike resets.
"""

from ._spike_reset import SpikeResetInteraction
from ._theta_neuron import (
    ThetaNeuronElement,
    ThetaNeuronInteraction,
)

__all__: list[str] = [
    'SpikeResetInteraction',
    'ThetaNeuronElement',
    'ThetaNeuronInteraction',
]
