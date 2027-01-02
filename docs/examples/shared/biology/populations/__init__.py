"""Population realizations shared by the biology packages.

They cover populations, structured population densities, growth, mortality, predation, and replicators.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.biology.populations._exponential_growth import ExponentialGrowthInteraction
from shared.biology.populations._growth import GrowthInteraction
from shared.biology.populations._logistic_growth import LogisticGrowthInteraction
from shared.biology.populations._mortality import MortalityInteraction
from shared.biology.populations._neutral import NeutralBirthInteraction, NeutralDeathInteraction
from shared.biology.populations._population import PopulationElement
from shared.biology.populations._population_density import PopulationDensityElement
from shared.biology.populations._predation import PredationInteraction
from shared.biology.populations._replicator import ReplicatorInteraction

__all__: list[str] = [
    'ExponentialGrowthInteraction',
    'GrowthInteraction',
    'LogisticGrowthInteraction',
    'MortalityInteraction',
    'NeutralBirthInteraction',
    'NeutralDeathInteraction',
    'PopulationDensityElement',
    'PopulationElement',
    'PredationInteraction',
    'ReplicatorInteraction',
]
