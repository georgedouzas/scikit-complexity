"""Metabolism shared by the biology packages.

It covers metabolic networks, their standard formats, and their analyses.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.biology.metabolism._analyses import (
    CobraMeasuresResult,
    FluxVariabilityResult,
    ProductionScanResult,
    StrainDesignResult,
    cobra_measures,
    flux_variability,
    production_scan,
    strain_design,
)
from shared.biology.metabolism._cobra_io import from_cobra, load_extra, load_network, save_network, to_cobra
from shared.biology.metabolism._community import CommunityGrowthResult, community_growth
from shared.biology.metabolism._culture import (
    BiomassElement,
    CommunityInteraction,
    ExchangeInteraction,
    GrowthInteraction,
    ObjectiveFloorInteraction,
    SubstrateElement,
    SwitchInteraction,
)
from shared.biology.metabolism._flux_balance import FluxBalanceInteraction, MetabolicCellElement
from shared.biology.metabolism._toy_network import ToyFluxBalanceInteraction

__all__: list[str] = [
    'BiomassElement',
    'CobraMeasuresResult',
    'CommunityGrowthResult',
    'CommunityInteraction',
    'ExchangeInteraction',
    'FluxBalanceInteraction',
    'FluxVariabilityResult',
    'GrowthInteraction',
    'MetabolicCellElement',
    'ObjectiveFloorInteraction',
    'ProductionScanResult',
    'StrainDesignResult',
    'SubstrateElement',
    'SwitchInteraction',
    'ToyFluxBalanceInteraction',
    'cobra_measures',
    'community_growth',
    'flux_variability',
    'from_cobra',
    'load_extra',
    'load_network',
    'production_scan',
    'save_network',
    'strain_design',
    'to_cobra',
]
