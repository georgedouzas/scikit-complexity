"""Evolution systems.

They cover evolutionary games, linear replicator flows, quasispecies, hypercycles, finite populations, landscapes,
and coevolution.
"""

from ._assembly import (
    AssemblyDiscoveryInteraction,
    AssemblyGrowthSystem,
    AssemblyLevelElement,
    PolymerAssemblyPoolSystem,
    PolymerElement,
    PolymerJoiningInteraction,
)
from ._coevolution import BakSneppenSystem, ExtinctionInteraction, SpeciesElement
from ._drift import AlleleFrequencyElement, KimuraDiffusionSystem, KimuraDriftInteraction
from ._finite_populations import (
    AdaptiveClimbingInteraction,
    AdaptiveClimbingSystem,
    ClimberElement,
    ClimbingInteraction,
    IndividualElement,
    MoranProcessSystem,
    MoranStepInteraction,
    NKLandscapeSystem,
    TangledNatureLifeCycleInteraction,
    TangledNatureSystem,
)
from ._games import (
    CyclicInvasionInteraction,
    CyclicSpeciesElement,
    ReplicatorDynamicsSystem,
    RockPaperScissorsSystem,
    StrategyElement,
)
from ._linear_replicator import LinearReplicatorSystem
from ._networks import (
    AutocatalyticGrowthInteraction,
    ChemicalElement,
    CompetingSpeciesElement,
    CompetitiveJainKrishnaSystem,
    CompetitiveSelectionInteraction,
    DependencyFieldInteraction,
    JainKrishnaSystem,
    SoleManrubiaSystem,
    TaxonElement,
)
from ._neutral_network_analysis import NeutralNetworkResult, neutral_network
from ._nkcs import CoevolutionaryClimbingInteraction, CoevolvingSpeciesElement, NKCSSystem
from ._prebiotic import (
    CatalysisInteraction,
    EigenQuasispeciesSystem,
    GenotypeClassElement,
    HypercyclesSystem,
    MasterSequenceElement,
    MoleculeElement,
)
from ._rna_walks import (
    NucleotideElement,
    RNANeutralNetworksSystem,
    fold_sequence,
    mutate_point,
    read_base_pair_distance,
    read_plane_layout,
    read_sequence,
)
from ._substitutions import LocusElement, OriginFixationWalkSystem, SubstitutionInteraction

__all__: list[str] = [
    'AdaptiveClimbingInteraction',
    'AdaptiveClimbingSystem',
    'AlleleFrequencyElement',
    'AssemblyDiscoveryInteraction',
    'AssemblyGrowthSystem',
    'AssemblyLevelElement',
    'AutocatalyticGrowthInteraction',
    'BakSneppenSystem',
    'CatalysisInteraction',
    'ChemicalElement',
    'ClimberElement',
    'ClimbingInteraction',
    'CoevolutionaryClimbingInteraction',
    'CoevolvingSpeciesElement',
    'CompetingSpeciesElement',
    'CompetitiveJainKrishnaSystem',
    'CompetitiveSelectionInteraction',
    'CyclicInvasionInteraction',
    'CyclicSpeciesElement',
    'DependencyFieldInteraction',
    'EigenQuasispeciesSystem',
    'ExtinctionInteraction',
    'GenotypeClassElement',
    'HypercyclesSystem',
    'IndividualElement',
    'JainKrishnaSystem',
    'KimuraDiffusionSystem',
    'KimuraDriftInteraction',
    'LinearReplicatorSystem',
    'LocusElement',
    'MasterSequenceElement',
    'MoleculeElement',
    'MoranProcessSystem',
    'MoranStepInteraction',
    'NKCSSystem',
    'NKLandscapeSystem',
    'NeutralNetworkResult',
    'NucleotideElement',
    'OriginFixationWalkSystem',
    'PolymerAssemblyPoolSystem',
    'PolymerElement',
    'PolymerJoiningInteraction',
    'RNANeutralNetworksSystem',
    'ReplicatorDynamicsSystem',
    'RockPaperScissorsSystem',
    'SoleManrubiaSystem',
    'SpeciesElement',
    'StrategyElement',
    'SubstitutionInteraction',
    'TangledNatureLifeCycleInteraction',
    'TangledNatureSystem',
    'TaxonElement',
    'fold_sequence',
    'mutate_point',
    'neutral_network',
    'read_base_pair_distance',
    'read_plane_layout',
    'read_sequence',
]
