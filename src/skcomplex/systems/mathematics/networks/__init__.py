"""Network systems.

The package covers growth, turnover, ensembles, robustness, cascades, walks, diffusion, PageRank, structure, and
percolation.
"""

from ._davidsen_ebel_bornholdt import ClosingNodeElement, DavidsenEbelBornholdtSystem
from ._duplication_deletion import DuplicatingNodeElement, DuplicationDeletionSystem
from ._ensembles import (
    AttackInteraction,
    ConfigurationModelSystem,
    DependentNodeElement,
    EnsembleNodeElement,
    FailingElement,
    InterdependenceInteraction,
    InterdependentNetworkCascadeSystem,
    KroneckerGraphSystem,
    LatticeLinkElement,
    NetworkAttackSystem,
    RandomGraphEnsemblesSystem,
)
from ._explosive import ClusterNodeElement, ExplosivePercolationSystem
from ._growth import (
    BarabasiAlbertSystem,
    CopyingVertexElement,
    FitnessVertexElement,
    GraphletArrivalSystem,
    HolmeKimSystem,
    PopularitySimilarityNetworkSystem,
    SimilarityVertexElement,
    VertexCopyingSystem,
)
from ._hypergraphs import (
    GrowingSimplicialComplexSystem,
    HypergraphNodeElement,
    HypergraphRandomWalkSystem,
    RandomUniformHypergraphSystem,
    SimplexAgeingInteraction,
    SimplexElement,
    SizeBiasedMoveInteraction,
    WalkerDensityElement,
)
from ._node_merging import MergingNodeElement, NodeMergingSystem
from ._overload import (
    LoadedNodeElement,
    MotterLaiOverloadSystem,
    OverloadInteraction,
)
from ._processes import (
    NetworkDiffusionSystem,
    PagerankSystem,
)
from ._spatial_triadic import (
    PercolatingNodeElement,
    PercolationInteraction,
    SignedLinkElement,
    SignedRegulationInteraction,
    SpatialTriadicPercolationSystem,
)
from ._structure import NetworkMeasuresElement, NetworkStructureAnalysisSystem
from ._superposition import NetworkSuperpositionSystem, SuperposedNodeElement
from ._triadic import (
    GiantComponentInteraction,
    RegulatedLinkElement,
    TriadicPercolationSystem,
    TriadicRegulationInteraction,
)

__all__: list[str] = [
    'AttackInteraction',
    'BarabasiAlbertSystem',
    'ClosingNodeElement',
    'ClusterNodeElement',
    'ConfigurationModelSystem',
    'CopyingVertexElement',
    'DavidsenEbelBornholdtSystem',
    'DependentNodeElement',
    'DuplicatingNodeElement',
    'DuplicationDeletionSystem',
    'EnsembleNodeElement',
    'ExplosivePercolationSystem',
    'FailingElement',
    'FitnessVertexElement',
    'GiantComponentInteraction',
    'GraphletArrivalSystem',
    'GrowingSimplicialComplexSystem',
    'HolmeKimSystem',
    'HypergraphNodeElement',
    'HypergraphRandomWalkSystem',
    'InterdependenceInteraction',
    'InterdependentNetworkCascadeSystem',
    'KroneckerGraphSystem',
    'LatticeLinkElement',
    'LoadedNodeElement',
    'MergingNodeElement',
    'MotterLaiOverloadSystem',
    'NetworkAttackSystem',
    'NetworkDiffusionSystem',
    'NetworkMeasuresElement',
    'NetworkStructureAnalysisSystem',
    'NetworkSuperpositionSystem',
    'NodeMergingSystem',
    'OverloadInteraction',
    'PagerankSystem',
    'PercolatingNodeElement',
    'PercolationInteraction',
    'PopularitySimilarityNetworkSystem',
    'RandomGraphEnsemblesSystem',
    'RandomUniformHypergraphSystem',
    'RegulatedLinkElement',
    'SignedLinkElement',
    'SignedRegulationInteraction',
    'SimilarityVertexElement',
    'SimplexAgeingInteraction',
    'SimplexElement',
    'SizeBiasedMoveInteraction',
    'SpatialTriadicPercolationSystem',
    'SuperposedNodeElement',
    'TriadicPercolationSystem',
    'TriadicRegulationInteraction',
    'VertexCopyingSystem',
    'WalkerDensityElement',
]
