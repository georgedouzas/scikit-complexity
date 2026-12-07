"""Synchronization systems.

The package covers coupled phase oscillators, pulse-coupled oscillators, swarmalators, chaos, and Kuramoto order.
"""

from ._adaptive import AdaptiveCouplingInteraction, AdaptiveKuramotoSystem, AdaptiveLinkElement
from ._amplitude_death import (
    GlobalCouplingInteraction,
    HeterogeneousGlobalCouplingSystem,
    OscillatorDeathSystem,
)
from ._chaos import (
    AggregateAveragingInteraction,
    AggregateAveragingSynchronizationSystem,
    DriveInteraction,
    LogisticUnitElement,
    LorenzFlowInteraction,
    RosslerDrivenLorenzSystem,
    RosslerFlowInteraction,
    RosslerOscillatorElement,
)
from ._hypergraphs import HypergraphKuramotoSystem, SimplexCouplingInteraction
from ._kuramoto import (
    DelayedCouplingInteraction,
    EdgeCouplingInteraction,
    KuramotoCouplingInteraction,
    KuramotoSakaguchiChimeraSystem,
    KuramotoSystem,
    NonlocalRingChimeraSystem,
    OttAntonsenSystem,
    PopulationCouplingInteraction,
)
from ._networks import (
    CoupledMapLatticesOnNetworksSystem,
    LogisticCouplingInteraction,
    LogisticNodeElement,
)
from ._pulses import (
    ChargingInteraction,
    IntegrateAndFireOscillatorElement,
    MirolloStrogatzSystem,
    PulseFiringInteraction,
    WinfreeMeanFieldInteraction,
    WinfreeSystem,
)
from ._swarmalators import SwarmalatorCouplingInteraction, SwarmalatorElement, SwarmalatorsSystem
from ._topological import (
    LinkCouplingInteraction,
    NodeCouplingInteraction,
    TopologicalKuramotoSystem,
    TriangleElement,
)

__all__: list[str] = [
    'AdaptiveCouplingInteraction',
    'AdaptiveKuramotoSystem',
    'AdaptiveLinkElement',
    'AggregateAveragingInteraction',
    'AggregateAveragingSynchronizationSystem',
    'ChargingInteraction',
    'CoupledMapLatticesOnNetworksSystem',
    'DelayedCouplingInteraction',
    'DriveInteraction',
    'EdgeCouplingInteraction',
    'GlobalCouplingInteraction',
    'HeterogeneousGlobalCouplingSystem',
    'HypergraphKuramotoSystem',
    'IntegrateAndFireOscillatorElement',
    'KuramotoCouplingInteraction',
    'KuramotoSakaguchiChimeraSystem',
    'KuramotoSystem',
    'LinkCouplingInteraction',
    'LogisticCouplingInteraction',
    'LogisticNodeElement',
    'LogisticUnitElement',
    'LorenzFlowInteraction',
    'MirolloStrogatzSystem',
    'NodeCouplingInteraction',
    'NonlocalRingChimeraSystem',
    'OscillatorDeathSystem',
    'OttAntonsenSystem',
    'PopulationCouplingInteraction',
    'PulseFiringInteraction',
    'RosslerDrivenLorenzSystem',
    'RosslerFlowInteraction',
    'RosslerOscillatorElement',
    'SimplexCouplingInteraction',
    'SwarmalatorCouplingInteraction',
    'SwarmalatorElement',
    'SwarmalatorsSystem',
    'TopologicalKuramotoSystem',
    'TriangleElement',
    'WinfreeMeanFieldInteraction',
    'WinfreeSystem',
]
