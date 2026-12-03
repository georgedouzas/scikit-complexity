"""Epidemiology systems of infection and recovery.

The systems are compartmental, network, metapopulation, and agent-based.
"""

from ._adaptive import (
    ActiveHostElement,
    ActivityDrivenEpidemicsSystem,
    ActivityFiringInteraction,
    AdaptiveSISSystem,
    ContactHostElement,
    ContactNetworkEpidemicSystem,
    QuenchedMeanFieldSISSystem,
)
from ._agents import (
    AgentBasedSIRSystem,
    PersonElement,
    RandomWalkerEpidemicsSystem,
    WalkerElement,
)
from ._cities import ColocationInteraction, CommuterElement, EpisimsCitySystem
from ._concurrency import (
    PairFormationSISSystem,
    PartnershipEpidemicElement,
    PartnershipInfectionInteraction,
    WattsMayConcurrencySystem,
)
from ._differentiable_covid import (
    CaseCountElement,
    CaseCountInteraction,
    CovidAgentElement,
    CovidTransmissionInteraction,
    DifferentiableCovidAbmSystem,
)
from ._factories import (
    ImmunityLossInteraction,
    InfectionInteraction,
    RecoveryInteraction,
    SIRSSystem,
    SIRSystem,
    SISSystem,
    TravellerElement,
    ZombieOutbreakSystem,
)
from ._networks import (
    DegreeClassElement,
    DegreeClassInfectionInteraction,
    HeterogeneousMeanFieldSISSystem,
    MetapopulationSystem,
)
from ._outbreaks import HeterogeneousMeanFieldSIRSystem, ImmunizingDegreeClassElement
from ._records import (
    PathogenElement,
    RecordDynamicsEpidemicSystem,
    ResidentElement,
    ResistanceInfectionInteraction,
    StrainDrawInteraction,
)
from ._recurrent import DelayedSIRSSystem, EpidemicCenterElement
from ._vaccination import SIRVaccinationSystem

__all__: list[str] = [
    'ActiveHostElement',
    'ActivityDrivenEpidemicsSystem',
    'ActivityFiringInteraction',
    'AdaptiveSISSystem',
    'AgentBasedSIRSystem',
    'CaseCountElement',
    'CaseCountInteraction',
    'ColocationInteraction',
    'CommuterElement',
    'ContactHostElement',
    'ContactNetworkEpidemicSystem',
    'CovidAgentElement',
    'CovidTransmissionInteraction',
    'DegreeClassElement',
    'DegreeClassInfectionInteraction',
    'DelayedSIRSSystem',
    'DifferentiableCovidAbmSystem',
    'EpidemicCenterElement',
    'EpisimsCitySystem',
    'HeterogeneousMeanFieldSIRSystem',
    'HeterogeneousMeanFieldSISSystem',
    'ImmunityLossInteraction',
    'ImmunizingDegreeClassElement',
    'InfectionInteraction',
    'MetapopulationSystem',
    'PairFormationSISSystem',
    'PartnershipEpidemicElement',
    'PartnershipInfectionInteraction',
    'PathogenElement',
    'PersonElement',
    'QuenchedMeanFieldSISSystem',
    'RandomWalkerEpidemicsSystem',
    'RecordDynamicsEpidemicSystem',
    'RecoveryInteraction',
    'ResidentElement',
    'ResistanceInfectionInteraction',
    'SIRSSystem',
    'SIRSystem',
    'SIRVaccinationSystem',
    'SISSystem',
    'StrainDrawInteraction',
    'TravellerElement',
    'WalkerElement',
    'WattsMayConcurrencySystem',
    'ZombieOutbreakSystem',
]
