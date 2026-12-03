"""Fluid dynamics systems.

The package covers flows, convection cells, turbulence, shocks, shallow water, wave trains, and kinetic gases.
"""

from ._flows import (
    BoussinesqElement,
    BurgersElement,
    BurgersSystem,
    DecayingTurbulenceSystem,
    KuramotoSivashinskyElement,
    KuramotoSivashinskySystem,
    RayleighBenardSystem,
    ShallowWaterElement,
    ShallowWaterSystem,
    VorticityElement,
    VorticityForcingInteraction,
    incompressible_flow,
)
from ._kinetic_equations import (
    BGKEquationSystem,
    BhatnagarGrossKrookInteraction,
    BoltzmannEquationSystem,
    EnskogSystem,
    RelaxationTimeInteraction,
    VlasovEquationSystem,
)
from ._kinetics import CarlemanGasElement, DiscreteVelocityBoltzmannSystem, WaveBreakingSystem, WaveNumberElement
from ._lattice_gases import (
    FHPLatticeGasSystem,
    FHPSiteElement,
    HPPLatticeGasSystem,
    HPPSiteElement,
    LatticeGasCollisionInteraction,
    LatticeGasPropagationInteraction,
    ParticleCountInteraction,
)
from ._marangoni import BenardMarangoniSystem, MarangoniLayerElement, ThermocapillaryInteraction

__all__: list[str] = [
    'BGKEquationSystem',
    'BenardMarangoniSystem',
    'BhatnagarGrossKrookInteraction',
    'BoltzmannEquationSystem',
    'BoussinesqElement',
    'BurgersElement',
    'BurgersSystem',
    'CarlemanGasElement',
    'DecayingTurbulenceSystem',
    'DiscreteVelocityBoltzmannSystem',
    'EnskogSystem',
    'FHPLatticeGasSystem',
    'FHPSiteElement',
    'HPPLatticeGasSystem',
    'HPPSiteElement',
    'KuramotoSivashinskyElement',
    'KuramotoSivashinskySystem',
    'LatticeGasCollisionInteraction',
    'LatticeGasPropagationInteraction',
    'MarangoniLayerElement',
    'ParticleCountInteraction',
    'RayleighBenardSystem',
    'RelaxationTimeInteraction',
    'ShallowWaterElement',
    'ShallowWaterSystem',
    'ThermocapillaryInteraction',
    'VlasovEquationSystem',
    'VorticityElement',
    'VorticityForcingInteraction',
    'WaveBreakingSystem',
    'WaveNumberElement',
    'incompressible_flow',
]
