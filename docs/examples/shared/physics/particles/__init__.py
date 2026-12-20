"""Particle realizations shared by the physics scripts.

The package holds the inertia of bodies, active and Brownian particles, free flight, forces, relaxation, and the
Stokesian mobility.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.physics.particles._active_diffusion import ActiveDiffusionInteraction
from shared.physics.particles._active_particle import POINTS, ActiveParticleElement
from shared.physics.particles._constant_force import ConstantForceInteraction
from shared.physics.particles._damping import DampingInteraction
from shared.physics.particles._double_well import DoubleWellElement, DoubleWellInteraction
from shared.physics.particles._free_flight import FreeFlightInteraction
from shared.physics.particles._friction_noise import FrictionNoiseInteraction
from shared.physics.particles._inertia import InertiaInteraction
from shared.physics.particles._lammps import LAMMPS_FIXES, LAMMPS_PAIRS
from shared.physics.particles._langevin_thermostat import LangevinThermostatInteraction
from shared.physics.particles._lennard_jones import LennardJonesInteraction
from shared.physics.particles._linear_drag import LinearDragInteraction
from shared.physics.particles._periodic_force import PeriodicForceInteraction
from shared.physics.particles._propulsion_step import PropulsionStepInteraction
from shared.physics.particles._restoring_force import RestoringForceInteraction
from shared.physics.particles._self_propulsion import SelfPropulsionInteraction
from shared.physics.particles._stokesian_mobility import StokesianMobilityInteraction

__all__: list[str] = [
    'LAMMPS_FIXES',
    'LAMMPS_PAIRS',
    'POINTS',
    'ActiveDiffusionInteraction',
    'ActiveParticleElement',
    'ConstantForceInteraction',
    'DampingInteraction',
    'DoubleWellElement',
    'DoubleWellInteraction',
    'FreeFlightInteraction',
    'FrictionNoiseInteraction',
    'InertiaInteraction',
    'LangevinThermostatInteraction',
    'LennardJonesInteraction',
    'LinearDragInteraction',
    'PeriodicForceInteraction',
    'PropulsionStepInteraction',
    'RestoringForceInteraction',
    'SelfPropulsionInteraction',
    'StokesianMobilityInteraction',
]
