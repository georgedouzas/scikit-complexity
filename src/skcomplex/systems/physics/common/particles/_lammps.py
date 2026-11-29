"""Translate named particle laws to native LAMMPS pair styles and fixes.

The laws are the named particle forces, pair potentials, and thermostats.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable

from .....core.components.interactions import BaseInteraction
from .....core.engine.types import FixCommand, PairArguments
from .....core.types import Array
from ._constant_force import ConstantForceInteraction
from ._damping import DampingInteraction
from ._langevin_thermostat import LangevinThermostatInteraction
from ._lennard_jones import LennardJonesInteraction


def _lennard_jones(value: Callable[[str], Array]) -> str:
    """Return the coefficients of `lj/cut`."""
    return f'{float(value("epsilon")[0])} {float(value("sigma")[0])}'


LAMMPS_PAIRS: dict[type[BaseInteraction], tuple[str, PairArguments]] = {
    LennardJonesInteraction: ('lj/cut', _lennard_jones),
}


def _addforce(name: str, group: str, value: Callable[[str], Array], **kwargs: object) -> str:
    """Return the `fix addforce` command of a constant force."""
    force = [*map(float, value('F')), 0.0, 0.0, 0.0]
    return f'fix {name} {group} addforce {force[0]} {force[1]} {force[2]}'


def _viscous(name: str, group: str, value: Callable[[str], Array], **kwargs: object) -> str:
    """Return the `fix viscous` command of a linear damping."""
    return f'fix {name} {group} viscous {float(value("gamma")[0])}'


def _langevin(
    name: str,
    group: str,
    value: Callable[[str], Array],
    mass: Callable[[], float],
    seed: Callable[[], int],
    **kwargs: object,
) -> str:
    """Return the `fix langevin` command of a Langevin thermostat."""
    temperature, gamma = float(value('temperature')[0]), float(value('gamma')[0])
    return f'fix {name} {group} langevin {temperature} {temperature} {mass() / gamma} {seed()}'


LAMMPS_FIXES: dict[type[BaseInteraction], FixCommand] = {
    ConstantForceInteraction: _addforce,
    DampingInteraction: _viscous,
    LangevinThermostatInteraction: _langevin,
}
