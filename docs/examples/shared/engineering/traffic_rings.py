"""Ring-road traffic that several traffic scripts share.

It holds the starting positions of cars and densities on a ring, and the noisy driving of the Langevin cars.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.engineering.traffic import OptimalVelocityInteraction, SpeedAdaptationInteraction
from skcomplex.types import Role


def get_ring_positions(n_cars: int, length: float, perturbation: float) -> list[float]:
    """Return evenly spaced positions on a ring.

    The first car is moved forward by a perturbation.
    """
    positions = np.arange(n_cars) * length / n_cars
    positions[0] += perturbation
    return [float(position) for position in positions]


def get_density_bump(n: int, density: float, bump: float) -> np.ndarray:
    """Return a uniform density on a ring with a smooth bump around the middle.

    The bump has the relative height `bump`.
    """
    centers = (np.arange(n) + 0.5) / n
    return density * (1 + bump * np.exp(-(((centers - 0.5) / 0.05) ** 2)))


class LangevinDrivingInteraction(SpeedAdaptationInteraction):
    """Relaxation of the speed of every car of a ring road, with noise.

    The speed relaxes towards the speed of the local density. The speed `v = x'` follows
    `dv = -gamma (v - u(rho)) dt + sqrt(2 D1 rho) dW`, with the desired speed `u(rho) = u0 (1 - rho / rho_max)` of the
    density `rho`, the inverse of the headway to the next car, an Ornstein-Uhlenbeck relaxation over the time
    `1 / gamma` with a noise that grows with the density.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of cars, in the order they drive.

        gamma:
            The relaxation rate.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density.

        D1:
            The strength of the noise.

        road_length:
            The length of the ring road.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 3.0,
        u0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho_max: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D1: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        road_length: Annotated[float, RealSet.open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label, target=target, state="x'")
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1
        self.road_length = road_length

    def _get_goal(self, namespace: SimpleNamespace) -> object:
        """Return the desired speed of the local density of every car."""
        return LangevinDrivingInteraction._get_target_speed(
            LangevinDrivingInteraction._get_local_density(
                namespace.get_value(f'{self.target}.x'),
                namespace.get_value('road_length'),
            ),
            namespace,
        )

    def _get_time(self, namespace: SimpleNamespace) -> object:
        """Return the relaxation time `1 / gamma`."""
        return 1 / namespace.get_value('gamma')

    def _get_noise(self, namespace: SimpleNamespace) -> object:
        """Return the amplitude `sqrt(2 D1 rho)` of the noise of the local density."""
        return sqrt(
            2
            * namespace.get_value('D1')
            * LangevinDrivingInteraction._get_local_density(
                namespace.get_value(f'{self.target}.x'),
                namespace.get_value('road_length'),
            ),
        )

    @staticmethod
    def _get_target_speed(density: Expression, s: SimpleNamespace) -> Expression:
        """Return the desired speed `u(rho) = u0 (1 - rho / rho_max)` at a density."""
        return s.get_value('u0') * (1 - density / s.get_value('rho_max'))

    @staticmethod
    def _get_local_density(x: Expression, road_length: Expression) -> Expression:
        """Return the density seen by every car of a ring road, the inverse of its headway."""
        return 1 / OptimalVelocityInteraction._get_headway(x, road_length)
