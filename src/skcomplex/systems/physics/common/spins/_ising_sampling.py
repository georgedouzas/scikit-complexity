"""Define Ising sampling.

Monte Carlo sweeps flip up and down spins coupled to their neighbours and a field.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from .....core.components.laws.utils import neighbors
from .....core.types import Role
from ._thermal_sampling import ThermalSamplingInteraction


class IsingSamplingInteraction(ThermalSamplingInteraction):
    """Boltzmann weight of Ising spins `s = ±1`, whose local energy is `-J s sum_j s_j - h s`.

    The coupling `J`, the field `h`, and the temperature are parameters of the interaction, and the `MetropolisSolver`
    of the system flips the spins, `MetropolisSolver(moves={'spins.spin': 'flip'})`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of spins.

        J:
            The coupling between neighbouring spins.

        h:
            The external field.

        temperature:
            The temperature in units of the coupling, which a schedule can change during a run.

        state:
            The name of the state that holds the spin.

    Examples:
        >>> from types import SimpleNamespace
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.systems.physics.common.spins import IsingSamplingInteraction
        >>> ising = IsingSamplingInteraction('ising', target='spins')
        >>> other = SimpleNamespace(spin=var('t'))
        >>> ising.energy(SimpleNamespace(target=SimpleNamespace(spin=var('s'), other=other), J=1, h=var('h')))
        -h*s - s*neighbors(t, kind='sum')
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        J: float = 1.0,
        h: float = 0.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 2.0,
        state: str = 'spin',
    ) -> None:
        super().__init__(label, target=target, state=state, energy=self._get_energy, temperature=temperature)
        self.J = J
        self.h = h

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-J s sum_j s_j - h s` of a spin."""
        spin, other = getattr(namespace.target, self.state), getattr(namespace.target.other, self.state)
        return -namespace.J * spin * neighbors(other) - namespace.h * spin
