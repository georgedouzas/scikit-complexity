"""Define the Lennard-Jones pair potential."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import SR, oo, sqrt
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import Neighborhood
from skcomplex.systems import Interaction
from skcomplex.types import Role


class LennardJonesInteraction(Interaction):
    """Lennard-Jones pair potential without a shift.

    The potential is `U(r) = 4 epsilon ((sigma / r)^12 - (sigma / r)^6)`, and every member feels the force `-U'(r)`
    along the line of centres from each member within the cutoff, `x_i'' += sum_j -U'(r_ij) (x_i - x_j) / (r_ij m_i)`.
    In a periodic box the separations are minimum images. It is the force between atoms of a noble gas, a model fluid
    of molecular dynamics, or colloids with a short-range attraction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of particles.

        cutoff:
            The distance beyond which pairs do not interact.

        epsilon:
            The depth of the potential well.

        sigma:
            The distance at which the potential is zero.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1.0,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 1.0,
        sigma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.epsilon = epsilon
        self.sigma = sigma
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the force of the neighbours within the cutoff on every particle.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, x = context, context.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = (
            4
            * s.get_value('epsilon')
            * ((s.get_value('sigma') / distance) ** 12 - (s.get_value('sigma') / distance) ** 6)
        )
        slope = energy.diff(distance).subs({distance: r})
        force = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=force / s.get_value(f'{self.inertia}.mass')),
        ]
