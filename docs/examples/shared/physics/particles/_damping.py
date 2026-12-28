"""Define damping interactions.

They slow a velocity in proportion to itself.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Interaction
from skcomplex.types import Role


class DampingInteraction(Interaction):
    """Linear damping, a force `-gamma x'` against the velocity `x'` of a particle of mass `m`.

    The position follows `x'' = -gamma x' / m`, component by component for a vector. It is the viscous drag on a bead
    in water, the friction of a sliding block, or the loss of a damped spring. The LAMMPS solver runs it as
    `fix viscous`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or the group of particles.

        gamma:
            The damping coefficient.

        state:
            The name of the position of the target.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        state: str = 'x',
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.state = state
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        t, target, mass = (
            context.get_value('time'),
            context.get_value(self.target),
            context.get_value(f'{self.inertia}.mass'),
        )
        x = getattr(target, self.state)
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=-context.get_value('gamma') * x.diff(t) / mass)]
